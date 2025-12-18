from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel, PeftConfig
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import uuid
import re
import nltk
from typing import Dict, List
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///wedding_chatbot.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Database Models
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    is_admin = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    last_login = db.Column(db.DateTime)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'

class WeddingEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    wedding_id = db.Column(db.String(100), nullable=False)
    event_name = db.Column(db.String(100), nullable=False)
    date = db.Column(db.String(50), nullable=False)
    date_human = db.Column(db.String(50), nullable=False)
    time = db.Column(db.String(50), nullable=False)
    venue_name = db.Column(db.String(200), nullable=False)
    venue_address = db.Column(db.Text, nullable=False)
    dress_code = db.Column(db.Text)
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f'<WeddingEvent {self.event_name}>'

class WeddingDetails(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    wedding_id = db.Column(db.String(100), unique=True, nullable=False, default=lambda: str(uuid.uuid4()))
    is_active = db.Column(db.Boolean, default=True)
    
    # Couple Information
    bride_full_name = db.Column(db.String(100))
    bride_preferred_name = db.Column(db.String(50))
    bride_pronunciation = db.Column(db.String(100))
    groom_full_name = db.Column(db.String(100))
    groom_preferred_name = db.Column(db.String(50))
    groom_pronunciation = db.Column(db.String(100))
    wedding_hashtag = db.Column(db.String(100))
    love_story = db.Column(db.Text)
    
    # Logistics
    rsvp_contact = db.Column(db.String(100))
    rsvp_phone = db.Column(db.String(20))
    rsvp_email = db.Column(db.String(100))
    rsvp_deadline = db.Column(db.String(50))
    general_contact_email = db.Column(db.String(100))
    general_contact_phone = db.Column(db.String(20))
    
    # Additional logistics
    parking_info = db.Column(db.Text)
    transport_info = db.Column(db.Text)
    accommodation_info = db.Column(db.Text)
    accessibility_info = db.Column(db.Text)
    emergency_info = db.Column(db.Text)
    weather_plan = db.Column(db.Text)
    wifi_info = db.Column(db.Text)
    seating_info = db.Column(db.Text)
    social_media_policy = db.Column(db.Text)
    security_policy = db.Column(db.Text)
    lost_found = db.Column(db.Text)
    
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self):
        return f'<WeddingDetails {self.groom_preferred_name} & {self.bride_preferred_name}>'

class UserQuery(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    wedding_id = db.Column(db.String(100), nullable=False)
    question = db.Column(db.Text, nullable=False)
    generated_response = db.Column(db.Text, nullable=False)
    user_session = db.Column(db.String(100))
    is_correct = db.Column(db.Boolean)
    confidence_score = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<UserQuery {self.id}>'

class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.String(100), unique=True, nullable=False)
    wedding_id = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    query_count = db.Column(db.Integer, default=0)
    conversation_context = db.Column(db.Text)  # Store last context as JSON
    
    def get_context(self):
        """Get conversation context"""
        if self.conversation_context:
            return json.loads(self.conversation_context)
        return {}
    
    def set_context(self, context_dict):
        """Set conversation context"""
        self.conversation_context = json.dumps(context_dict)

    def __repr__(self):
        return f'<ChatSession {self.session_id}>'

# Authentication Decorators
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login', next=request.url))
        user = User.query.get(session['user_id'])
        if not user or not user.is_admin:
            return jsonify({'error': 'Admin access required'}), 403
        return f(*args, **kwargs)
    return decorated_function

class WeddingRAG:
    def __init__(self):
        self.wedding_data = None
        self.event_embeddings = {}
    
    def load_wedding_data(self, wedding_details, events):
        """Load wedding data for retrieval"""
        self.wedding_data = {
            'couple': {
                'bride': {
                    'full_name': wedding_details.bride_full_name,
                    'preferred_name': wedding_details.bride_preferred_name
                },
                'groom': {
                    'full_name': wedding_details.groom_full_name,
                    'preferred_name': wedding_details.groom_preferred_name
                },
                'hashtag': wedding_details.wedding_hashtag
            },
            'events': {},
            'logistics': {
                'rsvp': {
                    'contact': wedding_details.rsvp_contact,
                    'phone': wedding_details.rsvp_phone,
                    'email': wedding_details.rsvp_email
                }
            }
        }
        
        # Add events with enhanced information for retrieval
        for event in events:
            self.wedding_data['events'][event.event_name.lower()] = {
                'name': event.event_name,
                'date': event.date_human,
                'time': event.time,
                'venue': event.venue_name,
                'address': event.venue_address,
                'dress_code': event.dress_code,
                'notes': event.notes
            }
    
    def extract_event_from_question(self, question, context=None):
        """Extract event name from question using keyword matching with context"""
        question_lower = question.lower()
        
        # First, check for explicit event mentions (they should override context)
        event_keywords = {
            'sangeet': ['sangeet'],
            'mehendi': ['mehendi', 'mehndi', 'henna'],
            'haldi': ['haldi', 'turmeric'],
            'wedding': ['wedding', 'marriage', 'ceremony'],
            'reception': ['reception', 'party']
        }
        
        for event_name, keywords in event_keywords.items():
            if any(keyword in question_lower for keyword in keywords):
                print(f"RAG: Explicit event detected: {event_name}")
                return event_name
        
        # Only use context if no explicit event is mentioned AND it's clearly a follow-up
        if context and context.get('last_event') and self.is_follow_up_question(question_lower):
            print(f"RAG: Using context event: {context['last_event']}")
            return context['last_event']
        
        print("RAG: No event detected")
        return None
    
    def is_follow_up_question(self, question_lower):
        """Check if this is a follow-up question"""
        follow_up_indicators = [
            'what about', 'how about', 'and', 'for men', 'for women', 
            'for boys', 'for girls', 'male', 'female', 'men', 'women',
            'gents', 'ladies', 'him', 'her', 'his', 'hers', 'too',
            'also', 'same', 'similar'
        ]
        
        # Very short questions are likely follow-ups
        if len(question_lower.strip()) <= 10:
            return True
            
        # Questions that explicitly mention body parts or specific groups are follow-ups
        if any(indicator in question_lower for indicator in follow_up_indicators):
            return True
            
        return False
    
    def extract_info_type(self, question, context=None):
        """Extract what type of information is being asked with context awareness"""
        question_lower = question.lower()
        
        # Use context if this seems like a follow-up AND no explicit info type is mentioned
        if (context and context.get('last_info_type') and 
            self.is_follow_up_question(question_lower) and
            not self.has_explicit_info_type(question_lower)):
            return context['last_info_type']
        
        if any(word in question_lower for word in ['when', 'date', 'day']):
            return 'date'
        elif any(word in question_lower for word in ['time', 'hour', 'schedule']):
            return 'time'
        elif any(word in question_lower for word in ['where', 'venue', 'location', 'place', 'address']):
            return 'venue'
        elif any(word in question_lower for word in ['dress', 'attire', 'wear', 'clothing', 'outfit']):
            return 'dress_code'
        elif any(word in question_lower for word in ['contact', 'phone', 'email', 'rsvp']):
            return 'contact'
        elif any(word in question_lower for word in ['what', 'tell me about', 'information about']):
            return 'general'
        else:
            return 'unknown'
    
    def has_explicit_info_type(self, question_lower):
        """Check if question explicitly mentions an information type"""
        explicit_indicators = [
            'when', 'date', 'time', 'where', 'venue', 'location',
            'dress', 'attire', 'wear', 'contact', 'phone', 'email'
        ]
        return any(indicator in question_lower for indicator in explicit_indicators)
    
    def handle_dress_code_follow_up(self, question_lower, event_data, previous_response):
        """Handle follow-up questions about dress code"""
        if 'men' in question_lower or 'male' in question_lower or 'gents' in question_lower or 'him' in question_lower:
            dress_code = event_data.get('dress_code', '')
            if 'Men:' in dress_code:
                men_section = dress_code.split('Men:')[1].split('Women:')[0].strip()
                return f"For men at the {event_data['name']}: {men_section}"
            elif 'men' in dress_code.lower():
                return f"The dress code for men at the {event_data['name']} is included in: {dress_code}"
            else:
                return f"The dress code for the {event_data['name']} applies to everyone: {dress_code}"
        
        elif 'women' in question_lower or 'female' in question_lower or 'ladies' in question_lower or 'her' in question_lower:
            # Extract women's dress code from the full dress code
            dress_code = event_data.get('dress_code', '')
            if 'Women:' in dress_code:
                women_section = dress_code.split('Women:')[1].split('Men:')[0].strip()
                return f"For women at the {event_data['name']}: {women_section}"
            elif 'women' in dress_code.lower():
                return f"The dress code for women at the {event_data['name']} is included in: {dress_code}"
            else:
                return f"The dress code for the {event_data['name']} applies to everyone: {dress_code}"
        
        return None
    
    def retrieve_factual_info(self, question, context=None):
        """Retrieve factual information from wedding data with context awareness"""
        if not self.wedding_data:
            print("RAG: No wedding data loaded")
            return None
        
        event_name = self.extract_event_from_question(question, context)
        info_type = self.extract_info_type(question, context)
        
        print(f"RAG Debug - Question: '{question}'")
        print(f"RAG Debug - Event: {event_name}, Info Type: {info_type}, Context: {context}")
        print(f"RAG Debug - Available events: {list(self.wedding_data['events'].keys())}")
        
        # Handle dress code follow-ups first
        if (info_type == 'dress_code' and event_name and 
            event_name in self.wedding_data['events'] and 
            self.is_follow_up_question(question.lower())):
            
            event_data = self.wedding_data['events'][event_name]
            follow_up_response = self.handle_dress_code_follow_up(question.lower(), event_data, context)
            if follow_up_response:
                return follow_up_response
        
        # Retrieve specific information based on question type
        if event_name and event_name in self.wedding_data['events']:
            event_data = self.wedding_data['events'][event_name]
            
            if info_type == 'date':
                return f"The {event_data['name']} is on {event_data['date']}."
            elif info_type == 'time':
                return f"The {event_data['name']} starts at {event_data['time']}."
            elif info_type == 'venue':
                return f"The {event_data['name']} is at {event_data['venue']}, {event_data['address']}."
            elif info_type == 'dress_code' and event_data['dress_code']:
                return f"For the {event_data['name']}, the dress code is: {event_data['dress_code']}"
            elif info_type == 'general':
                return f"The {event_data['name']} is on {event_data['date']} at {event_data['time']} at {event_data['venue']}."
        
        # Handle couple information questions
        elif any(word in question.lower() for word in ['bride', 'girl']):
            bride = self.wedding_data['couple']['bride']
            return f"The bride is {bride['full_name']} (prefers to be called {bride['preferred_name']})."
        
        elif any(word in question.lower() for word in ['groom', 'boy']):
            groom = self.wedding_data['couple']['groom']
            return f"The groom is {groom['full_name']} (prefers to be called {groom['preferred_name']})."
        
        elif any(word in question.lower() for word in ['hashtag']):
            return f"The wedding hashtag is {self.wedding_data['couple']['hashtag']}."
        
        # Handle contact information
        elif info_type == 'contact':
            rsvp = self.wedding_data['logistics']['rsvp']
            return f"For RSVP, contact {rsvp['contact']} at {rsvp['phone']} or {rsvp['email']}."
        
        return None
    
    def validate_generated_response(self, generated_response, question):
        """Validate if the generated response matches factual data - STRICT VERSION"""
        factual_info = self.retrieve_factual_info(question)
        
        if not factual_info:
            return generated_response  # No factual data to validate against
        
        # If we have factual info, prefer it over generated response for specific queries
        question_lower = question.lower()
        
        # For factual queries (dates, times, venues, dress codes), prefer RAG data
        factual_query_types = ['date', 'time', 'venue', 'dress_code', 'contact']
        info_type = self.extract_info_type(question)
        
        if info_type in factual_query_types:
            print(f"RAG: Preferring factual data for {info_type} query")
            return factual_info
        
        # Check if generated response contradicts factual data
        generated_lower = generated_response.lower()
        factual_lower = factual_info.lower()
        
        # If generated response is very different from factual info, use factual info
        similarity_threshold = 0.3  # Low similarity means they're different
        similarity = self.calculate_similarity(generated_lower, factual_lower)
        
        print(f"RAG: Response similarity: {similarity:.2f}")
        
        if similarity < similarity_threshold:
            print("RAG: Using factual data due to low similarity")
            return factual_info
        
        # If generated response seems reasonable and matches factual data, return it
        return generated_response

    def calculate_similarity(self, text1, text2):
        """Calculate simple text similarity"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)

    def update_conversation_context(self, question, response):
        """Update conversation context based on current Q&A"""
        context = {}
        
        # Extract event from question (prefer question over response for context)
        event_name = self.extract_event_from_question(question)
        if not event_name:
            event_name = self.extract_event_from_question(response)
        
        # Extract info type from question
        info_type = self.extract_info_type(question)
        
        # Only update context if we have clear information
        if event_name:
            context['last_event'] = event_name
        if info_type and info_type != 'unknown':
            context['last_info_type'] = info_type
        if question:
            context['last_question'] = question
            
        print(f"RAG: Updated context: {context}")
        return context

# Initialize the model with custom trained model
class WeddingChatbot:
    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.rag = WeddingRAG()  
        self.load_model()
    
    def update_wedding_context(self, wedding_details, events):
        """Update RAG with current wedding data"""
        self.rag.load_wedding_data(wedding_details, events)
        print("RAG system updated with wedding data")

    def generate_response(self, instruction, context=None, max_new_tokens=100):
        """Generate response using your fine-tuned model with RAG validation and context"""
        # First, try to retrieve factual information with context
        factual_info = self.rag.retrieve_factual_info(instruction, context)
        print(f"RAG Retrieved with context: {factual_info}")
        
        # For specific factual queries, prefer RAG data over model generation
        info_type = self.rag.extract_info_type(instruction)
        factual_query_types = ['date', 'time', 'venue', 'dress_code', 'contact']
        
        if info_type in factual_query_types and factual_info:
            print(f"Using RAG data for {info_type} query")
            return factual_info
        
        if self.model is None:
            # Use RAG data for fallback responses
            if factual_info:
                return factual_info
            return self.get_fallback_response(instruction, context)
        
        try:
            # Format prompt with context if available
            if context and context.get('last_event'):
                enhanced_instruction = f"Context: Previous question was about {context['last_event']}. {instruction}"
            else:
                enhanced_instruction = instruction
                
            prompt = f"Instruction: {enhanced_instruction}\nOutput:"
            
            # Tokenize input
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                return_attention_mask=True
            )
            
            # Move to model device
            device = self.model.device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            
            # Generate response
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    repetition_penalty=1.1,
                    early_stopping=True
                )
            
            # Decode response
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part after "Output:"
            if "Output:" in response:
                response = response.split("Output:")[1].strip()
            
            # Clean response
            response = self.clean_response(response)
            
            # Validate with RAG - for factual queries, prefer RAG data
            if info_type in factual_query_types and factual_info:
                validated_response = factual_info
            else:
                validated_response = self.rag.validate_generated_response(response, instruction)
            
            print(f"Original: {response}")
            print(f"Validated: {validated_response}")
            
            return validated_response
            
        except Exception as e:
            print(f"Error during generation: {e}")
            # Use RAG data if available, otherwise fallback
            if factual_info:
                return factual_info
            return self.get_fallback_response(instruction, context)
    
    def load_model(self):
        """Load fine-tuned DeepSeek model"""
        try:
            print(f"Loading fine-tuned model from: {self.model_path}")
            
            # Check if model directory exists
            if not os.path.exists(self.model_path):
                print(f"Model path {self.model_path} does not exist. Using fallback mode.")
                return
            
            # Load configuration
            try:
                config = PeftConfig.from_pretrained(self.model_path)
                base_model_name = config.base_model_name_or_path
                print(f"Base model: {base_model_name}")
            except Exception as e:
                print(f"Could not load PEFT config: {e}")
                base_model_name = "deepseek-ai/deepseek-llm-7b-chat"
                print("Using default base model")
            
            # Configuration for inference
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )
            
            # Load base model
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True,
                quantization_config=quantization_config
            )
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                base_model_name,
                trust_remote_code=True,
                padding_side="right"
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load your fine-tuned LoRA weights
            print("Loading  fine-tuned LoRA weights...")
            self.model = PeftModel.from_pretrained(base_model, self.model_path)
            self.model.eval()
            
            print(" fine-tuned model loaded successfully!")
            print(f"Model device: {self.model.device}")
            
        except Exception as e:
            print(f"Error loading  model: {e}")
            print("Using fallback response system")
            self.model = None
    
    def get_fallback_response(self, instruction, context=None):
        """Fallback response when model is not available, with context awareness"""
        # Try RAG first with context
        factual_info = self.rag.retrieve_factual_info(instruction, context)
        if factual_info:
            return factual_info
        
        instruction_lower = instruction.lower()
        
        # Handle follow-up questions better
        if context and context.get('last_event') and self.rag.is_follow_up_question(instruction_lower):
            event_name = context['last_event']
            if any(word in instruction_lower for word in ['men', 'male', 'gents', 'him']):
                return f"For men's attire at the {event_name}, could you be more specific about what you'd like to know?"
            elif any(word in instruction_lower for word in ['women', 'female', 'ladies', 'her']):
                return f"For women's attire at the {event_name}, could you be more specific about what you'd like to know?"
        
        if any(word in instruction_lower for word in ['hello', 'hi', 'hey']):
            return "Hello! I'm your wedding assistant. How can I help you with wedding details?"
        elif any(word in instruction_lower for word in ['thank', 'thanks']):
            return "You're welcome! Let me know if you need any other information."
        elif any(word in instruction_lower for word in ['date', 'when']):
            return "I can provide specific dates for each wedding event. Which event are you asking about?"
        elif any(word in instruction_lower for word in ['time', 'schedule']):
            return "I have information about the timing for all wedding events. Please specify which event timing you'd like to know."
        elif any(word in instruction_lower for word in ['venue', 'location', 'where']):
            return "I can tell you the venue details for each event. Which event location are you interested in?"
        elif any(word in instruction_lower for word in ['dress', 'attire']):
            return "I have dress code information for all events. Could you specify which event's dress code you're asking about?"
        else:
            return "I'm here to help with wedding-related questions! You can ask me about event dates, venues, dress codes, and other wedding details."
    
    def clean_response(self, response):
        """Clean the generated response"""
        if not response:
            return "I apologize, but I couldn't generate a response. Please try asking your question differently."
        
        # Remove incomplete sentences
        response = re.split(r'[\.\!\?]\s*[A-Z]', response)[0] + '.' if re.search(r'[\.\!\?]', response) else response
        response = response.rstrip('.,;: ')
        
        # Ensure response is not empty
        if not response.strip():
            return "I understand your question, but I need more specific details to provide a complete answer."
        
        return response

# Initialize  custom chatbot
CUSTOM_MODEL_PATH = r".\deepseek-r1-wedding-chatbot"

print("Initializing Your Custom Wedding Chatbot...")
chatbot = WeddingChatbot(CUSTOM_MODEL_PATH)

# Helper functions
def get_active_wedding():
    """Get the currently active wedding"""
    return WeddingDetails.query.filter_by(is_active=True).first()

def deactivate_all_weddings():
    """Deactivate all weddings"""
    WeddingDetails.query.update({'is_active': False})
    db.session.commit()

def process_wedding_json(json_data):
    """Process the JSON wedding data and store in database"""
    try:
        # Parse JSON data
        if isinstance(json_data, str):
            data = json.loads(json_data)
        else:
            data = json_data
        
        print(f"Processing wedding data for: {data['Couple']['groom']['preferred_name']} & {data['Couple']['bride']['preferred_name']}")
        
        # Deactivate all existing weddings
        deactivate_all_weddings()
        
        # Create new wedding
        wedding = WeddingDetails(
            is_active=True,
            # Couple information
            bride_full_name=data['Couple']['bride']['full_name'],
            bride_preferred_name=data['Couple']['bride']['preferred_name'],
            bride_pronunciation=data['Couple']['bride']['pronunciation'],
            groom_full_name=data['Couple']['groom']['full_name'],
            groom_preferred_name=data['Couple']['groom']['preferred_name'],
            groom_pronunciation=data['Couple']['groom']['pronunciation'],
            wedding_hashtag=data['Couple']['wedding_hashtag'],
            love_story=data['Couple']['love_story_short'],
            # Logistics
            rsvp_contact=data['Logistics']['RSVP']['contact_name'],
            rsvp_phone=data['Logistics']['RSVP']['phone'],
            rsvp_email=data['Logistics']['RSVP']['email'],
            rsvp_deadline=data['Logistics']['RSVP']['deadline'],
            general_contact_email=data['Logistics']['GeneralContact']['email'],
            general_contact_phone=data['Logistics']['GeneralContact']['phone'],
            parking_info=json.dumps(data['Logistics']['Parking']),
            transport_info=json.dumps(data['Logistics']['Transport']),
            accommodation_info=json.dumps(data['Logistics']['Accommodation']),
            accessibility_info=json.dumps(data['Logistics']['Accessibility']),
            emergency_info=json.dumps(data['Logistics']['Emergency']),
            weather_plan=data['Logistics']['WeatherPlan']['note'],
            wifi_info=json.dumps(data['Logistics']['WiFi']),
            seating_info=json.dumps(data['Logistics']['Seating']),
            social_media_policy=data['Logistics']['SocialMedia']['policy'],
            security_policy=data['Logistics']['SecurityPolicy'],
            lost_found=data['Logistics']['LostAndFound']
        )
        
        db.session.add(wedding)
        db.session.flush()  # Get the wedding ID
        
        print(f"Created wedding with ID: {wedding.wedding_id}")
        
        # Add events
        events_count = 0
        for event_name, event_data in data['Events'].items():
            event = WeddingEvent(
                wedding_id=wedding.wedding_id,
                event_name=event_name,
                date=event_data['date'],
                date_human=event_data['date_human'],
                time=event_data['time'],
                venue_name=event_data['venue']['name'],
                venue_address=event_data['venue']['address'],
                dress_code=event_data['dress_code'],
                notes=event_data['notes']
            )
            db.session.add(event)
            events_count += 1
        
        db.session.commit()
        print(f"Successfully added {events_count} events")
        
        return wedding
        
    except Exception as e:
        db.session.rollback()
        print(f"Error in process_wedding_json: {str(e)}")
        raise e

# Authentication Routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['is_admin'] = user.is_admin
            
            # Update last login
            user.last_login = datetime.utcnow()
            db.session.commit()
            
            next_page = request.args.get('next')
            if next_page:
                return redirect(next_page)
            elif user.is_admin:
                return redirect(url_for('admin_dashboard'))
            else:
                return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        
        # Basic validation
        if not username or not email or not password:
            return render_template('register.html', error='All fields are required')
        
        if password != confirm_password:
            return render_template('register.html', error='Passwords do not match')
        
        if User.query.filter_by(username=username).first():
            return render_template('register.html', error='Username already exists')
        
        if User.query.filter_by(email=email).first():
            return render_template('register.html', error='Email already exists')
        
        # Create new user (non-admin by default)
        user = User(username=username, email=email, is_admin=False)
        user.set_password(password)
        
        db.session.add(user)
        db.session.commit()
        
        return redirect(url_for('login', message='Registration successful. Please login.'))
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

# Routes
@app.route('/')
def index():
    """Landing page - accessible to all"""
    return render_template('index.html')

@app.route('/chat')
@login_required
def chat():
    """Chat interface - requires login"""
    active_wedding = get_active_wedding()
    if not active_wedding:
        return render_template('no_wedding.html')
    return render_template('chat.html', wedding=active_wedding)

@app.route('/admin')
@admin_required
def admin_dashboard():
    active_wedding = get_active_wedding()
    all_weddings = WeddingDetails.query.order_by(WeddingDetails.created_at.desc()).all()
    
    # Get statistics for active wedding and calculate event counts
    if active_wedding:
        total_queries = UserQuery.query.filter_by(wedding_id=active_wedding.wedding_id).count()
        total_sessions = ChatSession.query.filter_by(wedding_id=active_wedding.wedding_id).count()
        recent_queries = UserQuery.query.filter_by(wedding_id=active_wedding.wedding_id)\
                                      .order_by(UserQuery.created_at.desc()).limit(10).all()
        events = WeddingEvent.query.filter_by(wedding_id=active_wedding.wedding_id).all()
        
        # Calculate event counts for each wedding to pass to template
        wedding_data = []
        for wedding in all_weddings:
            event_count = WeddingEvent.query.filter_by(wedding_id=wedding.wedding_id).count()
            wedding_data.append({
                'wedding': wedding,
                'event_count': event_count
            })
    else:
        total_queries = 0
        total_sessions = 0
        recent_queries = []
        events = []
        wedding_data = [{'wedding': w, 'event_count': 0} for w in all_weddings]
    
    return render_template('admin.html', 
                         active_wedding=active_wedding,
                         wedding_data=wedding_data,
                         total_queries=total_queries,
                         total_sessions=total_sessions,
                         recent_queries=recent_queries,
                         events=events)

@app.route('/api/chat', methods=['POST'])
@login_required
def chat_api():
    try:
        data = request.json
        print("Received chat request:", data)
        
        question = data.get('question', '')
        session_id = data.get('session_id', 'default')
        
        if not question:
            print("No question provided")
            return jsonify({'error': 'No question provided'}), 400
        
        active_wedding = get_active_wedding()
        wedding_id = active_wedding.wedding_id if active_wedding else 'default'
        
        print(f"Active wedding: {active_wedding}")
        print(f"Generating response for: {question}")
        
        # Update RAG with current wedding data
        if active_wedding:
            events = WeddingEvent.query.filter_by(wedding_id=active_wedding.wedding_id).all()
            chatbot.update_wedding_context(active_wedding, events)
        
        # Get conversation context
        chat_session = ChatSession.query.filter_by(session_id=session_id).first()
        context = chat_session.get_context() if chat_session else {}
        
        # Generate response using custom model with RAG and context
        response = chatbot.generate_response(question, context)
        
        print(f"Generated response: {response}")
        
        # Update conversation context
        new_context = chatbot.rag.update_conversation_context(question, response)
        if chat_session:
            chat_session.set_context(new_context)
        
        # Store in database
        user_query = UserQuery(
            wedding_id=wedding_id,
            question=question,
            generated_response=response,
            user_session=session_id
        )
        db.session.add(user_query)
        
        # Update session count
        if chat_session:
            chat_session.query_count += 1
        else:
            chat_session = ChatSession(
                session_id=session_id, 
                wedding_id=wedding_id,
                query_count=1,
                conversation_context=json.dumps(new_context)
            )
            db.session.add(chat_session)
        
        db.session.commit()
        
        response_data = {
            'question': question,
            'response': response,
            'session_id': session_id,
            'model_used': 'custom_fine_tuned' if chatbot.model is not None else 'fallback',
            'rag_used': True,
            'context_used': bool(new_context)
        }
        
        if active_wedding:
            response_data['wedding_couple'] = f"{active_wedding.groom_preferred_name} & {active_wedding.bride_preferred_name}"
        
        print("Sending response:", response_data)
        return jsonify(response_data)
        
    except Exception as e:
        print(f"Error in chat endpoint: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Internal server error: {str(e)}'}), 500

@app.route('/api/wedding/upload', methods=['POST'])
@admin_required
def upload_wedding_details():
    print("Started json")
    """Upload wedding details via JSON - FIXED VERSION"""
    try:
        print("Upload endpoint called")
        
        if 'json_file' in request.files:
            # File upload
            file = request.files['json_file']
            print(f"File received: {file.filename}")
            
            if file.filename == '':
                return jsonify({'error': 'No file selected'}), 400
            
            if not file.filename.endswith('.json'):
                return jsonify({'error': 'Please upload a JSON file'}), 400
            
            json_data = file.read().decode('utf-8')
            print("JSON file read successfully")
            
        elif request.is_json and 'wedding_data' in request.json:
            # Direct JSON data from text area
            json_data = request.json.get('wedding_data')
            print("JSON data received from text area")
            
        else:
            return jsonify({'error': 'No wedding data provided'}), 400
        
        # Validate JSON
        try:
            parsed_data = json.loads(json_data)
            print("JSON validation successful")
        except json.JSONDecodeError as e:
            return jsonify({'error': f'Invalid JSON format: {str(e)}'}), 400
        
        # Process the wedding data
        wedding = process_wedding_json(parsed_data)
        
        return jsonify({
            'message': 'Wedding details uploaded successfully',
            'wedding_id': wedding.wedding_id,
            'couple': f"{wedding.groom_preferred_name} & {wedding.bride_preferred_name}",
            'events_count': WeddingEvent.query.filter_by(wedding_id=wedding.wedding_id).count()
        })
        
    except Exception as e:
        print(f"Error in upload_wedding_details: {str(e)}")
        return jsonify({'error': f'Error processing wedding data: {str(e)}'}), 400

@app.route('/api/wedding/text-upload', methods=['POST'])
@admin_required
def upload_wedding_text():
    """Upload wedding details via text - SEPARATE ENDPOINT"""
    try:
        data = request.json
        json_text = data.get('wedding_data')
        
        if not json_text:
            return jsonify({'error': 'No wedding data provided'}), 400
        
        print("Received JSON text upload")
        
        # Validate JSON
        try:
            parsed_data = json.loads(json_text)
        except json.JSONDecodeError as e:
            return jsonify({'error': f'Invalid JSON format: {str(e)}'}), 400
        
        # Process the wedding data
        wedding = process_wedding_json(parsed_data)
        
        return jsonify({
            'message': 'Wedding details uploaded successfully from text',
            'wedding_id': wedding.wedding_id,
            'couple': f"{wedding.groom_preferred_name} & {wedding.bride_preferred_name}",
            'events_count': WeddingEvent.query.filter_by(wedding_id=wedding.wedding_id).count()
        })
        
    except Exception as e:
        print(f"Error in upload_wedding_text: {str(e)}")
        return jsonify({'error': f'Error processing wedding data: {str(e)}'}), 400

@app.route('/api/wedding/manual', methods=['POST'])
@admin_required
def add_wedding_manual():
    """Add wedding details manually via form"""
    try:
        data = request.json
        print("Manual form data received")
        
        # Validate required fields
        required_fields = [
            'groom_full_name', 'groom_preferred_name', 'bride_full_name', 
            'bride_preferred_name', 'wedding_hashtag', 'rsvp_contact',
            'rsvp_phone', 'rsvp_email', 'rsvp_deadline', 'general_contact_email',
            'general_contact_phone'
        ]
        
        for field in required_fields:
            if not data.get(field):
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Deactivate all existing weddings
        deactivate_all_weddings()
        
        # Create new wedding
        wedding = WeddingDetails(
            is_active=True,
            # Couple information
            bride_full_name=data['bride_full_name'],
            bride_preferred_name=data['bride_preferred_name'],
            bride_pronunciation=data.get('bride_pronunciation', ''),
            groom_full_name=data['groom_full_name'],
            groom_preferred_name=data['groom_preferred_name'],
            groom_pronunciation=data.get('groom_pronunciation', ''),
            wedding_hashtag=data['wedding_hashtag'],
            love_story=data.get('love_story', ''),
            # Logistics
            rsvp_contact=data['rsvp_contact'],
            rsvp_phone=data['rsvp_phone'],
            rsvp_email=data['rsvp_email'],
            rsvp_deadline=data['rsvp_deadline'],
            general_contact_email=data['general_contact_email'],
            general_contact_phone=data['general_contact_phone'],
            parking_info=data.get('parking_info', ''),
            transport_info=data.get('transport_info', ''),
            accommodation_info=data.get('accommodation_info', ''),
            accessibility_info=data.get('accessibility_info', ''),
            emergency_info=data.get('emergency_info', ''),
            weather_plan=data.get('weather_plan', ''),
            wifi_info=data.get('wifi_info', ''),
            seating_info=data.get('seating_info', ''),
            social_media_policy=data.get('social_media_policy', ''),
            security_policy=data.get('security_policy', ''),
            lost_found=data.get('lost_found', '')
        )
        
        db.session.add(wedding)
        db.session.flush()  # Get the wedding ID
        
        # Add events
        events_count = 0
        for event_data in data.get('events', []):
            # Validate event required fields
            event_required = ['event_name', 'date', 'date_human', 'time', 'venue_name', 'venue_address']
            if not all(event_data.get(field) for field in event_required):
                continue  # Skip invalid events
                
            event = WeddingEvent(
                wedding_id=wedding.wedding_id,
                event_name=event_data['event_name'],
                date=event_data['date'],
                date_human=event_data['date_human'],
                time=event_data['time'],
                venue_name=event_data['venue_name'],
                venue_address=event_data['venue_address'],
                dress_code=event_data.get('dress_code', ''),
                notes=event_data.get('notes', '')
            )
            db.session.add(event)
            events_count += 1
        
        db.session.commit()
        
        return jsonify({
            'message': 'Wedding details added successfully',
            'wedding_id': wedding.wedding_id,
            'couple': f"{wedding.groom_preferred_name} & {wedding.bride_preferred_name}",
            'events_count': events_count
        })
        
    except Exception as e:
        db.session.rollback()
        print(f"Error in add_wedding_manual: {str(e)}")
        return jsonify({'error': f'Error adding wedding details: {str(e)}'}), 400

@app.route('/api/wedding/<wedding_id>', methods=['GET', 'PUT', 'DELETE'])
@admin_required
def manage_wedding(wedding_id):
    """Get, update, or delete specific wedding"""
    wedding = WeddingDetails.query.filter_by(wedding_id=wedding_id).first_or_404()
    
    if request.method == 'GET':
        # Return wedding details as JSON
        events = WeddingEvent.query.filter_by(wedding_id=wedding_id).all()
        
        wedding_data = {
            'Couple': {
                'bride': {
                    'full_name': wedding.bride_full_name,
                    'preferred_name': wedding.bride_preferred_name,
                    'pronunciation': wedding.bride_pronunciation
                },
                'groom': {
                    'full_name': wedding.groom_full_name,
                    'preferred_name': wedding.groom_preferred_name,
                    'pronunciation': wedding.groom_pronunciation
                },
                'wedding_hashtag': wedding.wedding_hashtag,
                'love_story_short': wedding.love_story
            },
            'Events': {},
            'Logistics': {
                'RSVP': {
                    'contact_name': wedding.rsvp_contact,
                    'phone': wedding.rsvp_phone,
                    'email': wedding.rsvp_email,
                    'deadline': wedding.rsvp_deadline
                },
                'GeneralContact': {
                    'email': wedding.general_contact_email,
                    'phone': wedding.general_contact_phone
                }
            }
        }
        
        for event in events:
            wedding_data['Events'][event.event_name] = {
                'date': event.date,
                'date_human': event.date_human,
                'time': event.time,
                'venue': {
                    'name': event.venue_name,
                    'address': event.venue_address
                },
                'dress_code': event.dress_code,
                'notes': event.notes
            }
        
        return jsonify(wedding_data)
    
    elif request.method == 'PUT':
        # Update wedding
        data = request.json
        for field in ['bride_full_name', 'bride_preferred_name', 'bride_pronunciation',
                     'groom_full_name', 'groom_preferred_name', 'groom_pronunciation',
                     'wedding_hashtag', 'love_story', 'rsvp_contact', 'rsvp_phone',
                     'rsvp_email', 'rsvp_deadline', 'general_contact_email', 
                     'general_contact_phone']:
            if field in data:
                setattr(wedding, field, data[field])
        
        db.session.commit()
        return jsonify({'message': 'Wedding updated successfully'})
    
    elif request.method == 'DELETE':
        # Delete wedding and all associated data
        WeddingEvent.query.filter_by(wedding_id=wedding_id).delete()
        UserQuery.query.filter_by(wedding_id=wedding_id).delete()
        ChatSession.query.filter_by(wedding_id=wedding_id).delete()
        db.session.delete(wedding)
        db.session.commit()
        return jsonify({'message': 'Wedding deleted successfully'})

@app.route('/api/wedding/<wedding_id>/activate', methods=['POST'])
@admin_required
def activate_wedding(wedding_id):
    """Activate a specific wedding"""
    deactivate_all_weddings()
    wedding = WeddingDetails.query.filter_by(wedding_id=wedding_id).first_or_404()
    wedding.is_active = True
    db.session.commit()
    return jsonify({'message': 'Wedding activated successfully'})

@app.route('/api/event/<wedding_id>', methods=['POST'])
@admin_required
def add_event(wedding_id):
    """Add a single event to a wedding"""
    try:
        data = request.json
        wedding = WeddingDetails.query.filter_by(wedding_id=wedding_id).first_or_404()
        
        # Validate required fields
        required_fields = ['event_name', 'date', 'date_human', 'time', 'venue_name', 'venue_address']
        for field in required_fields:
            if not data.get(field):
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        event = WeddingEvent(
            wedding_id=wedding_id,
            event_name=data['event_name'],
            date=data['date'],
            date_human=data['date_human'],
            time=data['time'],
            venue_name=data['venue_name'],
            venue_address=data['venue_address'],
            dress_code=data.get('dress_code', ''),
            notes=data.get('notes', '')
        )
        
        db.session.add(event)
        db.session.commit()
        
        return jsonify({'message': 'Event added successfully'})
        
    except Exception as e:
        db.session.rollback()
        return jsonify({'error': f'Error adding event: {str(e)}'}), 400

@app.route('/api/event/<int:event_id>', methods=['PUT', 'DELETE'])
@admin_required
def manage_event(event_id):
    """Update or delete an event"""
    event = WeddingEvent.query.get_or_404(event_id)
    
    if request.method == 'PUT':
        data = request.json
        for field in ['event_name', 'date', 'date_human', 'time', 'venue_name', 
                     'venue_address', 'dress_code', 'notes']:
            if field in data:
                setattr(event, field, data[field])
        
        db.session.commit()
        return jsonify({'message': 'Event updated successfully'})
    
    elif request.method == 'DELETE':
        db.session.delete(event)
        db.session.commit()
        return jsonify({'message': 'Event deleted successfully'})

@app.route('/api/analytics')
@admin_required
def get_analytics():
    active_wedding = get_active_wedding()
    if not active_wedding:
        return jsonify({'error': 'No active wedding'}), 400
    
    wedding_id = active_wedding.wedding_id
    
    # Query statistics
    total_queries = UserQuery.query.filter_by(wedding_id=wedding_id).count()
    unique_sessions = ChatSession.query.filter_by(wedding_id=wedding_id).count()
    
    # Most common questions
    from sqlalchemy import func
    common_questions = db.session.query(
        UserQuery.question, 
        func.count(UserQuery.id).label('count')
    ).filter_by(wedding_id=wedding_id)\
     .group_by(UserQuery.question)\
     .order_by(func.count(UserQuery.id).desc()).limit(10).all()
    
    # Daily query count - SIMPLIFIED approach
    daily_queries_raw = db.session.query(
        UserQuery.created_at
    ).filter_by(wedding_id=wedding_id).all()
    
    # Process dates manually
    from collections import defaultdict
    daily_counts = defaultdict(int)
    for query in daily_queries_raw:
        date_str = query.created_at.strftime('%Y-%m-%d')
        daily_counts[date_str] += 1
    
    # Convert to sorted lists
    dates_sorted = sorted(daily_counts.keys())
    counts_sorted = [daily_counts[date] for date in dates_sorted]
    
    # Session activity
    session_activity = ChatSession.query.filter_by(wedding_id=wedding_id)\
                                      .order_by(ChatSession.query_count.desc()).limit(10).all()
    
    # Prepare data for charts
    common_questions_data = {
        'questions': [q[0][:50] + '...' if len(q[0]) > 50 else q[0] for q in common_questions],
        'counts': [q[1] for q in common_questions]
    }
    
    daily_data = {
        'dates': dates_sorted,
        'counts': counts_sorted
    }
    
    session_data = {
        'sessions': [s.session_id[:8] + '...' for s in session_activity],
        'counts': [s.query_count for s in session_activity]
    }
    
    return jsonify({
        'total_queries': total_queries,
        'unique_sessions': unique_sessions,
        'common_questions': common_questions_data,
        'daily_queries': daily_data,
        'session_activity': session_data,
        'active_wedding': f"{active_wedding.groom_preferred_name} & {active_wedding.bride_preferred_name}"
    })

@app.route('/api/analytics/charts')
@admin_required
def get_analytics_charts():
    """Return Plotly charts for analytics"""
    active_wedding = get_active_wedding()
    if not active_wedding:
        return jsonify({'error': 'No active wedding'}), 400
    
    # Get analytics data directly 
    wedding_id = active_wedding.wedding_id
    
    # Query data directly for charts
    from sqlalchemy import func
    
    # Most common questions
    common_questions = db.session.query(
        UserQuery.question, 
        func.count(UserQuery.id).label('count')
    ).filter_by(wedding_id=wedding_id)\
     .group_by(UserQuery.question)\
     .order_by(func.count(UserQuery.id).desc()).limit(10).all()
    
    # Daily queries
    daily_queries_raw = db.session.query(
        UserQuery.created_at
    ).filter_by(wedding_id=wedding_id).all()
    
    from collections import defaultdict
    daily_counts = defaultdict(int)
    for query in daily_queries_raw:
        date_str = query.created_at.strftime('%Y-%m-%d')
        daily_counts[date_str] += 1
    
    dates_sorted = sorted(daily_counts.keys())
    counts_sorted = [daily_counts[date] for date in dates_sorted]
    
    # Session activity
    session_activity = ChatSession.query.filter_by(wedding_id=wedding_id)\
                                      .order_by(ChatSession.query_count.desc()).limit(10).all()
    
    charts = {}
    
    # Most common questions chart
    if common_questions:
        questions = [q[0][:50] + '...' if len(q[0]) > 50 else q[0] for q in common_questions]
        counts = [q[1] for q in common_questions]
        
        fig1 = px.bar(
            x=counts,
            y=questions,
            orientation='h',
            title='Most Common Questions',
            labels={'x': 'Count', 'y': 'Questions'}
        )
        fig1.update_layout(height=400, showlegend=False)
        charts['chart1'] = plotly.io.to_json(fig1)
    
    # Daily queries chart
    if dates_sorted:
        fig2 = px.line(
            x=dates_sorted,
            y=counts_sorted,
            title='Daily Query Volume',
            labels={'x': 'Date', 'y': 'Number of Queries'}
        )
        fig2.update_layout(height=300, showlegend=False)
        charts['chart2'] = plotly.io.to_json(fig2)
    
    # Session activity chart
    if session_activity:
        sessions = [s.session_id[:8] + '...' for s in session_activity]
        session_counts = [s.query_count for s in session_activity]
        
        fig3 = px.bar(
            x=sessions,
            y=session_counts,
            title='Most Active Sessions',
            labels={'x': 'Session ID', 'y': 'Query Count'}
        )
        fig3.update_layout(height=300, showlegend=False)
        charts['chart3'] = plotly.io.to_json(fig3)
    
    return jsonify(charts)

@app.route('/api/export-data')
@admin_required
def export_data():
    """Export all data as Excel file"""
    active_wedding = get_active_wedding()
    if not active_wedding:
        return jsonify({'error': 'No active wedding'}), 400
    
    wedding_id = active_wedding.wedding_id
    
    queries = UserQuery.query.filter_by(wedding_id=wedding_id).all()
    sessions = ChatSession.query.filter_by(wedding_id=wedding_id).all()
    events = WeddingEvent.query.filter_by(wedding_id=wedding_id).all()
    wedding_details = WeddingDetails.query.filter_by(wedding_id=wedding_id).all()
    
    # Create DataFrames
    queries_data = []
    for q in queries:
        queries_data.append({
            'id': q.id,
            'question': q.question,
            'response': q.generated_response,
            'session': q.user_session,
            'timestamp': q.created_at
        })
    
    sessions_data = []
    for s in sessions:
        sessions_data.append({
            'session_id': s.session_id,
            'query_count': s.query_count,
            'created_at': s.created_at
        })
    
    events_data = []
    for e in events:
        events_data.append({
            'event_name': e.event_name,
            'date': e.date_human,
            'time': e.time,
            'venue': e.venue_name,
            'address': e.venue_address,
            'dress_code': e.dress_code,
            'notes': e.notes
        })
    
    wedding_data = []
    for w in wedding_details:
        wedding_data.append({
            'bride_name': w.bride_full_name,
            'bride_preferred_name': w.bride_preferred_name,
            'groom_name': w.groom_full_name,
            'groom_preferred_name': w.groom_preferred_name,
            'wedding_hashtag': w.wedding_hashtag,
            'rsvp_contact': w.rsvp_contact,
            'rsvp_phone': w.rsvp_phone,
            'rsvp_email': w.rsvp_email
        })
    
    # Create DataFrames
    queries_df = pd.DataFrame(queries_data) if queries_data else pd.DataFrame()
    sessions_df = pd.DataFrame(sessions_data) if sessions_data else pd.DataFrame()
    events_df = pd.DataFrame(events_data) if events_data else pd.DataFrame()
    wedding_df = pd.DataFrame(wedding_data) if wedding_data else pd.DataFrame()
    
    # Create Excel file with multiple sheets
    from io import BytesIO
    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        if not queries_df.empty:
            queries_df.to_excel(writer, sheet_name='User Queries', index=False)
        if not sessions_df.empty:
            sessions_df.to_excel(writer, sheet_name='Chat Sessions', index=False)
        if not events_df.empty:
            events_df.to_excel(writer, sheet_name='Wedding Events', index=False)
        if not wedding_df.empty:
            wedding_df.to_excel(writer, sheet_name='Wedding Details', index=False)
    
    output.seek(0)
    
    return send_file(
        output,
        mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        as_attachment=True,
        download_name=f'wedding_chatbot_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    )

@app.route('/health')
def health_check():
    """Health check endpoint"""
    active_wedding = get_active_wedding()
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'active_wedding': bool(active_wedding),
        'model_loaded': chatbot.model is not None,
        'model_type': 'custom_fine_tuned' if chatbot.model is not None else 'fallback',
        'total_weddings': WeddingDetails.query.count(),
        'total_queries': UserQuery.query.count(),
        'total_events': WeddingEvent.query.count()
    })

@app.route('/model-status')
@admin_required
def model_status():
    """Check model status"""
    return jsonify({
        'model_loaded': chatbot.model is not None,
        'model_path': CUSTOM_MODEL_PATH,
        'model_exists': os.path.exists(CUSTOM_MODEL_PATH),
        'device': str(chatbot.model.device) if chatbot.model else 'none'
    })

@app.route('/debug/database')
@admin_required
def debug_database():
    """Debug endpoint to check database contents"""
    weddings = WeddingDetails.query.all()
    events = WeddingEvent.query.all()
    queries = UserQuery.query.all()
    sessions = ChatSession.query.all()
    
    return jsonify({
        'weddings': [{
            'id': w.id,
            'wedding_id': w.wedding_id,
            'couple': f"{w.groom_preferred_name} & {w.bride_preferred_name}",
            'is_active': w.is_active,
            'created_at': w.created_at.isoformat()
        } for w in weddings],
        'events': [{
            'id': e.id,
            'wedding_id': e.wedding_id,
            'event_name': e.event_name,
            'date': e.date
        } for e in events],
        'queries_count': len(queries),
        'sessions_count': len(sessions)
    })

# Create default admin user
def create_default_admin():
    """Create default admin user if not exists"""
    admin = User.query.filter_by(username='admin').first()
    if not admin:
        admin = User(username='admin', email='admin@weddingbot.com', is_admin=True)
        admin.set_password('admin123')  
        db.session.add(admin)
        db.session.commit()
        print("Default admin user created: admin / admin123")

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Resource not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

# Initialize database
with app.app_context():
    try:
        db.create_all()
        create_default_admin()
        print("Database initialized successfully!")
        print(f"Current stats:")
        print(f"   Weddings: {WeddingDetails.query.count()}")
        print(f"   Events: {WeddingEvent.query.count()}")
        print(f"   Queries: {UserQuery.query.count()}")
        print(f"   Sessions: {ChatSession.query.count()}")
        print(f"   Users: {User.query.count()}")
        
        try:
            from sqlalchemy import text
            db.session.execute(text('ALTER TABLE chat_session ADD COLUMN conversation_context TEXT'))
            db.session.commit()
            print("Database schema updated with conversation_context!")
        except Exception as e:
            print(f"Schema update note: {e}")
            
    except Exception as e:
        print(f"Database initialization failed: {e}")

if __name__ == '__main__':
    print("Starting Your Custom Wedding Chatbot Application...")
    print(f"Model path: {CUSTOM_MODEL_PATH}")
    print(f"Model loaded: {chatbot.model is not None}")
    print("Available routes:")
    print("  /              - Landing page")
    print("  /chat          - Chat interface (requires login)")
    print("  /login         - Login page")
    print("  /register      - Registration page")
    print("  /admin         - Admin dashboard (requires admin login)")
    print("  /health        - Health check")
    print("  /model-status  - Model status (admin only)")
    print("  /debug/database- Database debug (admin only)")
    print("  /api/chat      - Chat API endpoint (requires login)")
    print("  /api/analytics - Analytics data (admin only)")
    print("\n Default Admin Credentials:")
    print("  Username: admin")
    print("  Password: admin123")
    
    app.run(debug=True, host='0.0.0.0', port=5000)