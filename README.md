# 🤖 Instruction Fine-Tuning Based Wedding Chatbot

## Overview
This project presents an **AI-powered wedding chatbot** designed to provide **real-time, context-aware answers** to wedding-related queries such as event schedules, venues, dress codes, RSVP details, and logistics.
The chatbot is built using **fine-tuned large language models (LLaMA-3-8B and DeepSeek-R1)** and enhanced with **Retrieval-Augmented Generation (RAG)** to ensure factual and context-consistent responses.

The system supports both **guest interaction** and an **administrator dashboard** for managing wedding data, monitoring user queries, and analyzing chatbot performance.

---

## Key Features
- Instruction fine-tuned chatbot for wedding-specific queries
- Context-aware responses using Retrieval-Augmented Generation (RAG)
- Support for follow-up and multi-turn conversations
- Admin dashboard for event and data management
- Analytics for query trends and chatbot usage
- Scalable architecture supporting multiple weddings

---

## System Architecture
The system follows a **three-layer architecture**:

Frontend (HTML, CSS, JavaScript)  
↓  
Backend (Flask – Python REST APIs)  
↓  
Model & Data Layer (LLMs + RAG + MySQL)

---

## Tech Stack
- Backend: Python, Flask, SQLAlchemy
- Models: LLaMA-3-8B, DeepSeek-R1 (fine-tuned with LoRA)
- AI Techniques: Instruction Fine-Tuning, Retrieval-Augmented Generation (RAG)
- Database: MySQL
- Frontend: HTML, CSS, JavaScript, Bootstrap
- Tools: Hugging Face Transformers, TensorFlow, PyTorch, NLTK, SpaCy

---

## Dataset & Model Training
- Wedding-specific dataset in JSONL format
- Over 2,000 augmented queries
- Query categories: event time, venue, dress code, RSVP, logistics
- Data preprocessing: tokenization, lemmatization, stopword removal
- Evaluation metrics:
  - Exact Match
  - ROUGE-L
  - BLEU
  - F1-Score

---

## Model Performance Summary
- DeepSeek-R1 demonstrated stronger robustness on complex queries
- Improved Exact Match (+20%) on hard datasets
- Higher Key Information Score compared to LLaMA-3-8B
- LLaMA-3-8B performed well on simple queries but degraded on complex inputs

---

## Application Workflow
1. User submits a wedding-related query
2. Backend processes request and retrieves conversation context
3. RAG fetches relevant wedding data
4. Fine-tuned model generates a response
5. Response validated against factual data
6. Context updated for follow-up questions
7. Final answer displayed to the user

---

## Admin Capabilities
- Upload and manage wedding event data
- View active sessions and query statistics
- Monitor frequently asked questions
- Analyze chatbot usage trends
- Manage administrator access control

---

## How to Run (High-Level)
```bash
python app.py
```
Access the application at:
http://localhost:5000

---

## Challenges & Limitations
- Long-context conversation handling
- Computational cost of large language models
- Ambiguous or vague user queries
- Real-time inference performance tuning

---

## Future Enhancements
- Multilingual chatbot support
- Voice-based interaction
- Faster inference and model optimization
- Advanced sentiment analysis
- Integration with external wedding planning platforms
- Enhanced long-context memory handling

---

## Author
**Manohar Rangapuram**  
M.S. in Computer Science  
University of Massachusetts Dartmouth

---

## License
This project is developed for academic and research purposes.
