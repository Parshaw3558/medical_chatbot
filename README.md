# 🩺 Medical Chatbot using LangChain, Groq, FAISS & Streamlit

An AI-powered Medical Chatbot built using:

- LangChain
- Groq LLM
- FAISS Vector Database
- Hugging Face Embeddings
- Streamlit

The chatbot answers medical-related questions from uploaded medical PDF documents using Retrieval-Augmented Generation (RAG).

---

# 🚀 Features

✅ Medical Question Answering  
✅ PDF-based Knowledge Retrieval  
✅ FAISS Vector Database  
✅ Groq LLM Integration  
✅ Streamlit Chat Interface  
✅ Source Document Retrieval  
✅ Conversational Chat History  
✅ Greeting Detection  

---

# 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Groq API
- FAISS
- Hugging Face Embeddings
- Sentence Transformers

---

# 📂 Project Structure

```bash
medical_chatbot/
│
├── app.py
├── connect_llm.py
├── memory_llm.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── medical_pdf.pdf
│
├── vectorstore/
│   └── db_faiss/
│       ├── index.faiss
│       └── index.pkl

# Clone Repository
git clone https://github.com/YOUR_USERNAME/medical_chatbot.git

cd medical_chatbot

# Create Virtual Environment
python -m venv venv

Activate Environment:
.\venv\Scripts\Activate.ps1

# Install Dependencies
pip install -r requirements.txt

## Screenshot: <img width="1757" height="863" alt="Screenshot 2026-05-21 160034" src="https://github.com/user-attachments/assets/622ac743-e678-4d6c-a762-6caf351d6459" />
<img width="1752" height="686" alt="Screenshot 2026-05-21 160019" src="https://github.com/user-attachments/assets/90da16eb-49f8-469f-9313-ddfca0fafd3f" />
<img width="840" height="707" alt="Screenshot 2026-05-21 154611" src="https://github.com/user-attachments/assets/4aac0827-07ca-4b7c-9e14-303eb9eb0358" />
<img width="1841" height="992" alt="Screenshot 2026-05-21 153903" src="https://github.com/user-attachments/assets/bf90e36b-d1a7-4ef3-a2de-6faf1d096634" />

# Groq Model Used
llama-3.1-8b-instant

# Embedding Model
sentence-transformers/all-MiniLM-L6-v2


