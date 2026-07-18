# Chat With Your Documents — RAG Assistant

A Streamlit app that lets you upload PDF, DOCX, or TXT files and ask questions answered strictly
from the content of those documents, with a "Sources used" citation panel on every answer.

## How it works

1. **Load** — extract text from uploaded PDF/DOCX/TXT files.
2. **Chunk** — split text into overlapping word-window chunks for better retrieval.
3. **Embed & store** — embed chunks locally with `sentence-transformers` (`all-MiniLM-L6-v2`) and
   persist them in a per-session ChromaDB collection.
4. **Retrieve** — on each question, fetch the top-k most relevant chunks.
5. **Generate** — send the question + retrieved chunks to Groq's LLM API, streamed live, grounded
   strictly in the retrieved context — with the exact sources shown alongside the answer.

## Features

- Multi-file upload (PDF, DOCX, TXT), indexed incrementally per session
- Live streaming answers with a "Sources used" expander showing which chunks grounded the reply
- Sidebar controls: model choice, temperature, max tokens, and number of chunks retrieved (k)
- Chat history persisted in `st.session_state` across reruns

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in your GROQ_API_KEY (and GEMINI_API_KEY if used)
streamlit run app.py
```

## Stack

Python · Streamlit · LangChain-style RAG pipeline (hand-rolled) · ChromaDB · Sentence-Transformers ·
Groq API

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, session state, upload/index/chat flow |
| `file_loader.py` | Extracts text from PDF/DOCX/TXT uploads |
| `chunker.py` | Splits text into overlapping chunks |
| `vector_store.py` | ChromaDB wrapper: add texts, similarity search, reset |
| `rag.py` | Builds the grounded prompt/messages from retrieved chunks |
| `llm.py` | Groq client + streaming completion |
| `config.py` | Models, chunking, retrieval, and system-prompt configuration |

Built as part of the Softpro School of AI (SSAI-101) Generative AI internship.
