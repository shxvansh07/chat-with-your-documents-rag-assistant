<img src="docs/cover.png" width="100%" alt="Chat With Your Documents">

# Chat With Your Documents

Ask questions across PDF, DOCX and TXT files. Open **Sources used** under a streamed answer to inspect the passages the app retrieved.

[Run locally](#run-locally) · [Retrieval settings](config.py) · [Project notes](STUDY-AND-INTERVIEW-PREP.md)

## Try a question you can verify

Create `policy.txt` containing “Travel receipts are due within 14 days.” Upload it and ask **How long do I have to submit travel receipts?** Check the answer against `policy.txt` in the source panel. Then ask who approves expenses. The sample contains no approver, so a name would be unsupported.

## What happens to a question

| Stage | Implementation | Default behaviour |
| --- | --- | --- |
| Read | [File loader](file_loader.py) · [Chunker](chunker.py) | Split extracted text into 120-word windows with 20 words of overlap. |
| Index | [Vector store](vector_store.py) | Encode passages locally with `all-MiniLM-L6-v2` and store them in an in-memory Chroma collection. |
| Retrieve | [Application](app.py) | Rank by cosine similarity. Retrieve four passages by default, adjustable from one to eight. |
| Answer | [Prompt builder](rag.py) · [Streaming client](llm.py) | Send the question and retrieved context to Groq, then stream the response. |

## Run locally

Use a fresh Python environment in the repository root. These commands use a macOS or Linux shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Set `GROQ_API_KEY` in the local `.env` file, then run:

```bash
python -m streamlit run app.py
```

Keep the key out of version control. Use sample documents you have permission to send to Groq.

The first run downloads the embedding model. Allow network access for that download and for the Groq API. Streamlit keeps chat state across reruns. The index is ephemeral, so keep your original files. Source matches show which text was retrieved, but a match alone cannot verify an answer.

*Softpro School of AI · Generative AI internship · Mini-project 2*
