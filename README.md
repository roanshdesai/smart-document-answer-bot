# Smart Document Answer Bot

A RAG (retrieval-augmented generation) app that answers questions about your own PDF, DOCX and TXT files. Documents are split into chunks, embedded with `Alibaba-NLP/gte-base-en-v1.5`, stored in ChromaDB, and answered by an LLM on Groq. The front end is built with Streamlit.

## Files

- `rag.py`: loading, chunking, embedding and answering
- `main.py`: Streamlit front end
- `rag.ipynb`: notebook version used while building it

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your Groq API key
```

## Run

```bash
streamlit run main.py
```

Upload documents in the sidebar, click **Process Documents**, then ask a question.
