# RAG Assignment 04 – Flask Chatbot and Deployment

**Course:** Artificial Intelligence, Semester 5, The University of Lahore  
**Foundation:** Assignment 03 – Astra DB document ingestion and retrieval

## Overview
This project extends Assignment 03 into a web-based RAG question-answering application. The existing three text documents, `ingest.py`, embedding model (`all-MiniLM-L6-v2`) and Astra DB collection (`course_docs`) are reused. Flask serves the chatbot page and `/ask` API. The API retrieves the top three relevant chunks from Astra DB and sends that context to Groq's `openai/gpt-oss-120b` model. The model is instructed to answer only from the retrieved context and to say when information is unavailable.

## Project structure
```
app.py                  Flask routes: GET / and POST /ask
rag.py                  Astra DB retrieval and Groq answer generation
ingest.py               Original Assignment 03 ingestion script
data/                   Original three text documents
templates/index.html    Chatbot frontend
requirements.txt        Python dependencies
.env.example            Credential template (copy to .env)
.gitignore              Excludes private credentials and generated files
```

## Requirements
- Python 3.10 or newer
- Existing active Astra DB Serverless vector database and `course_docs` collection from Assignment 03
- Groq API key

## Local setup
1. Open this project folder in a terminal.
2. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   ```
3. Activate it:
   - Windows: `.venv\Scripts\activate`
   - macOS/Linux: `source .venv/bin/activate`
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Copy `.env.example` to a new file named `.env`.
6. Fill in the existing Astra DB endpoint and application token, and your Groq API key. Never upload `.env` or real keys to GitHub or the submission ZIP.
7. Start the Flask application:
   ```bash
   python app.py
   ```
8. Open `http://127.0.0.1:5000` in a browser.

**Important:** Since the Assignment 03 database already contains the documents, do not run `python ingest.py` again unless you intentionally need to refresh the stored documents. The `ingest.py` file is retained unchanged.

## API
`POST /ask` accepts JSON:
```json
{"question": "What are the library rules?"}
```
Successful response:
```json
{"answer": "...", "sources": ["library_rules.txt"]}
```
An empty question returns HTTP 400. Processing/API errors are logged by Flask and return HTTP 500 with an error message.

## Required local tests
Test at least:
1. Three questions that are answered by the provided documents.
2. One unrelated question; the assistant should state that the information is unavailable in the documents.
3. An empty question; the frontend/API should reject it.

Suggested questions:
- What are the library opening hours?
- What is the attendance requirement to sit the final exam?
- What is overfitting and how can it be reduced?
- Who won the FIFA World Cup?

Capture screenshots of the chatbot answers and source filenames, plus the empty-question validation.

## PythonAnywhere deployment outline
1. Upload and extract the ZIP in your PythonAnywhere home directory.
2. Create a virtual environment using an available Python version 3.10 or newer and install `requirements.txt`.
3. In the Web tab, create a Manual configuration web app using the same Python version.
4. Set the source directory to `/home/USERNAME/rag-assignment` and virtualenv to `/home/USERNAME/.virtualenvs/rag-env` (replace `USERNAME`).
5. Create a private `.env` file on the server with all three credentials. Do not include it in the ZIP.
6. Set the WSGI configuration file to:
   ```python
   import sys
   from dotenv import load_dotenv

   path = "/home/USERNAME/rag-assignment"
   sys.path.insert(0, path)
   load_dotenv(path + "/.env")

   from app import app as application
   ```
7. Reload the web app and test the public URL.
8. If Astra DB, Groq or Hugging Face access is blocked by the hosting plan, save the error-log evidence and consult the instructor. Do not claim deployment succeeded until the hosted app works.

## Submission checklist
- Complete project ZIP without real API keys
- README and `.env.example`
- Local test screenshots (three document-related questions, one unrelated question, empty question)
- Hosted test screenshots and public URL, or deployment error evidence plus working local demo if hosting is blocked
