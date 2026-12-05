"""Retrieve relevant chunks from Astra DB and generate grounded answers with Groq."""
import os
import sys
from functools import lru_cache

from astrapy import DataAPIClient
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "course_docs"
MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-120b"
TOP_K = 3


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the same embedding model used by Assignment 03, once per process."""
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def get_collection():
    load_dotenv()
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    if not endpoint or not token:
        raise RuntimeError("Missing ASTRA_DB_API_ENDPOINT or ASTRA_DB_APPLICATION_TOKEN in .env")
    db = DataAPIClient(token).get_database_by_api_endpoint(endpoint)
    return db.get_collection(COLLECTION_NAME)


def retrieve(collection, model, question, k=TOP_K):
    """Return the k nearest stored text chunks for a question."""
    question_vector = model.encode(question).tolist()
    cursor = collection.find(
        {},
        sort={"$vector": question_vector},
        limit=k,
        projection={"text": True, "source": True},
        include_similarity=True,
    )
    return list(cursor)


def answer_question(question):
    """Retrieve top-three context and ask Groq to answer only from that context."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GROQ_API_KEY. Add it to your .env file.")

    collection = get_collection()
    model = get_embedding_model()
    results = retrieve(collection, model, question, TOP_K)

    if not results:
        return "I could not find relevant information in the available documents.", []

    context_parts = []
    sources = []
    for item in results:
        source = item.get("source", "unknown")
        text = item.get("text", "")
        context_parts.append(f"Source: {source}\nContent: {text}")
        if source not in sources:
            sources.append(source)

    context = "\n\n---\n\n".join(context_parts)
    prompt = (
        "Answer the user's question using only the document context provided below. "
        "Do not use outside knowledge or invent facts. If the context does not contain "
        "the answer, clearly say that the information is not available in the provided documents. "
        "Be clear and concise.\n\n"
        f"DOCUMENT CONTEXT:\n{context}\n\n"
        f"USER QUESTION:\n{question}"
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a careful university document assistant. Follow the context-only rule exactly.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )
    answer = completion.choices[0].message.content or "No answer was generated."
    return answer, sources


def show(question, results):
    print(f"\nQuestion: {question}")
    print("=" * 70)
    for rank, doc in enumerate(results, start=1):
        print(f"[{rank}] source: {doc.get('source', 'unknown')}   similarity: {doc.get('$similarity', 0):.3f}")
        print(doc.get("text", ""))
        print("-" * 70)


def main():
    collection = get_collection()
    model = get_embedding_model()
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        show(question, retrieve(collection, model, question))
        return
    while True:
        question = input("\nAsk a question (or 'quit'): ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        show(question, retrieve(collection, model, question))


if __name__ == "__main__":
    main()
