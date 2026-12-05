"""ingest.py - Load text files, chunk them, embed them and store them in Astra DB."""
import hashlib
import os
from pathlib import Path

from astrapy import DataAPIClient
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).parent / "data"
COLLECTION_NAME = "course_docs"
MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_WORDS = 150
OVERLAP_WORDS = 20


def chunk_text(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split text into chunks of ~`size` words, each sharing `overlap` words with the previous one."""
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def main():
    load_dotenv()
    endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    if not endpoint or not token:
        raise SystemExit("Missing ASTRA_DB_API_ENDPOINT or ASTRA_DB_APPLICATION_TOKEN in .env")

    client = DataAPIClient(token)
    db = client.get_database_by_api_endpoint(endpoint)
    collection = db.get_collection(COLLECTION_NAME)

    model = SentenceTransformer(MODEL_NAME)

    files = sorted(DATA_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {DATA_DIR}")

    total = 0
    for path in files:
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        if not chunks:
            continue
        embeddings = model.encode(chunks)

        docs = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            # Deterministic id: same file + same chunk number -> same record.
            doc_id = hashlib.sha1(f"{path.name}:{i}".encode()).hexdigest()
            docs.append({
                "_id": doc_id,
                "text": chunk,
                "source": path.name,
                "$vector": emb.tolist(),
            })

        # Remove old records of this file first so re-runs never create duplicates,
        # even if the file was edited and now has fewer chunks.
        collection.delete_many({"source": path.name})
        collection.insert_many(docs)
        total += len(docs)
        print(f"{path.name}: stored {len(docs)} chunks")

    print(f"Done. {total} chunks in '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
