"""Flask web application for the Assignment 04 RAG chatbot."""
from flask import Flask, jsonify, render_template, request
from rag import answer_question

app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "")
    if not isinstance(question, str) or not question.strip():
        return jsonify({"error": "Please enter a question."}), 400

    try:
        answer, sources = answer_question(question.strip())
        return jsonify({"answer": answer, "sources": sources})
    except Exception:
        app.logger.exception("Error while processing chatbot question")
        return jsonify({"error": "The chatbot could not process your question. Check your API credentials, internet connection and server logs, then try again."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
