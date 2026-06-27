import os
from flask import Flask, request, jsonify, render_template
from rag_esc import ingest, load_vectorstore, ask

app = Flask(__name__)

if os.path.exists("./chroma_db"):
    print("[App] ChromaDB found — loading existing index.")
    vectorstore = load_vectorstore()
else:
    print("[App] No ChromaDB found — running ingestion first.")
    vectorstore = ingest()

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data  = request.get_json()
    query = (data or {}).get("query", "").strip()

    if not query:
        return jsonify({"error": "Empty query"}), 400

    result = ask(query, vectorstore)

    return jsonify({
        "answer":     result["answer"],
        "escalated":  result["escalated"],
        "confidence": result["confidence"],
        "debug": {
            "best_score": round(result["best_score"], 4) if result["best_score"] else None,
            "sources":    result["sources"]
        }
    })


@app.route("/ingest", methods=["POST"])
def reingest():
    """Call this endpoint whenever you update policy.md."""
    global vectorstore
    vectorstore = ingest()
    return jsonify({"status": "ok", "message": "Re-ingestion complete."})


if __name__ == "__main__":
    app.run(debug=True, port=5000)