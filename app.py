import os
import time
from flask import Flask, request, jsonify, render_template

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

DB_PATH = "chroma_db"

app = Flask(__name__)

def load_vector_db():
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings
    )

def build_rag_chain():
    if not os.path.exists(DB_PATH) or not os.listdir(DB_PATH):
        print("CRITICAL: Vector database directory is empty! Run 'python ingest.py' first.")
        return None
        
    vectorstore = load_vector_db()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    llm = ChatOllama(model="llama3.2")

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a strict technical PDF assistant.\n\nUse ONLY the provided context to answer the question.\n\nIf you cannot find the answer, state explicitly 'I don't know'.\n\nContext:\n\n{context}"
        ),
        (
            "human",
            "{input}"
        )
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)

rag_chain = build_rag_chain()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global rag_chain
    if not rag_chain:
        return jsonify({"answer": "Database not initialized. Please run ingestion first.", "sources": [], "latency_ms": 0, "chunks": []}), 500

    question = request.json.get("question", "")
    if not question.strip():
        return jsonify({"error": "Empty query"}), 400

    
    start_time = time.time()
    response = rag_chain.invoke({"input": question})
    elapsed_time_ms = int((time.time() - start_time) * 1000)

    sources = []
    visualization_chunks = []
    
    if "context" in response:
        for idx, doc in enumerate(response["context"]):
            sources.append({
                "pdf": doc.metadata.get("source", "Unknown PDF"),
                "page": doc.metadata.get("page", "Unknown Page")
            })
            
            visualization_chunks.append({
                "rank": idx + 1,
                "text": doc.page_content,
                "source_file": doc.metadata.get("source"),
                "source_page": doc.metadata.get("page")
            })

    return jsonify({
        "answer": response.get("answer", "I don't know."),
        "sources": sources,
        "latency_ms": elapsed_time_ms,
        "chunks": visualization_chunks
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)