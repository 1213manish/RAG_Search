import os
import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch

if __name__ == "__main__":
    FAISS_DIR = "faiss_store"
    faiss_index_path = os.path.join(FAISS_DIR, "faiss.index")

    # Build the index if it doesn't exist yet
    if not os.path.exists(faiss_index_path):
        print("[INFO] No existing FAISS index found. Building from documents...")
        docs = load_all_documents("data")
        store = FaissVectorStore(FAISS_DIR)
        store.build_from_documents(docs)
        print("[INFO] FAISS index built successfully.")
    else:
        print("[INFO] Existing FAISS index found. Skipping build.")

    rag_search = RAGSearch()
    query = "What is attention mechanism?"
    summary = rag_search.search_and_summarize(query, top_k=3)
    print("\nSummary:", summary)
