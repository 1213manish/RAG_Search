# RAG Search System

A robust Retrieval-Augmented Generation (RAG) system built with Python, LangChain, and FAISS. This project allows you to query your local documents (PDF, Docx, etc.) and get summarized answers using Groq's high-performance LLMs.

## 🚀 Features

- **Document Loading**: Support for PDF, DOCX, and other file formats via `langchain-community` and `unstructured`.
- **Vector Storage**: Efficient similarity search using `FAISS`.
- **Embeddings**: Local embedding generation via `sentence-transformers` (`all-MiniLM-L6-v2`).
- **LLM Integration**: Fast summarization using **Groq** (Llama 3 models).
- **Easy Retrieval**: Semantic search with adjustable context window.

## 🛠️ Project Structure

```text
├── data/               # Drop your documents here (.pdf, .docx, etc.)
├── src/
│   ├── data_loader.py  # Document processing and splitting
│   ├── embedding.py    # Embedding pipeline
│   ├── vectorstore.py  # FAISS index management
│   └── search.py       # RAG search and LLM summarization
├── main.py             # Main entry point
├── requirements.txt    # Python dependencies
└── .env.example        # Environment template
```

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/RATNESH2121/RAG_Search.git
   cd RAG_Search
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**:
   Create a `.env` file from the example:
   ```bash
   cp .env.example .env
   ```
   Add your `GROQ_API_KEY` to the `.env` file.

## 📖 Usage

1. Place your documents in the `data/` directory.
2. Run the main script to build the index (first time) and query:
   ```bash
   python main.py
   ```

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
