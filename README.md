# RAG System - Document Search Application

This is a Retrieval-Augmented Generation (RAG) system that allows users to search through PDF documents and get AI-powered answers based on the document content.

## Features

- **Document Processing**: Automatically processes all PDF files in the `data` directory
- **Semantic Search**: Uses embeddings to find the most relevant document chunks
- **AI-Powered Answers**: Uses Groq's Llama model to generate contextual answers
- **Document Ranking**: Ranks documents by relevance to the query
- **Web Interface**: Simple and intuitive web interface for searching
- **Real-time Updates**: Reloads latest files from data directory on each search

## Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Add PDF Files**:
   - Place your PDF files in the `data` directory
   - The system will automatically process them when you run a search

3. **Run the Application**:
   ```bash
   python app.py
   ```

4. **Access the Web Interface**:
   - Open your browser and go to `http://localhost:5000`
   - Enter your search query and click "Search"

## File Structure

```
├── app.py                 # Flask web application
├── rag_system.py         # Core RAG system logic
├── templates/
│   └── index.html        # Web interface template
├── data/                 # Directory for PDF files
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## How It Works

1. **Document Loading**: The system scans the `data` directory for PDF files
2. **Text Extraction**: Extracts text from all PDF pages using PyMuPDF
3. **Text Chunking**: Splits text into manageable chunks with overlap
4. **Embedding Generation**: Creates embeddings using SentenceTransformers
5. **Vector Storage**: Stores embeddings in ChromaDB for fast retrieval
6. **Search & Retrieval**: When you search, it finds the most relevant chunks
7. **Answer Generation**: Uses Groq's Llama model to generate contextual answers
8. **Document Ranking**: Ranks source documents by relevance

## API Endpoints

- `GET /`: Main search interface
- `POST /search`: Perform a search query
- `GET /status`: Check system status and available files

## Configuration

The Groq API key is set in the code. If you need to change it, modify the `GROQ_API_KEY` variable in `app.py`.

## Example Queries

- "What are the effects of radiation on bones?"
- "How does spaceflight affect aging biomarkers?"
- "What research has been done on plant biology in space?"

## Notes

- The system reprocesses all PDF files on each search to ensure you always have the latest data
- For better performance with large document collections, consider implementing incremental updates
- The system uses the Llama 3 70B model through Groq for answer generation