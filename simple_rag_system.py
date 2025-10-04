import os
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from document_filter import get_document_filter


class SimpleRAGSystem:
    def __init__(self, api_key, cache_dir=".cache", provider="gemini"):
        """
        Initialize the RAG system with API key.
        
        Args:
            api_key: API key for the LLM provider (Groq or Gemini)
            cache_dir: Directory for caching processed data
            provider: LLM provider - "gemini" or "groq" (default: "gemini")
        """
        self.provider = provider.lower()
        
        # Set environment variables and initialize LLM based on provider
        if self.provider == "gemini":
            self.llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-pro",
                temperature=0.7,
                google_api_key=api_key
            )
        elif self.provider == "groq":
            os.environ["GROQ_API_KEY"] = api_key
            self.llm = ChatGroq(model="meta-llama/llama-4-maverick-17b-128e-instruct")
        else:
            raise ValueError(f"Unsupported provider: {provider}. Use 'gemini' or 'groq'")
        
        # Cache directory for storing processed data
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        # Initialize document filter for fast pre-filtering
        self.doc_filter = get_document_filter(cache_dir)
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Initialize TF-IDF vectorizer for simple embeddings
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        # Storage for documents and embeddings
        self.chunked_texts = []
        self.embeddings_matrix = None
        self.data_hash = None
        
        # Setup prompt template
        self.prompt_template = """Answer the following question based only on the provided context:

Context:
{context}

Question: {question}

Answer:"""

    def _get_directory_hash(self, data_directory):
        """Generate hash of directory contents to detect changes."""
        file_stats = []
        for filename in sorted(os.listdir(data_directory)):
            if filename.endswith(".pdf"):
                filepath = os.path.join(data_directory, filename)
                stat = os.stat(filepath)
                file_stats.append(f"{filename}:{stat.st_mtime}:{stat.st_size}")
        
        combined = "|".join(file_stats)
        return hashlib.md5(combined.encode()).hexdigest()
    
    def _load_cache(self, cache_file):
        """Load cached data if available."""
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Error loading cache: {e}")
        return None
    
    def _save_cache(self, cache_file, data):
        """Save data to cache."""
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Error saving cache: {e}")
    
    def _process_single_pdf(self, filepath, filename):
        """Process a single PDF file."""
        try:
            doc = fitz.open(filepath)
            text = ""
            # Limit pages for very large PDFs to speed up processing
            max_pages = min(doc.page_count, 100)  # Limit to 100 pages per PDF
            for page_num in range(max_pages):
                text += doc.load_page(page_num).get_text()
            doc.close()
            return {"filename": filename, "text": text}
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            return None

    def load_and_process_pdfs(self, data_directory="data", filtered_files=None):
        """
        Load and process PDF files from the specified directory with caching and parallel processing.
        
        Args:
            data_directory: Directory containing PDF files
            filtered_files: Optional list of specific filenames to process (for optimization)
        """
        # Create the data directory if it doesn't exist
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            print(f"Created directory: {data_directory}")
            return []

        # If filtered_files provided, create a hash for cache
        if filtered_files:
            files_hash = hashlib.md5("_".join(sorted(filtered_files)).encode()).hexdigest()
            cache_file = os.path.join(self.cache_dir, f"filtered_pdfs_{files_hash}.pkl")
            
            cached_data = self._load_cache(cache_file)
            if cached_data is not None:
                print(f"✓ Loaded {len(cached_data)} chunks from filtered cache")
                return cached_data
            
            # Only process the filtered files
            pdf_files = [(os.path.join(data_directory, f), f) 
                        for f in filtered_files if f.endswith('.pdf') and os.path.exists(os.path.join(data_directory, f))]
            print(f"📄 Processing {len(pdf_files)} filtered PDFs (much faster!)...")
        else:
            # Check if cache is valid for all files
            dir_hash = self._get_directory_hash(data_directory)
            cache_file = os.path.join(self.cache_dir, f"processed_pdfs_{dir_hash}.pkl")
            
            cached_data = self._load_cache(cache_file)
            if cached_data is not None:
                print(f"✓ Loaded {len(cached_data)} chunks from cache (fast startup!)")
                return cached_data
            
            # Get all PDF files
            pdf_files = [(os.path.join(data_directory, f), f) 
                        for f in os.listdir(data_directory) if f.endswith(".pdf")]
            print(f"Processing {len(pdf_files)} PDF files (this will be cached for faster startup next time)...")
        
        # Process PDFs in parallel
        all_text = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(self._process_single_pdf, filepath, filename): filename 
                      for filepath, filename in pdf_files}
            
            for future in as_completed(futures):
                result = future.result()
                if result:
                    all_text.append(result)
                    print(f"  ✓ Processed {result['filename']}")

        # Split the extracted text into chunks
        chunked_texts = []
        for item in all_text:
            filename = item["filename"]
            text = item["text"]
            chunks = self.text_splitter.split_text(text)
            for chunk in chunks:
                chunked_texts.append({"filename": filename, "text": chunk})

        print(f"✓ Extracted text from {len(all_text)} files and created {len(chunked_texts)} chunks.")
        
        # Save to cache
        self._save_cache(cache_file, chunked_texts)
        if not filtered_files:
            self.data_hash = self._get_directory_hash(data_directory)
        
        return chunked_texts

    def create_embeddings(self, chunked_texts):
        """Generate TF-IDF embeddings for text chunks with caching."""
        if not chunked_texts:
            print("No text chunks to process.")
            return

        # Check if we have cached embeddings
        if self.data_hash:
            embedding_cache_file = os.path.join(self.cache_dir, f"embeddings_{self.data_hash}.pkl")
            cached_embeddings = self._load_cache(embedding_cache_file)
            
            if cached_embeddings is not None:
                self.chunked_texts = cached_embeddings['chunks']
                self.embeddings_matrix = cached_embeddings['embeddings']
                self.vectorizer = cached_embeddings['vectorizer']
                print(f"✓ Loaded embeddings from cache for {len(chunked_texts)} chunks.")
                return

        self.chunked_texts = chunked_texts
        
        # Extract texts for vectorization
        texts = [item["text"] for item in chunked_texts]
        
        # Create TF-IDF embeddings
        self.embeddings_matrix = self.vectorizer.fit_transform(texts)
        
        print(f"✓ Generated TF-IDF embeddings for {len(chunked_texts)} chunks.")
        
        # Save embeddings to cache
        if self.data_hash:
            embedding_cache_file = os.path.join(self.cache_dir, f"embeddings_{self.data_hash}.pkl")
            self._save_cache(embedding_cache_file, {
                'chunks': self.chunked_texts,
                'embeddings': self.embeddings_matrix,
                'vectorizer': self.vectorizer
            })

    def retrieve_relevant_chunks(self, user_query, k=5):
        """Retrieve the most relevant chunks for a user query."""
        if self.embeddings_matrix is None or not self.chunked_texts:
            return []

        # Vectorize the query
        query_vector = self.vectorizer.transform([user_query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.embeddings_matrix).flatten()
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:k]
        
        # Return relevant chunks with similarity scores
        relevant_chunks = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include chunks with some similarity
                relevant_chunks.append({
                    "text": self.chunked_texts[idx]["text"],
                    "filename": self.chunked_texts[idx]["filename"],
                    "similarity": similarities[idx]
                })
        
        return relevant_chunks

    def generate_answer(self, user_query, relevant_chunks):
        """Generate answer using Groq LLM with retrieved context."""
        if not relevant_chunks:
            return "I couldn't find any relevant information to answer your question."

        # Combine relevant chunks as context
        context = "\n\n".join([chunk["text"] for chunk in relevant_chunks])
        
        # Create the prompt
        prompt = self.prompt_template.format(context=context, question=user_query)
        
        try:
            # Generate response using Groq
            response = self.llm.invoke(prompt)
            return response.content
        except Exception as e:
            return f"Error generating answer: {str(e)}"

    def rank_files(self, relevant_chunks):
        """Rank files based on how many relevant chunks they contributed and their similarity scores."""
        file_data = {}
        total_chunks = len(relevant_chunks) if relevant_chunks else 1
        
        for chunk in relevant_chunks:
            filename = chunk["filename"]
            similarity = chunk.get("similarity", 0)
            
            if filename not in file_data:
                file_data[filename] = {
                    "count": 0,
                    "total_similarity": 0
                }
            
            file_data[filename]["count"] += 1
            file_data[filename]["total_similarity"] += similarity

        # Calculate scores and create ranked list
        ranked_files = []
        for filename, data in file_data.items():
            # Calculate average similarity for this file
            avg_similarity = data["total_similarity"] / data["count"] if data["count"] > 0 else 0
            # Normalize to 0-1 scale (similarity scores are already 0-1)
            score = avg_similarity
            
            ranked_files.append({
                "filename": filename, 
                "relevance_count": data["count"],
                "score": score  # Add score field for percentage display
            })
        
        # Sort files by score in descending order
        ranked_files.sort(key=lambda x: x["score"], reverse=True)
        
        return ranked_files

    def search_and_answer(self, user_query, data_directory="data", use_filter=True, max_docs=10):
        """
        Complete workflow: filter PDFs, load only relevant ones, generate embeddings, search, and answer.
        
        Args:
            user_query: The user's question
            data_directory: Directory containing PDFs
            use_filter: Whether to use fast filtering (default: True for better performance)
            max_docs: Maximum number of documents to process when filtering (default: 10)
        """
        filtered_files = None
        
        if use_filter:
            # Fast filtering stage: identify most relevant PDFs
            if not self.doc_filter.document_metadata:
                print("Building document filter index...")
                self.doc_filter.build_index(data_directory)
            
            # Get filtered list of relevant documents
            relevant_docs = self.doc_filter.filter_documents(user_query, top_k=max_docs)
            
            if relevant_docs:
                filtered_files = [doc[0] for doc in relevant_docs]
                print(f"🎯 Using {len(filtered_files)} most relevant PDFs (filtered from {len(self.doc_filter.document_metadata)} total)")
        
        # Load and process only the filtered PDFs (or all if filter disabled)
        chunked_texts = self.load_and_process_pdfs(data_directory, filtered_files=filtered_files)
        
        # Create embeddings
        self.create_embeddings(chunked_texts)
        
        if not chunked_texts:
            return {
                "answer": "No PDF files found in the data directory.",
                "ranked_files": [],
                "query": user_query
            }

        # Retrieve relevant chunks
        relevant_chunks = self.retrieve_relevant_chunks(user_query)
        
        if not relevant_chunks:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "ranked_files": [],
                "query": user_query
            }

        # Generate answer
        answer = self.generate_answer(user_query, relevant_chunks)
        
        # Rank files based on relevance
        ranked_files = self.rank_files(relevant_chunks)

        return {
            "answer": answer,
            "ranked_files": ranked_files,
            "query": user_query
        }

    def initialize_system(self, data_directory="data"):
        """Initialize the system - now ultra-fast, just checks if PDFs exist."""
        # Don't build anything at startup - totally lazy!
        # Just check that the directory exists and has PDFs
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            return False
        
        pdf_files = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
        if pdf_files:
            print(f"✓ Found {len(pdf_files)} PDF files. Filter index will build on first query.")
            return True
        else:
            print("⚠ No PDF files found in data directory.")
            return False


if __name__ == "__main__":
    # Example usage
    GROQ_API_KEY = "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"
    
    rag_system = SimpleRAGSystem(GROQ_API_KEY)
    
    # Test query
    user_query = "What are the effects of radiation on the skeletal system?"
    result = rag_system.search_and_answer(user_query)
    
    print("Answer:")
    print(result["answer"])
    print("-" * 50)
    print("\nRanked Source Files:")
    for i, file_info in enumerate(result["ranked_files"]):
        print(f"{i+1}. {file_info['filename']} (relevance: {file_info['relevance_count']} chunks)")