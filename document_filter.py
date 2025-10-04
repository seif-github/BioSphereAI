"""
Document Filter - Fast PDF pre-filtering system for RAG optimization
This module provides fast document filtering to identify the most relevant PDFs
before deep processing, significantly improving performance.
"""

import os
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed


class DocumentFilter:
    """
    Fast document filtering system that uses lightweight TF-IDF on document titles,
    metadata, and first pages to quickly identify relevant PDFs.
    """
    
    def __init__(self, cache_dir=".cache"):
        """
        Initialize the document filter.
        
        Args:
            cache_dir: Directory for caching metadata
        """
        self.cache_dir = cache_dir
        if not os.path.exists(cache_dir):
            os.makedirs(cache_dir)
        
        self.vectorizer = TfidfVectorizer(max_features=500, stop_words='english')
        self.document_metadata = []  # List of {filename, preview_text, vector}
        self.metadata_matrix = None
        self.data_hash = None
    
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
        """Load cached metadata if available."""
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                print(f"Error loading filter cache: {e}")
        return None
    
    def _save_cache(self, cache_file, data):
        """Save metadata to cache."""
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Error saving filter cache: {e}")
    
    def _extract_preview_text(self, filepath, filename):
        """
        Extract preview text from a PDF (filename + first 2 pages).
        This is much faster than processing the entire PDF.
        """
        try:
            doc = fitz.open(filepath)
            
            # Extract filename-based keywords
            filename_text = filename.replace('.pdf', '').replace('_', ' ').replace('-', ' ')
            
            # Extract first 2 pages for quick preview
            preview_text = ""
            max_pages = min(doc.page_count, 2)
            for page_num in range(max_pages):
                preview_text += doc.load_page(page_num).get_text()
            
            doc.close()
            
            # Combine filename and preview
            combined_text = f"{filename_text} {preview_text}"
            
            return {
                "filename": filename,
                "preview_text": combined_text[:3000]  # Limit to first 3000 chars
            }
        except Exception as e:
            print(f"Error extracting preview from {filename}: {e}")
            return None
    
    def build_index(self, data_directory="data"):
        """
        Build a fast index of all PDFs using only filename and first 2 pages.
        This is much faster than full PDF processing.
        """
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            print(f"Created directory: {data_directory}")
            return False
        
        # Check cache
        dir_hash = self._get_directory_hash(data_directory)
        cache_file = os.path.join(self.cache_dir, f"filter_index_{dir_hash}.pkl")
        
        cached_data = self._load_cache(cache_file)
        if cached_data is not None:
            self.document_metadata = cached_data['metadata']
            self.metadata_matrix = cached_data['matrix']
            self.vectorizer = cached_data['vectorizer']
            self.data_hash = dir_hash
            print(f"✓ Loaded filter index from cache ({len(self.document_metadata)} PDFs)")
            return True
        
        print(f"Building document filter index (fast preview extraction)...")
        
        # Get all PDF files
        pdf_files = [(os.path.join(data_directory, f), f) 
                     for f in os.listdir(data_directory) if f.endswith(".pdf")]
        
        if not pdf_files:
            print(f"No PDF files found in {data_directory}")
            return False
        
        # Extract previews in parallel (much faster than full processing)
        metadata_list = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(self._extract_preview_text, filepath, filename): filename 
                      for filepath, filename in pdf_files}
            
            for future in as_completed(futures):
                result = future.result()
                if result:
                    metadata_list.append(result)
        
        if not metadata_list:
            return False
        
        self.document_metadata = metadata_list
        
        # Create TF-IDF vectors for all preview texts
        preview_texts = [item["preview_text"] for item in metadata_list]
        self.metadata_matrix = self.vectorizer.fit_transform(preview_texts)
        
        print(f"✓ Built filter index for {len(metadata_list)} PDFs")
        
        # Save to cache
        self.data_hash = dir_hash
        self._save_cache(cache_file, {
            'metadata': self.document_metadata,
            'matrix': self.metadata_matrix,
            'vectorizer': self.vectorizer
        })
        
        return True
    
    def filter_documents(self, query, top_k=10, min_similarity=0.05):
        """
        Filter documents to find the most relevant ones for a query.
        Returns list of relevant filenames sorted by relevance.
        
        Args:
            query: User query string
            top_k: Maximum number of documents to return (default: 10)
            min_similarity: Minimum similarity threshold (default: 0.05)
        
        Returns:
            List of tuples: [(filename, similarity_score), ...]
        """
        if self.metadata_matrix is None or not self.document_metadata:
            print("⚠ Filter index not built. Call build_index() first.")
            return []
        
        # Vectorize the query
        query_vector = self.vectorizer.transform([query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.metadata_matrix).flatten()
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Filter by minimum similarity
        relevant_docs = []
        for idx in top_indices:
            if similarities[idx] >= min_similarity:
                relevant_docs.append((
                    self.document_metadata[idx]["filename"],
                    float(similarities[idx])
                ))
        
        print(f"✓ Filtered to {len(relevant_docs)} most relevant PDFs from {len(self.document_metadata)} total")
        
        return relevant_docs
    
    def get_all_documents(self):
        """Get list of all document filenames in the index."""
        return [item["filename"] for item in self.document_metadata]


# Global instance for reuse
_global_filter = None

def get_document_filter(cache_dir=".cache"):
    """
    Get or create a global DocumentFilter instance.
    This ensures we only build the index once across all agents.
    """
    global _global_filter
    if _global_filter is None:
        _global_filter = DocumentFilter(cache_dir)
    return _global_filter
