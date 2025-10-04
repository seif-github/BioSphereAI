import os
import fitz  # PyMuPDF
import re
from datetime import datetime
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from document_filter import get_document_filter


class TimelineAgent:
    def __init__(self, api_key, provider="gemini"):
        """
        Initialize the Timeline Agent.
        
        Args:
            api_key: API key for the LLM provider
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
        
        # Initialize document filter for fast pre-filtering
        self.doc_filter = get_document_filter()
        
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
        self.paper_metadata = {}  # Store paper metadata including dates
        
        # Date extraction patterns
        self.date_patterns = [
            # Common academic date formats
            r'(?:Published|Received|Accepted|Available online).*?(\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})',
            r'(?:Published|Received|Accepted|Available online).*?(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{2,4})',
            r'(?:Published|Received|Accepted|Available online).*?(\d{4}[\/\-\.]\d{1,2}[\/\-\.]\d{1,2})',
            r'(?:Published|Received|Accepted|Available online).*?(\w+\s+\d{1,2},?\s+\d{4})',
            
            # Date in parentheses
            r'\((\d{4})\)',
            r'\((\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4})\)',
            
            # DOI dates (often contain publication year)
            r'doi.*?(\d{4})',
            
            # General year patterns
            r'(\d{4})',
            
            # Month Year patterns
            r'((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})',
            
            # Full date patterns
            r'(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4})',
        ]

    def extract_publication_date(self, text, filename):
        """Extract publication date from paper text using multiple strategies."""
        # Strategy 1: Look in the first few pages (metadata area)
        first_part = text[:5000]  # First 5000 characters typically contain metadata
        
        dates_found = []
        
        # Try each pattern
        for pattern in self.date_patterns:
            matches = re.findall(pattern, first_part, re.IGNORECASE)
            for match in matches:
                try:
                    # Try to parse the date
                    parsed_date = self.parse_date_string(match)
                    if parsed_date and 1980 <= parsed_date.year <= 2025:  # Reasonable publication year range
                        dates_found.append(parsed_date)
                except:
                    continue
        
        # Strategy 2: Use LLM to extract date if patterns fail
        if not dates_found:
            llm_date = self.extract_date_with_llm(first_part)
            if llm_date:
                dates_found.append(llm_date)
        
        # Strategy 3: Extract from filename if it contains date
        if not dates_found:
            filename_date = self.extract_date_from_filename(filename)
            if filename_date:
                dates_found.append(filename_date)
        
        # Return the most recent reasonable date
        if dates_found:
            # Remove duplicates and sort
            unique_dates = list(set(dates_found))
            unique_dates.sort(reverse=True)  # Most recent first
            return unique_dates[0]
        
        return None

    def parse_date_string(self, date_str):
        """Parse various date string formats."""
        date_formats = [
            '%Y-%m-%d', '%Y/%m/%d', '%Y.%m.%d',
            '%m-%d-%Y', '%m/%d/%Y', '%m.%d.%Y',
            '%d-%m-%Y', '%d/%m/%Y', '%d.%m.%Y',
            '%B %d, %Y', '%b %d, %Y', '%B %d %Y', '%b %d %Y',
            '%d %B %Y', '%d %b %Y',
            '%Y', '%B %Y', '%b %Y'
        ]
        
        for fmt in date_formats:
            try:
                return datetime.strptime(date_str.strip(), fmt)
            except ValueError:
                continue
        
        return None

    def extract_date_with_llm(self, text):
        """Use LLM to extract publication date when patterns fail."""
        prompt = """
        Extract the publication date from the following academic paper text. 
        Look for phrases like "Published:", "Received:", "Accepted:", or any date mentioned in the context of publication.
        Return only the date in YYYY-MM-DD format, or just YYYY if only year is available. 
        If no clear publication date is found, return "NONE".
        
        Text:
        {text}
        
        Publication Date:
        """
        
        try:
            response = self.llm.invoke(prompt.format(text=text[:2000]))  # Limit text to avoid token limits
            date_str = response.content.strip()
            
            if date_str.upper() != "NONE":
                return self.parse_date_string(date_str)
        except Exception as e:
            print(f"LLM date extraction failed: {e}")
        
        return None

    def extract_date_from_filename(self, filename):
        """Extract date from filename if it contains date information."""
        # Look for year in filename
        year_match = re.search(r'(\d{4})', filename)
        if year_match:
            year = int(year_match.group(1))
            if 1980 <= year <= 2025:
                return datetime(year, 1, 1)  # Default to January 1st
        
        return None

    def extract_paper_title(self, text):
        """Extract paper title from the beginning of the text."""
        # Take first few lines and clean them up
        lines = text.split('\n')[:10]
        
        # Find the longest line that looks like a title
        potential_titles = []
        for line in lines:
            line = line.strip()
            if len(line) > 20 and len(line) < 200:  # Reasonable title length
                # Remove common prefixes
                line = re.sub(r'^(Title:|Abstract:?)', '', line, flags=re.IGNORECASE)
                potential_titles.append(line.strip())
        
        if potential_titles:
            return potential_titles[0]
        
        # Fallback: use filename without extension
        return "Unknown Title"

    def load_and_process_pdfs(self, data_directory="data", filtered_files=None):
        """
        Load and process PDF files, extracting metadata including dates.
        
        Args:
            data_directory: Directory containing PDFs
            filtered_files: Optional list of specific filenames to process (for optimization)
        """
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            return []

        all_text = []
        self.paper_metadata = {}
        
        # Determine which files to process
        if filtered_files:
            files_to_process = [f for f in filtered_files if f.endswith('.pdf')]
            print(f"📄 Processing {len(files_to_process)} filtered PDFs for timeline...")
        else:
            files_to_process = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
            print(f"Processing {len(files_to_process)} PDFs...")
        
        for filename in files_to_process:
            filepath = os.path.join(data_directory, filename)
            if not os.path.exists(filepath):
                continue
                
            try:
                doc = fitz.open(filepath)
                text = ""
                for page_num in range(doc.page_count):
                    text += doc.load_page(page_num).get_text()
                
                # Extract metadata
                pub_date = self.extract_publication_date(text, filename)
                title = self.extract_paper_title(text)
                
                # Store metadata
                self.paper_metadata[filename] = {
                    'title': title,
                    'publication_date': pub_date,
                    'filename': filename
                }
                
                all_text.append({"filename": filename, "text": text})
                doc.close()
                
                print(f"  ✓ Processed {filename} - Date: {pub_date.strftime('%Y-%m-%d') if pub_date else 'Unknown'}")
                
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")

        # Split the extracted text into chunks
        chunked_texts = []
        for item in all_text:
            filename = item["filename"]
            text = item["text"]
            chunks = self.text_splitter.split_text(text)
            for chunk in chunks:
                chunked_texts.append({"filename": filename, "text": chunk})

        print(f"✓ Processed {len(all_text)} files and created {len(chunked_texts)} chunks.")
        return chunked_texts

    def create_embeddings(self, chunked_texts):
        """Generate TF-IDF embeddings for text chunks."""
        if not chunked_texts:
            return

        self.chunked_texts = chunked_texts
        texts = [item["text"] for item in chunked_texts]
        self.embeddings_matrix = self.vectorizer.fit_transform(texts)

    def retrieve_relevant_papers(self, user_query, k=10):
        """Retrieve papers relevant to the user query."""
        if self.embeddings_matrix is None or not self.chunked_texts:
            return []

        # Vectorize the query
        query_vector = self.vectorizer.transform([user_query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.embeddings_matrix).flatten()
        
        # Get top k indices
        top_indices = np.argsort(similarities)[::-1][:k*3]  # Get more chunks to ensure we get enough papers
        
        # Group by filename and get unique papers
        paper_scores = defaultdict(list)
        for idx in top_indices:
            if similarities[idx] > 0.1:  # Minimum similarity threshold
                filename = self.chunked_texts[idx]["filename"]
                paper_scores[filename].append(similarities[idx])
        
        # Calculate average score per paper
        relevant_papers = []
        for filename, scores in paper_scores.items():
            avg_score = np.mean(scores)
            if filename in self.paper_metadata:
                paper_info = self.paper_metadata[filename].copy()
                paper_info['relevance_score'] = avg_score
                relevant_papers.append(paper_info)
        
        # Sort by relevance score
        relevant_papers.sort(key=lambda x: x['relevance_score'], reverse=True)
        
        return relevant_papers[:k]

    def create_timeline(self, user_query, data_directory="data", max_papers=15):
        """
        Create a timeline of papers related to the user query with fast filtering.
        
        Args:
            user_query: The user's search query
            data_directory: Directory containing PDFs
            max_papers: Maximum number of papers to include in timeline (default: 15)
        """
        # Use document filter to get relevant PDFs quickly
        if not self.doc_filter.document_metadata:
            print("Building document filter index...")
            self.doc_filter.build_index(data_directory)
        
        relevant_docs = self.doc_filter.filter_documents(user_query, top_k=max_papers)
        
        if not relevant_docs:
            return {
                'success': False,
                'error': 'No relevant papers found for this query.',
                'timeline': []
            }
        
        filtered_files = [doc[0] for doc in relevant_docs]
        print(f"🎯 Building timeline from {len(filtered_files)} most relevant PDFs")
        
        # Load and process only the filtered PDFs
        chunked_texts = self.load_and_process_pdfs(data_directory, filtered_files=filtered_files)
        
        if not chunked_texts:
            return {
                'success': False,
                'error': 'Failed to process papers.',
                'timeline': []
            }
        
        # Create embeddings for similarity search within filtered papers
        self.create_embeddings(chunked_texts)
        
        # Get relevant papers
        relevant_papers = self.retrieve_relevant_papers(user_query, k=max_papers)
        
        if not relevant_papers:
            return {
                'success': False,
                'error': 'No relevant papers found for the query.',
                'timeline': []
            }
        
        # Filter papers that have dates and sort by date (newest first)
        papers_with_dates = [p for p in relevant_papers if p['publication_date'] is not None]
        papers_without_dates = [p for p in relevant_papers if p['publication_date'] is None]
        
        # Sort papers with dates by publication date (newest first)
        papers_with_dates.sort(key=lambda x: x['publication_date'], reverse=True)
        
        # Format the timeline
        timeline = []
        
        # Add papers with dates
        for paper in papers_with_dates:
            timeline.append({
                'title': paper['title'],
                'filename': paper['filename'],
                'publication_date': paper['publication_date'].strftime('%Y-%m-%d'),
                'formatted_date': paper['publication_date'].strftime('%B %d, %Y'),
                'year': paper['publication_date'].year,
                'relevance_score': round(paper['relevance_score'], 3),
                'has_date': True
            })
        
        # Add papers without dates at the end
        for paper in papers_without_dates:
            timeline.append({
                'title': paper['title'],
                'filename': paper['filename'],
                'publication_date': 'Unknown',
                'formatted_date': 'Publication date unknown',
                'year': 'Unknown',
                'relevance_score': round(paper['relevance_score'], 3),
                'has_date': False
            })
        
        return {
            'success': True,
            'timeline': timeline,
            'query': user_query,
            'total_papers': len(timeline),
            'papers_with_dates': len(papers_with_dates),
            'papers_without_dates': len(papers_without_dates)
        }

    def initialize_system(self, data_directory="data"):
        """Initialize the system - ultra-fast, just checks if PDFs exist."""
        # Don't build anything at startup - totally lazy!
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            return False
        
        pdf_files = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
        if pdf_files:
            print(f"✓ Found {len(pdf_files)} PDF files. Ready for timeline generation.")
            return True
        else:
            return False


if __name__ == "__main__":
    # Example usage
    GROQ_API_KEY = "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"
    
    timeline_agent = TimelineAgent(GROQ_API_KEY)
    timeline_agent.initialize_system()
    
    # Test query
    user_query = "bone density and radiation effects"
    result = timeline_agent.create_timeline(user_query)
    
    if result['success']:
        print(f"Timeline for query: '{user_query}'")
        print(f"Found {result['total_papers']} relevant papers")
        print("-" * 80)
        
        for i, paper in enumerate(result['timeline'], 1):
            print(f"{i}. {paper['title']}")
            print(f"   Date: {paper['formatted_date']}")
            print(f"   File: {paper['filename']}")
            print(f"   Relevance: {paper['relevance_score']}")
            print()
    else:
        print(f"Error: {result['error']}")
