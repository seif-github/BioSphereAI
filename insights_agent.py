import os
import random
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from document_filter import get_document_filter


class InsightsAgent:
    def __init__(self, api_key, provider="gemini"):
        """
        Initialize the Insights Agent.
        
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
        
        # Initialize document filter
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
        self.document_sources = []  # Track which document each chunk comes from
        self.embeddings_matrix = None
        
        # Setup prompt template for insights
        self.insight_template = """Based on the following research content, generate a fascinating and unique scientific insight. 
        Focus on novel connections, surprising findings, or important implications that might not be immediately obvious.
        
        Content:
        {content}
        
        Generate a single, compelling insight (2-3 sentences maximum):"""

    def load_and_process_pdfs(self, data_directory="data", filtered_files=None):
        """
        Load and process PDF files from the specified directory.
        
        Args:
            data_directory: Directory containing PDFs
            filtered_files: Optional list of specific filenames to process (for optimization)
        """
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            print(f"Created directory: {data_directory}")
            return []

        # Determine which files to process
        if filtered_files:
            pdf_files = [f for f in filtered_files if f.endswith('.pdf')]
            print(f"📄 Processing {len(pdf_files)} filtered PDFs...")
        else:
            pdf_files = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
            print(f"Processing {len(pdf_files)} PDFs...")

        if not pdf_files:
            print(f"No PDF files to process")
            return []

        all_texts = []
        all_sources = []
        
        for filename in pdf_files:
            file_path = os.path.join(data_directory, filename)
            if not os.path.exists(file_path):
                continue
                
            try:
                # Extract text from PDF
                doc = fitz.open(file_path)
                text = ""
                for page in doc:
                    text += page.get_text()
                doc.close()
                
                if text.strip():
                    # Split text into chunks
                    chunks = self.text_splitter.split_text(text)
                    all_texts.extend(chunks)
                    # Track source document for each chunk
                    all_sources.extend([filename] * len(chunks))
                    print(f"  ✓ Processed {filename}: {len(chunks)} chunks")
                else:
                    print(f"  ⚠ Warning: No text extracted from {filename}")
                    
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")
        
        self.chunked_texts = all_texts
        self.document_sources = all_sources
        return all_texts

    def create_embeddings(self):
        """Create TF-IDF embeddings for all text chunks."""
        if not self.chunked_texts:
            print("No text chunks available for embedding creation")
            return False
        
        try:
            # Create TF-IDF embeddings
            self.embeddings_matrix = self.vectorizer.fit_transform(self.chunked_texts)
            print(f"✓ Created embeddings for {len(self.chunked_texts)} chunks")
            return True
        except Exception as e:
            print(f"✗ Error creating embeddings: {e}")
            return False

    def get_random_chunks(self, num_chunks=5):
        """Get random text chunks from the corpus."""
        if not self.chunked_texts:
            return []
        
        # Get random indices
        num_available = len(self.chunked_texts)
        num_to_select = min(num_chunks, num_available)
        random_indices = random.sample(range(num_available), num_to_select)
        
        # Return random chunks with their sources
        random_chunks = []
        for idx in random_indices:
            random_chunks.append({
                'text': self.chunked_texts[idx],
                'source': self.document_sources[idx],
                'index': idx
            })
        
        return random_chunks

    def generate_insight(self, content):
        """Generate a single insight from given content."""
        try:
            prompt = ChatPromptTemplate.from_template(self.insight_template)
            chain = prompt | self.llm
            
            response = chain.invoke({
                "content": content
            })
            
            return response.content.strip()
        except Exception as e:
            print(f"Error generating insight: {e}")
            return "Unable to generate insight from this content."

    def get_three_random_insights(self, data_directory="data"):
        """Get 3 random insights from different parts of the corpus."""
        # Lazy loading: only load data when insights are requested
        if not self.chunked_texts:
            print("Loading documents for insights (first time only)...")
            
            # Build filter index if not built
            if not self.doc_filter.document_metadata:
                self.doc_filter.build_index(data_directory)
            
            # Select random 10-15 PDFs for insights (don't need all)
            all_files = self.doc_filter.get_all_documents()
            
            if not all_files:
                return {
                    'success': False,
                    'error': 'No documents found in data directory.'
                }
            
            num_files = min(15, len(all_files))
            random_files = random.sample(all_files, num_files)
            
            print(f"📄 Processing {len(random_files)} random PDFs for insights...")
            texts = self.load_and_process_pdfs(data_directory, filtered_files=random_files)
            
            if not texts:
                return {
                    'success': False,
                    'error': 'Failed to load documents.'
                }
            
            self.create_embeddings()
            print(f"✓ Loaded {len(self.chunked_texts)} chunks from {len(set(self.document_sources))} documents")
        
        try:
            # Get 6 random chunks to ensure variety for 3 insights
            random_chunks = self.get_random_chunks(6)
            
            insights = []
            used_sources = set()
            
            for chunk in random_chunks:
                # Try to avoid using the same source document twice
                if len(insights) < 3:
                    # If we haven't filled 3 insights yet, or this is from a new source
                    if len(insights) < 2 or chunk['source'] not in used_sources:
                        insight_text = self.generate_insight(chunk['text'])
                        
                        insights.append({
                            'insight': insight_text,
                            'source_document': chunk['source'],
                            'content_preview': chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text']
                        })
                        
                        used_sources.add(chunk['source'])
                
                if len(insights) >= 3:
                    break
            
            # If we still don't have 3 insights, fill with remaining chunks
            if len(insights) < 3:
                for chunk in random_chunks[len(insights):]:
                    if len(insights) >= 3:
                        break
                    
                    insight_text = self.generate_insight(chunk['text'])
                    insights.append({
                        'insight': insight_text,
                        'source_document': chunk['source'],
                        'content_preview': chunk['text'][:200] + "..." if len(chunk['text']) > 200 else chunk['text']
                    })
            
            return {
                'success': True,
                'insights': insights,
                'total_documents': len(set(self.document_sources)),
                'total_chunks': len(self.chunked_texts)
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': f'Error generating insights: {str(e)}'
            }

    def initialize_system(self, data_directory="data"):
        """Initialize the system - ultra-fast, just checks if PDFs exist."""
        # Don't build or load anything at startup - totally lazy!
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            return False
        
        pdf_files = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
        if pdf_files:
            print(f"✓ Found {len(pdf_files)} PDF files. Ready for insight generation.")
            return True
        else:
            return False

    def get_system_status(self):
        """Get current system status."""
        return {
            'initialized': len(self.chunked_texts) > 0,
            'total_chunks': len(self.chunked_texts),
            'total_documents': len(set(self.document_sources)) if self.document_sources else 0,
            'has_embeddings': self.embeddings_matrix is not None
        }