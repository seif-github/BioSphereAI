import os
import fitz  # PyMuPDF
import json
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from typing import List, Dict, Any
import uuid
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
from document_filter import get_document_filter


class KnowledgeGraphAgent:
    def __init__(self, api_key, provider="gemini"):
        """
        Initialize the Knowledge Graph Agent.
        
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
        
        # Initialize TF-IDF vectorizer for similarity search
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        # Storage for papers and embeddings
        self.chunked_texts = []
        self.embeddings_matrix = None
        self.paper_metadata = {}  # Store paper titles and other metadata
        
        # Setup prompt templates
        self.title_extraction_prompt = """Extract the main title of this research paper from the following text. 
        Return only the title, nothing else. If you can't find a clear title, return 'Unknown Title'.

Text:
{text}

Title:"""

        self.relationship_analysis_prompt = """You are a scientific research analyst. Analyze the relationship between two research papers based on their abstracts and main findings.

Paper 1 Title: {title1}
Paper 1 Content: {content1}

Paper 2 Title: {title2}
Paper 2 Content: {content2}

Query Context: {query}

Determine the relationship between these papers in the context of the query "{query}". 
Choose from these relationship types:
- SUPPORTS: Paper 2 supports or confirms findings from Paper 1
- CONTRADICTS: Paper 2 contradicts or disputes findings from Paper 1  
- EXTENDS: Paper 2 extends or builds upon findings from Paper 1
- COMPLEMENTS: Paper 2 provides complementary or related research to Paper 1
- NEUTRAL: No clear supportive or opposing relationship

Respond with only the relationship type (SUPPORTS, CONTRADICTS, EXTENDS, COMPLEMENTS, or NEUTRAL) and a brief 1-sentence explanation.

Format: RELATIONSHIP_TYPE: explanation

Relationship:"""

    def extract_paper_title(self, text):
        """Extract paper title from the beginning of the text."""
        # Try to extract using LLM first
        try:
            response = self.llm.invoke(self.title_extraction_prompt.format(text=text[:2000]))
            title = response.content.strip()
            if title and title.lower() != "unknown title" and len(title) > 10:
                return title
        except Exception as e:
            print(f"LLM title extraction failed: {e}")
        
        # Fallback: extract from first few lines
        lines = text.split('\n')[:10]
        for line in lines:
            line = line.strip()
            if len(line) > 20 and len(line) < 200:
                # Remove common prefixes
                line = re.sub(r'^(Title:|Abstract:?)', '', line, flags=re.IGNORECASE)
                return line.strip()
        
        return "Unknown Title"

    def load_and_process_pdfs(self, data_directory="data", filtered_files=None):
        """
        Load and process PDF files, extracting text and metadata.
        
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
            print(f"📄 Processing {len(files_to_process)} filtered PDFs for knowledge graph...")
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
                
                # Extract title
                title = self.extract_paper_title(text)
                
                # Store metadata
                self.paper_metadata[filename] = {
                    'title': title,
                    'filename': filename,
                    'text': text[:3000]  # Store first 3000 chars for relationship analysis
                }
                
                all_text.append({"filename": filename, "text": text})
                doc.close()
                
                print(f"  ✓ Processed {filename} - Title: {title[:60]}...")
                
            except Exception as e:
                print(f"  ✗ Error processing {filename}: {e}")

        # Split the extracted text into chunks for similarity search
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

    def retrieve_relevant_papers(self, user_query, k=8):
        """Retrieve papers relevant to the user query."""
        if self.embeddings_matrix is None or not self.chunked_texts:
            return []

        # Vectorize the query
        query_vector = self.vectorizer.transform([user_query])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(query_vector, self.embeddings_matrix).flatten()
        
        # Get top chunks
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
        
        # Sort by relevance score and return top k
        relevant_papers.sort(key=lambda x: x['relevance_score'], reverse=True)
        return relevant_papers[:k]

    def analyze_paper_relationship(self, paper1, paper2, query):
        """Analyze the relationship between two papers using LLM."""
        try:
            response = self.llm.invoke(self.relationship_analysis_prompt.format(
                title1=paper1['title'],
                content1=paper1['text'],
                title2=paper2['title'], 
                content2=paper2['text'],
                query=query
            ))
            
            result = response.content.strip()
            
            # Parse the relationship type and explanation
            if ':' in result:
                rel_type, explanation = result.split(':', 1)
                rel_type = rel_type.strip().upper()
                explanation = explanation.strip()
            else:
                rel_type = result.upper()
                explanation = "No explanation provided"
            
            # Validate relationship type
            valid_types = ['SUPPORTS', 'CONTRADICTS', 'EXTENDS', 'COMPLEMENTS', 'NEUTRAL']
            if rel_type not in valid_types:
                rel_type = 'NEUTRAL'
                explanation = "Relationship type unclear"
            
            return {
                'type': rel_type,
                'explanation': explanation,
                'strength': 0.8 if rel_type in ['SUPPORTS', 'CONTRADICTS'] else 0.6
            }
            
        except Exception as e:
            print(f"Error analyzing relationship: {e}")
            return {
                'type': 'NEUTRAL',
                'explanation': 'Analysis failed',
                'strength': 0.3
            }

    def create_knowledge_graph(self, user_query, data_directory="data", max_papers=8):
        """
        Create a knowledge graph based on user query with fast filtering.
        
        Args:
            user_query: The user's search query
            data_directory: Directory containing PDFs
            max_papers: Maximum number of papers to include in graph (default: 8)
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
                'nodes': [],
                'links': []
            }
        
        filtered_files = [doc[0] for doc in relevant_docs]
        print(f"🎯 Building knowledge graph from {len(filtered_files)} most relevant PDFs")
        
        # Load and process only the filtered PDFs
        chunked_texts = self.load_and_process_pdfs(data_directory, filtered_files=filtered_files)
        
        if not chunked_texts:
            return {
                'success': False,
                'error': 'Failed to process papers.',
                'nodes': [],
                'links': []
            }
        
        # Create embeddings for similarity search within filtered papers
        self.create_embeddings(chunked_texts)
        
        # Get relevant papers
        relevant_papers = self.retrieve_relevant_papers(user_query, k=max_papers)
        
        if len(relevant_papers) < 2:
            return {
                'success': False,
                'error': 'Not enough relevant papers found for the query. Try different keywords.',
                'nodes': [],
                'links': []
            }
        
        print(f"Creating knowledge graph with {len(relevant_papers)} papers...")
        
        # Create nodes for papers
        nodes = []
        for i, paper in enumerate(relevant_papers):
            # Create short title (max 40 characters)
            short_title = paper['title'][:40] + "..." if len(paper['title']) > 40 else paper['title']
            
            nodes.append({
                'id': f'paper_{i}',
                'label': short_title,
                'title': paper['title'],
                'filename': paper['filename'],
                'relevance_score': round(paper['relevance_score'], 3),
                'type': 'paper',
                'importance': paper['relevance_score'],  # Frontend expects 'importance'
                'description': f"Research paper: {paper['title']}"
            })
        
        # Create edges by analyzing relationships between papers
        edges = []
        analyzed_pairs = set()
        
        for i in range(len(relevant_papers)):
            for j in range(i + 1, len(relevant_papers)):
                if len(edges) >= 15:  # Limit edges to avoid clutter
                    break
                
                paper1 = relevant_papers[i]
                paper2 = relevant_papers[j]
                
                # Skip if already analyzed this pair
                pair_key = tuple(sorted([paper1['filename'], paper2['filename']]))
                if pair_key in analyzed_pairs:
                    continue
                
                analyzed_pairs.add(pair_key)
                
                # Analyze relationship
                relationship = self.analyze_paper_relationship(paper1, paper2, user_query)
                
                # Only add edge if there's a meaningful relationship
                if relationship['type'] != 'NEUTRAL' or relationship['strength'] > 0.6:
                    # Determine edge color and style based on relationship
                    edge_color = {
                        'SUPPORTS': '#28a745',      # Green
                        'CONTRADICTS': '#dc3545',   # Red  
                        'EXTENDS': '#007bff',       # Blue
                        'COMPLEMENTS': '#ffc107',   # Yellow
                        'NEUTRAL': '#6c757d'        # Gray
                    }.get(relationship['type'], '#6c757d')
                    
                    edge_style = {
                        'SUPPORTS': 'solid',
                        'CONTRADICTS': 'dashed',
                        'EXTENDS': 'solid',
                        'COMPLEMENTS': 'dotted',
                        'NEUTRAL': 'solid'
                    }.get(relationship['type'], 'solid')
                    
                    edges.append({
                        'source': f'paper_{i}',
                        'target': f'paper_{j}',
                        'label': relationship['type'],
                        'explanation': relationship['explanation'],
                        'type': relationship['type'],
                        'color': edge_color,
                        'style': edge_style,
                        'weight': relationship['strength'],  # Frontend expects 'weight'
                        'width': relationship['strength'] * 3
                    })
        
        return {
            'success': True,
            'nodes': nodes,
            'links': edges,  # Frontend expects 'links' not 'edges'
            'query': user_query,
            'total_papers': len(relevant_papers),
            'total_relationships': len(edges),
            'metadata': {
                'supports': len([e for e in edges if e['type'] == 'SUPPORTS']),
                'contradicts': len([e for e in edges if e['type'] == 'CONTRADICTS']),
                'extends': len([e for e in edges if e['type'] == 'EXTENDS']),
                'complements': len([e for e in edges if e['type'] == 'COMPLEMENTS']),
                'neutral': len([e for e in edges if e['type'] == 'NEUTRAL'])
            }
        }

    def initialize_system(self, data_directory="data"):
        """Initialize the system - ultra-fast, just checks if PDFs exist."""
        # Don't build anything at startup - totally lazy!
        if not os.path.exists(data_directory):
            os.makedirs(data_directory)
            return False
        
        pdf_files = [f for f in os.listdir(data_directory) if f.endswith('.pdf')]
        if pdf_files:
            print(f"✓ Found {len(pdf_files)} PDF files. Ready for knowledge graph generation.")
            return True
        else:
            return False


# Test the system if run directly
if __name__ == "__main__":
    GROQ_API_KEY = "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"
    
    kg_agent = KnowledgeGraphAgent(GROQ_API_KEY)
    success = kg_agent.initialize_system()
    
    if success:
        # Test with a query
        user_query = "bone density and radiation effects"
        result = kg_agent.create_knowledge_graph(user_query)
        
        if result['success']:
            print(f"\nKnowledge Graph for query: '{user_query}'")
            print(f"Papers: {result['total_papers']}")
            print(f"Relationships: {result['total_relationships']}")
            print(f"Relationship breakdown: {result['metadata']}")
            
            print("\nNodes:")
            for node in result['graph']['nodes']:
                print(f"  - {node['label']} (relevance: {node['relevance_score']})")
            
            print("\nEdges:")
            for edge in result['graph']['edges']:
                print(f"  - {edge['source']} -> {edge['target']}: {edge['type']} ({edge['explanation'][:50]}...)")
        else:
            print(f"Error: {result['error']}")
    else:
        print("Failed to initialize knowledge graph system")