from flask import Flask, render_template, request, jsonify
from simple_rag_system import SimpleRAGSystem
from knowledge_graph_agent import KnowledgeGraphAgent
from insights_agent import InsightsAgent
from timeline_agent import TimelineAgent
import os
import sys

app = Flask(__name__)

# System initialization status
system_ready = False
initialization_message = "Initializing..."

# API Configuration
# Choose your LLM provider: "gemini" or "groq"
LLM_PROVIDER = "gemini"  # Change to "groq" if you want to use Groq instead
GEMINI_API_KEY = "AIzaSyD-VzuV6buJLo06y1FX60nYwOuXSvz_JyY"
GROQ_API_KEY = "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"

# Select API key based on provider
API_KEY = GEMINI_API_KEY if LLM_PROVIDER == "gemini" else GROQ_API_KEY

# Initialize RAG system
rag_system = SimpleRAGSystem(API_KEY, provider=LLM_PROVIDER)

# Initialize Knowledge Graph Agent
kg_agent = KnowledgeGraphAgent(API_KEY, provider=LLM_PROVIDER)

# Initialize Insights Agent
insights_agent = InsightsAgent(API_KEY, provider=LLM_PROVIDER)

# Initialize Timeline Agent
timeline_agent = TimelineAgent(API_KEY, provider=LLM_PROVIDER)

@app.route('/')
def index():
    """Render the unified landing page."""
    return render_template('index.html')

@app.route('/status')
def status():
    """Return system initialization status."""
    return jsonify({
        'ready': system_ready,
        'message': initialization_message
    })

@app.route('/search', methods=['POST'])
def search():
    """Handle search requests."""
    if not system_ready:
        return jsonify({
            'error': 'System is still initializing. Please wait...'
        }), 503
    
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({
                'error': 'Please provide a search query.'
            }), 400
        
        # Perform search and get answer
        result = rag_system.search_and_answer(query)
        
        return jsonify({
            'success': True,
            'query': result['query'],
            'answer': result['answer'],
            'ranked_files': result['ranked_files'],
            'total_files': len(result['ranked_files'])
        })
        
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/api/knowledge-graph', methods=['POST'])
def build_knowledge_graph():
    """Build and return knowledge graph data based on user query."""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({
                'success': False,
                'error': 'Please provide a search query.'
            }), 400
        
        print(f"Building knowledge graph for query: {query}")
        
        # Initialize knowledge graph agent if not already done
        if not kg_agent.chunked_texts:
            success = kg_agent.initialize_system()
            if not success:
                return jsonify({
                    'success': False,
                    'error': 'No research papers found or failed to process papers'
                }), 400
        
        # Create knowledge graph for the query
        result = kg_agent.create_knowledge_graph(query)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to build knowledge graph: {str(e)}'
        }), 500

@app.route('/api/insights', methods=['POST'])
def generate_insights():
    """Generate 3 random insights from research papers."""
    try:
        print("Generating random insights from research papers...")
        
        # Initialize insights agent if not already done
        if not insights_agent.chunked_texts:
            success = insights_agent.initialize_system()
            if not success:
                return jsonify({
                    'success': False,
                    'error': 'No research papers found or failed to process papers'
                }), 400
        
        # Generate 3 random insights
        result = insights_agent.get_three_random_insights()
        
        if result['success']:
            return jsonify(result)
        else:
            return jsonify({
                'success': False,
                'error': result['error']
            }), 500
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to generate insights: {str(e)}'
        }), 500

@app.route('/api/timeline', methods=['POST'])
def create_timeline():
    """Create a timeline of papers related to user query."""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({
                'success': False,
                'error': 'Please provide a search query.'
            }), 400
        
        print(f"Creating timeline for query: {query}")
        
        # Initialize timeline agent if not already done
        if not timeline_agent.chunked_texts:
            success = timeline_agent.initialize_system()
            if not success:
                return jsonify({
                    'success': False,
                    'error': 'No research papers found or failed to process papers'
                }), 400
        
        # Create timeline
        result = timeline_agent.create_timeline(query)
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Failed to create timeline: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 BioSphere AI - Space Research Intelligence Platform")
    print("=" * 60)
    print("Initializing system...")
    print("")
    
    # Try to initialize the systems
    try:
        initialization_message = "Loading PDF files..."
        success = rag_system.initialize_system()
        if success:
            print("✓ RAG System initialized successfully!")
            system_ready = True
            initialization_message = "System ready!"
        else:
            print("⚠ Warning: No PDF files found in data directory for RAG system.")
            system_ready = True
            initialization_message = "No PDF files found"
    except Exception as e:
        print(f"✗ Error initializing RAG system: {e}")
        system_ready = False
        initialization_message = f"Error: {str(e)}"
    
    # Initialize agents (will be done on-demand for better performance)
    print("✓ Knowledge Graph Agent ready (will initialize on first request)")
    print("✓ Insights Agent ready (will initialize on first request)")
    print("✓ Timeline Agent ready (will initialize on first request)")
    
    print("\n" + "=" * 60)
    print("🌟 Server starting on http://localhost:5000")
    print("=" * 60)
    print("\nUnified landing page with all features:")
    print("  📊 AI Summary - Get intelligent answers from research")
    print("  🕸️ Knowledge Graph - Visualize entity relationships")
    print("  📅 Timeline - View research chronologically")
    print("  💡 Insights - Random research discoveries")
    print("\n" + "=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000, use_reloader=False)