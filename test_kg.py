#!/usr/bin/env python3

from knowledge_graph_agent import KnowledgeGraphAgent
import json

def test_knowledge_graph():
    print("=== Testing Knowledge Graph Agent ===")
    
    # Initialize agent
    GROQ_API_KEY = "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"
    kg_agent = KnowledgeGraphAgent(GROQ_API_KEY)
    
    # Initialize system
    print("1. Initializing system...")
    success = kg_agent.initialize_system()
    print(f"   Success: {success}")
    print(f"   Chunks: {len(kg_agent.chunked_texts) if kg_agent.chunked_texts else 0}")
    print(f"   Papers: {len(kg_agent.paper_metadata) if kg_agent.paper_metadata else 0}")
    
    if not success:
        print("   FAILED: Could not initialize system")
        return
    
    # Test retrieve_relevant_papers
    print("\n2. Testing paper retrieval...")
    query = "radiation"
    relevant_papers = kg_agent.retrieve_relevant_papers(query, k=8)
    print(f"   Query: '{query}'")
    print(f"   Found {len(relevant_papers)} relevant papers:")
    
    for i, paper in enumerate(relevant_papers):
        print(f"     {i+1}. {paper['title'][:50]}... (score: {paper['relevance_score']:.3f})")
    
    # Test full knowledge graph creation
    print("\n3. Testing knowledge graph creation...")
    result = kg_agent.create_knowledge_graph(query)
    
    print(f"   Success: {result.get('success', False)}")
    if result.get('success', False):
        print(f"   Nodes: {len(result.get('nodes', []))}")
        print(f"   Links: {len(result.get('links', []))}")
        
        if result.get('nodes'):
            print("   First few nodes:")
            for node in result['nodes'][:3]:
                print(f"     - {node['id']}: {node['label']}")
        
        if result.get('links'):
            print("   First few links:")
            for link in result['links'][:3]:
                print(f"     - {link['source']} -> {link['target']}: {link['type']}")
    else:
        print(f"   Error: {result.get('error', 'Unknown error')}")
    
    # Print raw result for debugging
    print("\n4. Raw result (first 500 chars):")
    result_str = json.dumps(result, indent=2)
    print(result_str[:500] + "..." if len(result_str) > 500 else result_str)

if __name__ == "__main__":
    test_knowledge_graph()