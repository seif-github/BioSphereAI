#!/usr/bin/env python3

import requests
import json

def test_api_endpoint():
    print("=== Testing Knowledge Graph API Endpoint ===")
    
    # Test the actual API endpoint
    url = "http://127.0.0.1:5000/api/knowledge-graph"
    payload = {"query": "radiation"}
    
    try:
        print(f"1. Sending POST request to {url}")
        print(f"   Payload: {payload}")
        
        response = requests.post(url, json=payload)
        
        print(f"2. Response status: {response.status_code}")
        print(f"   Response headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"3. Response data:")
            print(f"   Success: {data.get('success')}")
            print(f"   Nodes: {len(data.get('nodes', []))}")
            print(f"   Links: {len(data.get('links', []))}")
            
            # Print first node and link for debugging
            if data.get('nodes'):
                print(f"   First node: {data['nodes'][0]}")
            if data.get('links'):
                print(f"   First link: {data['links'][0]}")
                
            # Print full response (truncated)
            response_str = json.dumps(data, indent=2)
            print(f"\n4. Full response (first 1000 chars):")
            print(response_str[:1000] + "..." if len(response_str) > 1000 else response_str)
        else:
            print(f"3. Error response: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("ERROR: Could not connect to the server. Make sure the Flask app is running on port 5000.")
    except Exception as e:
        print(f"ERROR: {e}")

if __name__ == "__main__":
    test_api_endpoint()