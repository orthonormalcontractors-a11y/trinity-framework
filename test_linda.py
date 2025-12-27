#!/usr/bin/env python3
"""Quick test of Linda AI functionality."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trinity.ai import LindaAI

def test_linda():
    """Test Linda AI with various queries."""
    print("Testing Linda AI Assistant")
    print("=" * 60)
    
    linda = LindaAI(enable_web_search=True, enable_learning=True)
    
    queries = [
        "What is OTR rotation?",
        "How do I compute mutation likelihood?",
        "Explain gene tensors",
        "What is the inverse design problem?",
        "Hello"
    ]
    
    for query in queries:
        print(f"\nUser: {query}")
        print("-" * 60)
        response = linda.query(query)
        print(f"Linda: {response[:500]}...")
        print()
    
    # Show stats
    stats = linda.get_stats()
    print("\nLinda Statistics:")
    print(f"  Conversations: {stats.get('conversations', 0)}")
    print(f"  Learned items: {stats.get('learned_items', 0)}")

if __name__ == "__main__":
    test_linda()

