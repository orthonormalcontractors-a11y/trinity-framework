"""
Learning system for Linda AI.

Enables Linda to learn from conversations and web searches.
"""

import json
import os
from typing import Dict, List, Optional
from datetime import datetime
from trinity.ai.knowledge_base import KnowledgeBase


class LearningSystem:
    """
    Learning system that improves Linda's knowledge over time.
    """
    
    def __init__(self, knowledge_base: KnowledgeBase):
        """
        Initialize learning system.
        
        Args:
            knowledge_base: Knowledge base instance
        """
        self.knowledge_base = knowledge_base
        self.conversation_history = []
    
    def analyze_conversation(self, user_message: str, linda_response: str,
                            context: Optional[Dict] = None):
        """
        Analyze conversation for learning opportunities.
        
        Args:
            user_message: User's message
            linda_response: Linda's response
            context: Optional context dictionary
        """
        # Store conversation
        context_str = str(context) if context else None
        self.knowledge_base.log_conversation(user_message, linda_response, context_str)
        
        # Identify potential knowledge gaps
        gaps = self._identify_knowledge_gaps(user_message, linda_response)
        
        # Extract new information from web search results if available
        if context and isinstance(context, dict) and "web_search_results" in context:
            web_results = context["web_search_results"]
            if web_results is not None:
                self._extract_knowledge_from_web(web_results)
    
    def _identify_knowledge_gaps(self, user_message: str, linda_response: str) -> List[str]:
        """
        Identify knowledge gaps from conversation.
        
        Args:
            user_message: User's message
            linda_response: Linda's response
            
        Returns:
            List of identified gaps
        """
        gaps = []
        
        # Check if Linda said "I don't know" or similar
        uncertainty_phrases = [
            "i don't know",
            "i'm not sure",
            "i cannot",
            "unable to",
            "not available"
        ]
        
        response_lower = linda_response.lower()
        for phrase in uncertainty_phrases:
            if phrase in response_lower:
                gaps.append(user_message)
                break
        
        return gaps
    
    def _extract_knowledge_from_web(self, web_results: Dict):
        """
        Extract knowledge from web search results.
        
        Args:
            web_results: Dictionary of web search results
        """
        # Extract relevant information from web results
        for source, results in web_results.items():
            for result in results[:2]:  # Top 2 results per source
                snippet = result.get("snippet", "")
                title = result.get("title", "")
                
                # Simple extraction: look for definitions or explanations
                if len(snippet) > 50:  # Meaningful content
                    self.knowledge_base.add_learned_knowledge(
                        source=f"web_{source}",
                        topic=title[:100],
                        content=snippet[:500],
                        confidence=0.6
                    )
    
    def update_knowledge_base(self, topic: str, content: str,
                             category: str = "learned",
                             code_example: Optional[str] = None):
        """
        Update knowledge base with new information.
        
        Args:
            topic: Topic name
            content: Content description
            category: Knowledge category
            code_example: Optional code example
        """
        self.knowledge_base.add_knowledge(
            category=category,
            topic=topic,
            content=content,
            code_example=code_example
        )
    
    def get_conversation_stats(self) -> Dict:
        """
        Get statistics about conversations.
        
        Returns:
            Dictionary with statistics
        """
        conn = self.knowledge_base.db_path
        import sqlite3
        
        conn_db = sqlite3.connect(conn)
        cursor = conn_db.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM conversations")
        total_conversations = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM learned_knowledge")
        learned_items = cursor.fetchone()[0]
        
        conn_db.close()
        
        return {
            "total_conversations": total_conversations,
            "learned_items": learned_items
        }

