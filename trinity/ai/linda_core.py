"""
Linda AI Core Engine.

Main AI engine that processes queries and generates responses.
"""

from typing import List, Dict, Optional
from datetime import datetime
from trinity.ai.knowledge_base import KnowledgeBase
from trinity.ai.web_search import WebSearchAgent
from trinity.ai.response_formatter import ResponseFormatter
from trinity.ai.learning import LearningSystem
from trinity.ai.embeddings import EmbeddingManager
from trinity.ai.ollama_backend import OllamaBackend
from trinity.ai.ollama_config import OllamaConfig


class LindaAI:
    """
    Linda AI Assistant - Main engine.
    """
    
    def __init__(
        self,
        enable_web_search: bool = True,
        enable_learning: bool = True,
        ollama_model: str = "mistral",
        ollama_url: str = "http://localhost:11434",
    ):
        """
        Initialize Linda AI.
        
        Args:
            enable_web_search: Enable web search capabilities
            enable_learning: Enable learning from conversations
            ollama_model: Ollama model name (default: mistral)
            ollama_url: Ollama server URL (default: http://localhost:11434)
        """
        self.knowledge_base = KnowledgeBase()
        self.web_search = WebSearchAgent() if enable_web_search else None
        self.formatter = ResponseFormatter()
        self.learning = LearningSystem(self.knowledge_base) if enable_learning else None
        self.embeddings = EmbeddingManager()
        self.conversation_history = []
        
        # Initialize Ollama backend
        try:
            config = OllamaConfig(model=ollama_model, base_url=ollama_url)
            self.ollama_backend = OllamaBackend(config=config)
            self.use_ollama = True
        except Exception as e:
            print(f"Warning: Could not initialize Ollama backend: {e}")
            print("Falling back to knowledge base only mode")
            self.ollama_backend = None
            self.use_ollama = False
    
    def query(self, user_message: str, context: Optional[Dict] = None) -> str:
        """
        Process user query and generate response.
        
        Args:
            user_message: User's message
            context: Optional context (current tab, results, etc.)
            
        Returns:
            Linda's response
        """
        # Clean query - remove common question words but keep important ones
        cleaned_query = user_message.lower()
        question_words = ["what", "is", "are", "how", "do", "does", "explain", "tell", "me", "about", "the", "a", "an"]
        query_words = [w for w in cleaned_query.split() if w not in question_words and len(w) > 2]
        cleaned_query = " ".join(query_words) if query_words else user_message
        
        # Search knowledge base - try multiple search strategies
        kb_results = self.knowledge_base.search(cleaned_query)
        
        # Also search for framework-related queries
        framework_terms = ["trinity", "framework", "system", "otr", "rotation", "sequence", "structure"]
        if any(term in cleaned_query for term in framework_terms):
            framework_results = self.knowledge_base.search("trinity framework")
            if framework_results:
                kb_results = framework_results + kb_results
        
        # If no results, try searching individual words
        if not kb_results and query_words:
            for word in query_words:
                if len(word) > 3:  # Skip short words
                    word_results = self.knowledge_base.search(word)
                    if word_results:
                        kb_results = word_results
                        break
        
        # Fallback to original query if still no results
        if not kb_results:
            kb_results = self.knowledge_base.search(user_message)
        
        # Last resort: search for "overview" or "how it works"
        if not kb_results:
            overview_results = self.knowledge_base.search("overview")
            if overview_results:
                kb_results = overview_results
        
        # Perform web search if enabled and needed
        web_results = None
        if self.web_search and self._needs_web_search(user_message, kb_results):
            web_results = self.web_search.aggregate_search(user_message)
        
        # Build context for Ollama
        ollama_context = {
            "kb_results": kb_results,
            "web_search_results": web_results,
        }
        if context:
            ollama_context.update(context)
        
        # Generate response using Ollama
        if self.use_ollama and self.ollama_backend:
            try:
                # Build system prompt with KB context
                system_prompt = self._build_system_prompt(kb_results)
                
                # Query Ollama
                response = self.ollama_backend.query(
                    prompt=user_message,
                    context=ollama_context,
                    system_prompt=system_prompt
                )
                
                # Format response
                formatted_response = self.formatter.format(response)
                
            except Exception as e:
                # Fallback to KB-based response
                print(f"Ollama error: {e}")
                response = self._generate_response(
                    user_message=user_message,
                    kb_results=kb_results,
                    web_results=web_results,
                    context=context
                )
                formatted_response = self.formatter.format(response)
        else:
            # Fallback to KB-based response
            response = self._generate_response(
                user_message=user_message,
                kb_results=kb_results,
                web_results=web_results,
                context=context
            )
            formatted_response = self.formatter.format(response)
        
        # Store conversation
        self.conversation_history.append({
            "user": user_message,
            "linda": formatted_response,
            "timestamp": str(datetime.now())
        })
        
        # Learn from conversation
        if self.learning:
            learning_context = {
                "kb_results": kb_results,
                "web_search_results": web_results
            }
            if context:
                learning_context.update(context)
            self.learning.analyze_conversation(
                user_message, formatted_response, learning_context
            )
        
        return formatted_response
    
    def _build_system_prompt(self, kb_results: List[Dict]) -> str:
        """
        Build system prompt from knowledge base results.
        
        Args:
            kb_results: Knowledge base search results
            
        Returns:
            System prompt string
        """
        base_prompt = """You are Linda, an AI assistant for the Trinity Framework - a computational framework for sequence-structure-intervention modeling based on Orthogonal Tensor Rotation (OTR) theory.

Your role is to help users understand:
- OTR (Orthogonal Tensor Rotation) concepts and mathematics
- Genetic tensor representations
- Mutation prediction using projection operators
- Time-evolution of genetic systems
- The Trinity Framework architecture and usage

Be helpful, accurate, and provide clear explanations with mathematical formulations when relevant."""
        
        if kb_results:
            kb_context = "\n\nRelevant knowledge base information:\n"
            for i, result in enumerate(kb_results[:3], 1):
                kb_context += f"{i}. {result.get('topic', 'Unknown')}: {result.get('content', '')[:300]}\n"
            base_prompt += kb_context
        
        return base_prompt
    
    def _needs_web_search(self, query: str, kb_results: List[Dict]) -> bool:
        """
        Determine if web search is needed.
        
        Args:
            query: User query
            kb_results: Knowledge base results
            
        Returns:
            True if web search needed
        """
        # Search if no good KB results or query seems to need external info
        if len(kb_results) == 0:
            return True
        
        # Check if query asks for external information
        external_keywords = [
            "research", "paper", "study", "recent", "latest", "news",
            "what is", "explain", "how does", "why"
        ]
        
        query_lower = query.lower()
        if any(keyword in query_lower for keyword in external_keywords):
            return True
        
        return False
    
    def _generate_response(self, user_message: str, kb_results: List[Dict],
                          web_results: Optional[Dict], context: Optional[Dict]) -> str:
        """
        Generate response from knowledge base and web results.
        
        Args:
            user_message: User's message
            kb_results: Knowledge base results
            web_results: Web search results
            context: Optional context
            
        Returns:
            Generated response
        """
        response_parts = []
        
        # Start with greeting if appropriate
        if self._is_greeting(user_message):
            response_parts.append("Hello! I'm Linda, your AI assistant for the Trinity Framework. How can I help you today?")
            return "\n".join(response_parts)
        
        # Use knowledge base results
        if kb_results:
            best_match = kb_results[0]  # Use first result
            
            response_parts.append(f"**{best_match['topic']}**\n")
            response_parts.append(best_match['content'])
            
            if best_match.get('formula'):
                response_parts.append(f"\n**Formula:** {best_match['formula']}")
            
            if best_match.get('code_example'):
                response_parts.append(f"\n**Example:**\n```python\n{best_match['code_example']}\n```")
            
            # Add related topics if available
            if len(kb_results) > 1:
                response_parts.append("\n**Related topics:**")
                for result in kb_results[1:3]:  # Show 2 more
                    response_parts.append(f"- {result['topic']}")
        
        # Add web search results if available
        if web_results:
            response_parts.append("\n**Additional Information:**\n")
            
            # Add Wikipedia if available
            if web_results.get('wikipedia'):
                wiki = web_results['wikipedia'][0]
                response_parts.append(f"According to Wikipedia: {wiki['snippet'][:200]}...")
                response_parts.append(f"Source: {wiki['url']}")
            
            # Add web results
            if web_results.get('web'):
                response_parts.append("\n**Web Sources:**")
                for i, result in enumerate(web_results['web'][:2], 1):
                    response_parts.append(f"{i}. {result['title']}")
                    response_parts.append(f"   {result['snippet'][:150]}...")
                    response_parts.append(f"   {result['url']}")
        
        # If no results found, provide helpful framework explanation
        if not kb_results and not web_results:
            query_lower = user_message.lower()
            
            # Check if it's a general framework question
            framework_keywords = ["trinity", "framework", "system", "how does", "how it works", "explain", "what is"]
            if any(keyword in query_lower for keyword in framework_keywords):
                response_parts.append(
                    """**Trinity Framework Overview**

The Trinity Framework is a computational system for modeling the relationship between genetic sequences, protein structures, and disease states using Orthogonal Tensor Rotation (OTR) theory.

**Core Components:**

1. **Sequence Space (H_S)**: Genetic sequences represented as high-dimensional vectors/tensors
2. **Structure Space (H_P)**: Protein structures represented as geometric tensors
3. **Folding Operator (Π_f)**: Projects sequences to structures: Π_f : H_S → H_P
4. **Pathology Rotation (Ω_d)**: Models disease as misalignment: S_disease = Ω_d S_healthy
5. **Intervention (Ω_c)**: Corrective operator to restore alignment: Ω_c ≈ Ω_d⁻¹

**How It Works:**

The framework uses mathematical operators to:
- Transform sequences into structures
- Model disease as rotations in sequence space
- Find interventions that restore proper alignment
- Solve inverse design problems to predict therapeutic interventions

**Key Features:**
- Generational rotations: Ω_f = R(n · θ₀) where θ₀ ≈ 42°
- Gene tensors: G ∈ ℝ^(4×L×D) for nucleotide sequences
- Mutation likelihood prediction
- Superfield representations for epigenetic context

Would you like me to explain any specific aspect in more detail?"""
                )
            else:
                response_parts.append(
                    "I'm not sure about that. Could you rephrase your question? "
                    "I can help with:\n"
                    "- Trinity Framework concepts and functions\n"
                    "- Mathematical formulations\n"
                    "- Code examples and usage\n"
                    "- Data analysis explanations\n\n"
                    "Try asking about:\n"
                    "- 'What is OTR rotation?'\n"
                    "- 'How do I compute mutation likelihood?'\n"
                    "- 'Explain gene tensors'\n"
                    "- 'What is the inverse design problem?'\n"
                    "- 'How does the Trinity Framework work?'"
                )
        
        # Add helpful follow-up
        if kb_results or web_results:
            response_parts.append(
                "\nWould you like me to explain any part in more detail or help with something else?"
            )
        
        return "\n\n".join(response_parts)
    
    def _is_greeting(self, message: str) -> bool:
        """Check if message is a greeting."""
        message_lower = message.lower().strip()
        
        # Exact greetings
        exact_greetings = ["hello", "hi", "hey", "greetings", "good morning", "good afternoon", "good evening"]
        if message_lower in exact_greetings:
            return True
        
        # Greeting patterns (but not questions about the system)
        greeting_patterns = ["hello", "hi there", "hey there"]
        if any(pattern in message_lower for pattern in greeting_patterns) and len(message_lower.split()) <= 3:
            return True
        
        return False
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history."""
        return self.conversation_history
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_stats(self) -> Dict:
        """Get Linda's statistics."""
        stats = {
            "conversations": len(self.conversation_history)
        }
        
        if self.learning:
            stats.update(self.learning.get_conversation_stats())
        
        return stats

