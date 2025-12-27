"""
Ollama backend for Linda AI.

Provides interface to Ollama API using Mistral model.
"""

import requests
import json
from typing import Optional, Dict, Callable, List
from trinity.ai.ollama_config import OllamaConfig


class OllamaBackend:
    """
    Backend for Ollama API integration.
    
    Connects to Ollama server and uses Mistral model for responses.
    """
    
    def __init__(
        self,
        config: Optional[OllamaConfig] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize Ollama backend.
        
        Args:
            config: OllamaConfig instance (optional)
            model: Model name override
            base_url: Base URL override
        """
        if config is None:
            config = OllamaConfig.from_file()
        
        if model:
            config.model = model
        if base_url:
            config.base_url = base_url
        
        self.config = config
        self.base_url = config.base_url
        self.model = config.model
        self.conversation_history: List[Dict] = []
        
        # Test connection
        self._test_connection()
    
    def _test_connection(self) -> bool:
        """
        Test connection to Ollama server.
        
        Returns:
            True if connection successful
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=5
            )
            return response.status_code == 200
        except Exception:
            return False
    
    def _make_request(
        self,
        endpoint: str,
        data: Dict,
        stream: bool = False,
    ):
        """
        Make request to Ollama API.
        
        Args:
            endpoint: API endpoint
            data: Request data
            stream: Whether to stream response
            
        Returns:
            Response object or generator for streaming
        """
        url = f"{self.base_url}/api/{endpoint}"
        
        if stream:
            response = requests.post(
                url,
                json=data,
                stream=True,
                timeout=self.config.timeout
            )
            return response
        else:
            for attempt in range(self.config.max_retries):
                try:
                    response = requests.post(
                        url,
                        json=data,
                        timeout=self.config.timeout
                    )
                    response.raise_for_status()
                    return response.json()
                except requests.exceptions.RequestException as e:
                    if attempt == self.config.max_retries - 1:
                        raise Exception(f"Ollama API request failed after {self.config.max_retries} attempts: {e}")
                    continue
    
    def query(
        self,
        prompt: str,
        context: Optional[Dict] = None,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        Query Ollama model.
        
        Args:
            prompt: User prompt
            context: Optional context dictionary
            system_prompt: Optional system prompt
            
        Returns:
            Model response
        """
        # Build messages
        messages = []
        
        # System prompt
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        elif not system_prompt:
            # Default system prompt for Trinity Framework
            messages.append({
                "role": "system",
                "content": "You are Linda, an AI assistant for the Trinity Framework - a computational framework for sequence-structure-intervention modeling based on Orthogonal Tensor Rotation (OTR) theory. Help users understand OTR concepts, genetic tensor representations, mutation prediction, and the Trinity Framework."
            })
        
        # Add conversation history
        for entry in self.conversation_history[-5:]:  # Last 5 exchanges
            if "user" in entry:
                messages.append({"role": "user", "content": entry["user"]})
            if "assistant" in entry:
                messages.append({"role": "assistant", "content": entry["assistant"]})
        
        # Add current prompt
        messages.append({"role": "user", "content": prompt})
        
        # Add context if provided
        if context:
            context_text = self._format_context(context)
            if context_text:
                messages[-1]["content"] = f"{context_text}\n\n{prompt}"
        
        # Make request
        data = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k,
            }
        }
        
        try:
            response = self._make_request("chat", data)
            
            if "message" in response and "content" in response["message"]:
                answer = response["message"]["content"]
                
                # Store in conversation history
                self.conversation_history.append({
                    "user": prompt,
                    "assistant": answer,
                })
                
                return answer
            else:
                return "Error: Unexpected response format from Ollama"
                
        except Exception as e:
            return f"Error querying Ollama: {str(e)}"
    
    def stream_query(
        self,
        prompt: str,
        callback: Callable[[str], None],
        context: Optional[Dict] = None,
    ):
        """
        Stream query response.
        
        Args:
            prompt: User prompt
            callback: Callback function for each chunk
            context: Optional context dictionary
        """
        messages = [{"role": "user", "content": prompt}]
        
        if context:
            context_text = self._format_context(context)
            if context_text:
                messages[0]["content"] = f"{context_text}\n\n{prompt}"
        
        data = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k,
            }
        }
        
        try:
            response = self._make_request("chat", data, stream=True)
            full_response = ""
            
            for line in response.iter_lines():
                if line:
                    try:
                        chunk_data = json.loads(line)
                        if "message" in chunk_data and "content" in chunk_data["message"]:
                            content = chunk_data["message"]["content"]
                            full_response += content
                            callback(content)
                    except json.JSONDecodeError:
                        continue
            
            # Store in conversation history
            self.conversation_history.append({
                "user": prompt,
                "assistant": full_response,
            })
            
        except Exception as e:
            callback(f"Error: {str(e)}")
    
    def _format_context(self, context: Dict) -> str:
        """
        Format context dictionary into text.
        
        Args:
            context: Context dictionary
            
        Returns:
            Formatted context string
        """
        parts = []
        
        if "kb_results" in context and context["kb_results"]:
            parts.append("Relevant information:")
            for result in context["kb_results"][:3]:
                if "topic" in result:
                    parts.append(f"- {result['topic']}: {result.get('content', '')[:200]}")
        
        if "web_search_results" in context and context["web_search_results"]:
            parts.append("\nAdditional web information:")
            web_results = context["web_search_results"]
            if "wikipedia" in web_results and web_results["wikipedia"]:
                wiki = web_results["wikipedia"][0]
                parts.append(f"- Wikipedia: {wiki.get('snippet', '')[:200]}")
        
        return "\n".join(parts)
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []
    
    def get_stats(self) -> Dict:
        """Get backend statistics."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "conversations": len(self.conversation_history),
            "connected": self._test_connection(),
        }

