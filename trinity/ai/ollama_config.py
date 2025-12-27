"""
Configuration for Ollama backend.

Settings for connecting to Ollama API and using Mistral model.
"""

import json
import os
from pathlib import Path
from typing import Dict, Optional


class OllamaConfig:
    """Configuration for Ollama backend."""
    
    def __init__(
        self,
        model: str = "mistral",
        base_url: str = "http://localhost:11434",
        timeout: int = 30,
        max_retries: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.9,
        top_k: int = 40,
    ):
        """
        Initialize Ollama configuration.
        
        Args:
            model: Model name (mistral, mistral:7b, etc.)
            base_url: Ollama server URL
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
        """
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
    
    @classmethod
    def from_file(cls, config_path: str = "./ollama_config.json") -> "OllamaConfig":
        """
        Load configuration from JSON file.
        
        Args:
            config_path: Path to config file
            
        Returns:
            OllamaConfig instance
        """
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config_dict = json.load(f)
            return cls(**config_dict)
        return cls()
    
    def to_file(self, config_path: str = "./ollama_config.json"):
        """
        Save configuration to JSON file.
        
        Args:
            config_path: Path to config file
        """
        config_dict = {
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }

