"""
Vector embeddings for RAG (Retrieval Augmented Generation).

Uses sentence transformers for semantic search.
"""

from typing import List, Optional
import numpy as np


class EmbeddingManager:
    """
    Manages embeddings for semantic search in knowledge base.
    """
    
    def __init__(self):
        """Initialize embedding manager."""
        self.encoder = None
        self._try_load_encoder()
    
    def _try_load_encoder(self):
        """Try to load sentence transformer encoder."""
        try:
            from sentence_transformers import SentenceTransformer
            # Use a lightweight model
            self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        except ImportError:
            # Fallback: use simple TF-IDF-like approach
            self.encoder = None
    
    def encode(self, text: str) -> np.ndarray:
        """
        Encode text to vector.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        if self.encoder is not None:
            return self.encoder.encode(text)
        else:
            # Simple fallback: return zero vector
            return np.zeros(384)  # Default dimension for MiniLM
    
    def encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode multiple texts.
        
        Args:
            texts: List of texts
            
        Returns:
            Array of embeddings
        """
        if self.encoder is not None:
            return self.encoder.encode(texts)
        else:
            return np.zeros((len(texts), 384))
    
    def similarity(self, query: str, candidates: List[str]) -> List[float]:
        """
        Compute similarity between query and candidates.
        
        Args:
            query: Query text
            candidates: List of candidate texts
            
        Returns:
            List of similarity scores
        """
        if self.encoder is not None:
            query_emb = self.encode(query)
            candidate_embs = self.encode_batch(candidates)
            
            # Cosine similarity
            similarities = np.dot(candidate_embs, query_emb) / (
                np.linalg.norm(candidate_embs, axis=1) * np.linalg.norm(query_emb) + 1e-10
            )
            
            return similarities.tolist()
        else:
            # Simple keyword matching fallback
            query_lower = query.lower()
            scores = []
            for candidate in candidates:
                candidate_lower = candidate.lower()
                # Simple word overlap
                query_words = set(query_lower.split())
                candidate_words = set(candidate_lower.split())
                if len(query_words) > 0:
                    overlap = len(query_words & candidate_words) / len(query_words)
                    scores.append(overlap)
                else:
                    scores.append(0.0)
            return scores
    
    def find_most_similar(self, query: str, candidates: List[str], top_k: int = 3) -> List[tuple]:
        """
        Find most similar candidates to query.
        
        Args:
            query: Query text
            candidates: List of candidate texts
            top_k: Number of top results
            
        Returns:
            List of (index, score) tuples
        """
        similarities = self.similarity(query, candidates)
        indexed = [(i, score) for i, score in enumerate(similarities)]
        indexed.sort(key=lambda x: x[1], reverse=True)
        return indexed[:top_k]

