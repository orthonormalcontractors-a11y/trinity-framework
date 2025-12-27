"""
Learned sequence embeddings for genetic sequences.

Supports DNA, RNA, and protein sequences with trainable embeddings.
"""

from typing import Dict, Optional, Union, List
import jax.numpy as jnp
from jax import Array
import numpy as np


class SequenceEmbedder:
    """
    Trainable sequence embedding module.
    
    Converts symbolic sequences (DNA/RNA/protein) to dense vector representations.
    """
    
    def __init__(
        self,
        vocab_size: int = 20,  # Standard amino acids + special tokens
        embedding_dim: int = 128,
        sequence_type: str = "protein",
        dtype: type = jnp.float32,
    ):
        """
        Initialize sequence embedder.
        
        Args:
            vocab_size: Size of vocabulary (alphabet size)
            embedding_dim: Dimension of embedding vectors
            sequence_type: Type of sequence ('dna', 'rna', 'protein')
            dtype: Data type for computations
        """
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.sequence_type = sequence_type
        self.dtype = dtype
        
        # Initialize vocabulary
        self.vocab = self._create_vocab()
        
        # Initialize embedding matrix
        key = np.random.PRNGKey(0)
        self.embedding_matrix = jnp.array(
            np.random.randn(vocab_size, embedding_dim).astype(np.float32)
            * np.sqrt(1.0 / embedding_dim),
            dtype=dtype,
        )
    
    def _create_vocab(self) -> Dict[str, int]:
        """Create vocabulary mapping for sequence type."""
        if self.sequence_type == "protein":
            # Standard 20 amino acids + special tokens
            amino_acids = "ACDEFGHIKLMNPQRSTVWY"
            vocab = {aa: i for i, aa in enumerate(amino_acids)}
            vocab["<UNK>"] = len(vocab)  # Unknown
            vocab["<PAD>"] = len(vocab)  # Padding
            vocab["<MASK>"] = len(vocab)  # Masking
        elif self.sequence_type == "dna":
            vocab = {"A": 0, "T": 1, "G": 2, "C": 3, "N": 4}
            vocab["<UNK>"] = len(vocab)
            vocab["<PAD>"] = len(vocab)
        elif self.sequence_type == "rna":
            vocab = {"A": 0, "U": 1, "G": 2, "C": 3, "N": 4}
            vocab["<UNK>"] = len(vocab)
            vocab["<PAD>"] = len(vocab)
        else:
            raise ValueError(f"Unknown sequence type: {self.sequence_type}")
        
        return vocab
    
    def tokenize(self, sequence: str) -> List[int]:
        """
        Tokenize a sequence string into integer tokens.
        
        Args:
            sequence: Sequence string
            
        Returns:
            List of token indices
        """
        tokens = []
        for char in sequence.upper():
            if char in self.vocab:
                tokens.append(self.vocab[char])
            else:
                tokens.append(self.vocab.get("<UNK>", 0))
        return tokens
    
    def embed(self, sequence: Union[str, List[int], Array]) -> Array:
        """
        Embed a sequence into dense vector representation.
        
        Args:
            sequence: Sequence as string, token list, or token array
            
        Returns:
            Embedded vector (embedding_dim,) or (seq_len, embedding_dim)
        """
        # Convert to tokens if needed
        if isinstance(sequence, str):
            tokens = self.tokenize(sequence)
            tokens = jnp.array(tokens, dtype=jnp.int32)
        elif isinstance(sequence, list):
            tokens = jnp.array(sequence, dtype=jnp.int32)
        else:
            tokens = jnp.array(sequence, dtype=jnp.int32)
        
        # Lookup embeddings
        if tokens.ndim == 0:
            # Single token
            return self.embedding_matrix[tokens]
        elif tokens.ndim == 1:
            # Sequence of tokens
            return self.embedding_matrix[tokens]
        else:
            # Batch of sequences
            return self.embedding_matrix[tokens]
    
    def embed_pooled(
        self,
        sequence: Union[str, List[int], Array],
        pooling: str = "mean",
    ) -> Array:
        """
        Embed sequence and pool to fixed-size vector.
        
        Args:
            sequence: Sequence to embed
            pooling: Pooling method ('mean', 'max', 'sum', 'last')
            
        Returns:
            Pooled embedding vector (embedding_dim,)
        """
        embeddings = self.embed(sequence)
        
        if embeddings.ndim == 1:
            # Already single vector
            return embeddings
        
        # Pool over sequence dimension
        if pooling == "mean":
            return jnp.mean(embeddings, axis=0)
        elif pooling == "max":
            return jnp.max(embeddings, axis=0)
        elif pooling == "sum":
            return jnp.sum(embeddings, axis=0)
        elif pooling == "last":
            return embeddings[-1]
        else:
            raise ValueError(f"Unknown pooling method: {pooling}")
    
    def update_embeddings(self, new_embedding_matrix: Array):
        """
        Update embedding matrix (for training).
        
        Args:
            new_embedding_matrix: New embedding matrix (vocab_size, embedding_dim)
        """
        if new_embedding_matrix.shape != (self.vocab_size, self.embedding_dim):
            raise ValueError(
                f"Embedding matrix must be ({self.vocab_size}, {self.embedding_dim}), "
                f"got {new_embedding_matrix.shape}"
            )
        self.embedding_matrix = jnp.array(new_embedding_matrix, dtype=self.dtype)

