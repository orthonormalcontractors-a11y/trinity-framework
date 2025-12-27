"""
Tensor-valued Fourier transforms for genetic motif analysis.

Analyzes genetic motifs in frequency space.
"""

from typing import Optional
import jax.numpy as jnp
from jax import Array
import numpy as np


class TensorFourierTransform:
    """
    Tensor-valued Fourier transform for gene tensors.
    
    Analyzes genetic motifs in frequency space.
    """
    
    def __init__(self, dtype: type = jnp.complex64):
        """
        Initialize tensor Fourier transform.
        
        Args:
            dtype: Data type (complex for Fourier)
        """
        self.dtype = dtype
    
    def transform(
        self,
        gene_tensor: Array,
        axis: int = 1,  # Transform along sequence length axis
    ) -> Array:
        """
        Compute Fourier transform along specified axis.
        
        Args:
            gene_tensor: Gene tensor (4, L, D)
            axis: Axis to transform along (1 = sequence length)
            
        Returns:
            Fourier-transformed tensor
        """
        gene_tensor = jnp.array(gene_tensor, dtype=self.dtype)
        
        # Compute FFT along specified axis
        fft_result = jnp.fft.fft(gene_tensor, axis=axis)
        
        return fft_result
    
    def inverse_transform(
        self,
        frequency_tensor: Array,
        axis: int = 1,
    ) -> Array:
        """
        Compute inverse Fourier transform.
        
        Args:
            frequency_tensor: Frequency-domain tensor
            axis: Axis to transform along
            
        Returns:
            Reconstructed gene tensor
        """
        frequency_tensor = jnp.array(frequency_tensor, dtype=self.dtype)
        
        # Compute inverse FFT
        ift_result = jnp.fft.ifft(frequency_tensor, axis=axis)
        
        return jnp.real(ift_result)  # Return real part
    
    def analyze_motifs(
        self,
        gene_tensor: Array,
        motif_length: int = 3,
    ) -> dict:
        """
        Analyze genetic motifs in frequency space.
        
        Args:
            gene_tensor: Gene tensor (4, L, D)
            motif_length: Length of motifs to analyze
            
        Returns:
            Dictionary with motif analysis:
            - 'frequency_spectrum': Frequency components
            - 'dominant_frequencies': Dominant frequency modes
            - 'motif_power': Power spectrum
        """
        # Transform to frequency space
        freq_tensor = self.transform(gene_tensor, axis=1)
        
        # Compute power spectrum
        power_spectrum = jnp.abs(freq_tensor) ** 2
        
        # Find dominant frequencies
        # Average over nucleotide and context dimensions
        power_1d = jnp.mean(power_spectrum, axis=(0, 2))
        
        # Get top frequencies
        top_k = min(motif_length, len(power_1d))
        top_indices = jnp.argsort(power_1d)[-top_k:]
        dominant_frequencies = jnp.array(top_indices)
        
        return {
            "frequency_spectrum": freq_tensor,
            "dominant_frequencies": dominant_frequencies,
            "motif_power": power_spectrum,
            "power_1d": power_1d,
        }
    
    def filter_frequencies(
        self,
        frequency_tensor: Array,
        keep_frequencies: Array,
        axis: int = 1,
    ) -> Array:
        """
        Filter frequency tensor to keep only specified frequencies.
        
        Args:
            frequency_tensor: Frequency-domain tensor
            keep_frequencies: Indices of frequencies to keep
            axis: Axis along which to filter
            
        Returns:
            Filtered frequency tensor
        """
        filtered = jnp.zeros_like(frequency_tensor)
        
        # Create mask
        mask = jnp.zeros(frequency_tensor.shape[axis], dtype=bool)
        mask = mask.at[keep_frequencies].set(True)
        
        # Apply mask along axis
        if axis == 0:
            filtered = jnp.where(mask[:, None, None], frequency_tensor, 0)
        elif axis == 1:
            filtered = jnp.where(mask[None, :, None], frequency_tensor, 0)
        elif axis == 2:
            filtered = jnp.where(mask[None, None, :], frequency_tensor, 0)
        
        return filtered
    
    def compute_spectral_entropy(
        self,
        gene_tensor: Array,
    ) -> float:
        """
        Compute spectral entropy of gene tensor.
        
        Measures complexity/diversity in frequency space.
        
        Args:
            gene_tensor: Gene tensor
            
        Returns:
            Spectral entropy
        """
        # Transform to frequency space
        freq_tensor = self.transform(gene_tensor)
        
        # Compute power spectrum
        power = jnp.abs(freq_tensor) ** 2
        
        # Normalize to probability distribution
        power_flat = jnp.ravel(power)
        power_sum = jnp.sum(power_flat)
        
        if power_sum < 1e-10:
            return 0.0
        
        prob = power_flat / power_sum
        
        # Compute entropy: -Σ p log p
        # Avoid log(0)
        prob = jnp.clip(prob, 1e-10, 1.0)
        entropy = -jnp.sum(prob * jnp.log(prob))
        
        return float(entropy)

