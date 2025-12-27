"""
Hotspot identification for mutation-prone regions.

Implements ΔG = P_H · (Ω_f · G) for identifying DNA mutation hotspots.
"""

from typing import Optional, Dict, Any, List
import jax.numpy as jnp
from jax import Array
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation
from trinity.genetics.mutation_projections import HiggsProjection


class HotspotIdentifier:
    """
    Identifies mutation hotspots in gene tensors.
    
    Computes ΔG = P_H · (Ω_f · G) and returns top-k loci with highest ||ΔG||.
    """
    
    def __init__(
        self,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        projection_operator: Optional[HiggsProjection] = None,
    ):
        """
        Initialize hotspot identifier.
        
        Args:
            rotation_operator: OTR rotation operator Ω_f (None = create default)
            projection_operator: Higgs projection operator P_H (None = create default)
        """
        self.rotation_operator = rotation_operator
        self.projection_operator = projection_operator
    
    def identify_hotspots(
        self,
        gene_tensor: GeneTensor,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        projection_operator: Optional[HiggsProjection] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Identify mutation hotspots.
        
        Computes ΔG = P_H · (Ω_f · G) and returns top-k loci with highest ||ΔG||.
        
        Args:
            gene_tensor: Gene tensor G
            rotation_operator: OTR rotation operator Ω_f (None = use instance default)
            projection_operator: Higgs projection operator P_H (None = use instance default)
            top_k: Number of top hotspots to return
            
        Returns:
            Dictionary with:
            - 'hotspots': List of (position, score) tuples
            - 'delta_g': Mutation difference tensor ΔG
            - 'scores': Array of hotspot scores for all positions
        """
        # Use provided operators or instance defaults
        omega_f = rotation_operator or self.rotation_operator
        P_H = projection_operator or self.projection_operator
        
        # Initialize operators if needed
        if omega_f is None:
            # Create default rotation operator
            # Use context dimension for rotation space
            omega_f = GenerationalOTRRotation(
                dimension=gene_tensor.context_dim,
                generation=0,
            )
        
        if P_H is None:
            # Create default projection operator
            # Use flattened tensor dimension
            tensor_size = int(np.prod(gene_tensor.tensor.shape))
            P_H = HiggsProjection(
                dimension=tensor_size,
                num_attractors=3,
            )
        
        # Step 1: Apply rotation Ω_f · G
        # Flatten gene tensor for rotation
        G_flat = gene_tensor.flatten()
        
        # Apply rotation (handle dimension mismatch)
        rotation_matrix = omega_f.get_matrix()
        if rotation_matrix.shape[0] != len(G_flat):
            # If dimensions don't match, use identity or pad
            if rotation_matrix.shape[0] < len(G_flat):
                # Pad rotation matrix
                identity_pad = jnp.eye(
                    len(G_flat) - rotation_matrix.shape[0],
                    dtype=rotation_matrix.dtype
                )
                rotation_matrix = jnp.block([
                    [rotation_matrix, jnp.zeros((rotation_matrix.shape[0], identity_pad.shape[1]))],
                    [jnp.zeros((identity_pad.shape[0], rotation_matrix.shape[1])), identity_pad]
                ])
            else:
                # Truncate rotation matrix
                rotation_matrix = rotation_matrix[:len(G_flat), :len(G_flat)]
        
        G_rotated = jnp.dot(rotation_matrix, G_flat)
        
        # Step 2: Apply projection P_H · (Ω_f · G)
        # Reshape for projection if needed
        if P_H.dimension != len(G_rotated):
            # Adjust projection dimension
            if P_H.dimension > len(G_rotated):
                # Truncate projection
                P_H_matrix = P_H.get_projection_matrix()[:len(G_rotated), :len(G_rotated)]
            else:
                # Pad projection
                pad_size = len(G_rotated) - P_H.dimension
                P_H_matrix = P_H.get_projection_matrix()
                identity_pad = jnp.eye(pad_size, dtype=P_H_matrix.dtype)
                P_H_matrix = jnp.block([
                    [P_H_matrix, jnp.zeros((P_H_matrix.shape[0], pad_size))],
                    [jnp.zeros((pad_size, P_H_matrix.shape[1])), identity_pad]
                ])
        else:
            P_H_matrix = P_H.get_projection_matrix()
        
        delta_g_flat = jnp.dot(P_H_matrix, G_rotated)
        
        # Reshape delta_g back to original tensor shape
        delta_g = delta_g_flat.reshape(gene_tensor.tensor.shape)
        
        # Step 3: Compute hotspot scores ||ΔG|| for each position
        # Compute norm per position
        if gene_tensor.tensor.ndim == 4:
            # Rank-4: (4, L, D, E) -> sum over (4, D, E) for each position
            scores = jnp.array([
                jnp.linalg.norm(delta_g[:, i, :, :])
                for i in range(gene_tensor.length)
            ])
        else:
            # Rank-3: (4, L, D) -> sum over (4, D) for each position
            scores = jnp.array([
                jnp.linalg.norm(delta_g[:, i, :])
                for i in range(gene_tensor.length)
            ])
        
        # Step 4: Get top-k hotspots
        top_k_indices = jnp.argsort(scores)[::-1][:top_k]
        hotspots = [
            (int(pos), float(scores[int(pos)]))
            for pos in top_k_indices
        ]
        
        return {
            'hotspots': hotspots,
            'delta_g': delta_g,
            'scores': scores,
            'top_k': top_k,
        }
    
    def compute_delta_g(
        self,
        gene_tensor: GeneTensor,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
        projection_operator: Optional[HiggsProjection] = None,
    ) -> Array:
        """
        Compute mutation difference tensor ΔG = P_H · (Ω_f · G).
        
        Args:
            gene_tensor: Gene tensor G
            rotation_operator: OTR rotation operator Ω_f
            projection_operator: Higgs projection operator P_H
            
        Returns:
            Mutation difference tensor ΔG
        """
        result = self.identify_hotspots(
            gene_tensor,
            rotation_operator=rotation_operator,
            projection_operator=projection_operator,
            top_k=gene_tensor.length,  # Get all positions
        )
        return result['delta_g']

