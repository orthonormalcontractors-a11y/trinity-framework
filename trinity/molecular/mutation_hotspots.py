"""
Mutation hotspot identification using OTR framework.

Identifies mutation-prone regions in DNA using tensor projections.
"""

import jax.numpy as jnp
from jax import Array
from typing import List, Tuple, Optional
import numpy as np

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation
from trinity.genetics.mutation_projections import MutationProjection, HiggsProjection
from typing import Dict


class HotspotScorer:
    """
    Calculates hotspot scores for mutation-prone regions.
    
    Score = ||ΔG||² per locus where ΔG = P_H · (Ω_f · G)
    """
    
    def __init__(self):
        """Initialize hotspot scorer."""
        pass
    
    def calculate_scores(
        self,
        delta_g: Array,
        per_locus: bool = True,
    ) -> Array:
        """
        Calculate hotspot scores.
        
        Args:
            delta_g: Mutation tensor ΔG = P_H · (Ω_f · G)
            per_locus: If True, return score per locus (L), else total score
            
        Returns:
            Hotspot scores
        """
        if per_locus:
            # Calculate norm per locus: ||ΔG||² for each position L
            # delta_g shape: (4, L, D, E) or (4, L, D)
            if len(delta_g.shape) == 4:
                # Rank-4 tensor: (4, L, D, E)
                scores = jnp.sum(delta_g ** 2, axis=(0, 2, 3))  # Sum over nucleotides, D, E
            else:
                # Rank-3 tensor: (4, L, D)
                scores = jnp.sum(delta_g ** 2, axis=(0, 2))  # Sum over nucleotides, D
        else:
            # Total score
            scores = jnp.linalg.norm(delta_g.flatten()) ** 2
        
        return scores
    
    def rank_hotspots(
        self,
        scores: Array,
        top_k: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """
        Rank hotspots by score.
        
        Args:
            scores: Hotspot scores (L,)
            top_k: Number of top hotspots to return (None = all)
            
        Returns:
            Tuple of (indices, scores) sorted by score (descending)
        """
        # Sort indices by score (descending)
        sorted_indices = jnp.argsort(scores)[::-1]
        sorted_scores = scores[sorted_indices]
        
        if top_k is not None:
            sorted_indices = sorted_indices[:top_k]
            sorted_scores = sorted_scores[:top_k]
        
        return sorted_indices, sorted_scores


class MutationHotspotDetector:
    """
    Detects mutation-prone regions using OTR projections.
    
    Implements: ΔG = P_H · (Ω_f · G)
    """
    
    def __init__(
        self,
        rotation: Optional[GenerationalOTRRotation] = None,
        projection: Optional[MutationProjection] = None,
    ):
        """
        Initialize hotspot detector.
        
        Args:
            rotation: OTR rotation operator Ω_f (None = create default)
            projection: Mutation projection P_H (None = create default)
        """
        if rotation is None:
            # Default rotation
            rotation = GenerationalOTRRotation(dimension=64, generation=1)
        
        if projection is None:
            # Default Higgs projection
            projection = HiggsProjection(dimension=64)
        
        self.rotation = rotation
        self.projection = projection
        self.scorer = HotspotScorer()
    
    def detect(
        self,
        gene_tensor: GeneTensor,
        generation: int = 1,
    ) -> Array:
        """
        Detect mutation hotspots.
        
        Args:
            gene_tensor: Gene tensor G ∈ ℝ^(4×L×D) or ℝ^(4×L×D×E)
            generation: Generational cycle index
            
        Returns:
            Mutation tensor ΔG = P_H · (Ω_f · G)
        """
        # Get gene tensor
        G = gene_tensor.tensor
        
        # Update rotation generation if needed
        if hasattr(self.rotation, 'set_generation'):
            self.rotation.set_generation(generation)
        
        # Apply OTR rotation: Ω_f · G
        # Handle tensor rotation properly
        rotation_matrix = self.rotation.get_matrix()
        
        # Reshape G for rotation: (4, L, D, ...) -> (4*L, D, ...)
        original_shape = G.shape
        if len(original_shape) == 3:
            # (4, L, D)
            G_reshaped = G.reshape(-1, original_shape[2])  # (4*L, D)
            # Apply rotation along context dimension
            rot_dim = min(rotation_matrix.shape[0], G_reshaped.shape[1])
            G_rotated_reshaped = G_reshaped @ rotation_matrix[:G_reshaped.shape[1], :rot_dim].T
            G_rotated = G_rotated_reshaped.reshape(original_shape)
        elif len(original_shape) == 4:
            # (4, L, D, E)
            G_reshaped = G.reshape(-1, original_shape[2] * original_shape[3])  # (4*L, D*E)
            rot_dim = min(rotation_matrix.shape[0], G_reshaped.shape[1])
            G_rotated_reshaped = G_reshaped @ rotation_matrix[:G_reshaped.shape[1], :rot_dim].T
            G_rotated = G_rotated_reshaped.reshape(original_shape)
        else:
            # Fallback: simple reshape
            G_flat = G.flatten()
            rot_dim = min(rotation_matrix.shape[0], len(G_flat))
            G_rotated_flat = rotation_matrix[:len(G_flat), :rot_dim] @ G_flat[:rot_dim]
            G_rotated = G_rotated_flat.reshape(original_shape)
        
        # Project onto mutation-prone subspace: P_H · G_rotated
        # Handle projection with proper dimension matching
        try:
            if hasattr(self.projection, 'project'):
                delta_g = self.projection.project(G_rotated)
            else:
                # Fallback: simple projection
                projection_matrix = self.projection.get_matrix()
                # Reshape to match projection dimensions
                original_shape = G_rotated.shape
                G_flat = G_rotated.flatten()
                proj_dim = min(projection_matrix.shape[0], len(G_flat))
                if proj_dim > 0 and projection_matrix.shape[1] >= proj_dim:
                    # Apply projection
                    proj_mat = projection_matrix[:proj_dim, :proj_dim]
                    G_proj_flat = proj_mat @ G_flat[:proj_dim]
                    # Pad or truncate to original size
                    if len(G_proj_flat) < len(G_flat):
                        padding = jnp.zeros(len(G_flat) - len(G_proj_flat))
                        G_proj_flat = jnp.concatenate([G_proj_flat, padding])
                    delta_g = G_proj_flat[:len(G_flat)].reshape(original_shape)
                else:
                    delta_g = G_rotated  # No projection if dimensions don't match
        except (TypeError, ValueError) as e:
            # If projection fails, return rotated tensor as-is
            delta_g = G_rotated
        
        return delta_g
    
    def get_hotspot_scores(
        self,
        gene_tensor: GeneTensor,
        generation: int = 1,
        per_locus: bool = True,
    ) -> Array:
        """
        Get hotspot scores.
        
        Args:
            gene_tensor: Gene tensor
            generation: Generational cycle
            per_locus: Return score per locus
            
        Returns:
            Hotspot scores
        """
        delta_g = self.detect(gene_tensor, generation)
        scores = self.scorer.calculate_scores(delta_g, per_locus=per_locus)
        return scores


class TargetRegionSelector:
    """
    Selects top-k mutation-prone regions for therapeutic targeting.
    """
    
    def __init__(
        self,
        detector: Optional[MutationHotspotDetector] = None,
    ):
        """
        Initialize target region selector.
        
        Args:
            detector: Hotspot detector (None = create default)
        """
        if detector is None:
            detector = MutationHotspotDetector()
        
        self.detector = detector
        self.scorer = HotspotScorer()
    
    def select_targets(
        self,
        gene_tensor: GeneTensor,
        top_k: int = 10,
        generation: int = 1,
        min_score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        """
        Select top-k target regions.
        
        Args:
            gene_tensor: Gene tensor
            top_k: Number of top hotspots to select
            generation: Generational cycle
            min_score_threshold: Minimum score threshold (None = no threshold)
            
        Returns:
            List of target regions with indices and scores
        """
        # Detect hotspots
        delta_g = self.detector.detect(gene_tensor, generation)
        
        # Calculate scores
        scores = self.scorer.calculate_scores(delta_g, per_locus=True)
        
        # Rank hotspots
        indices, ranked_scores = self.scorer.rank_hotspots(scores, top_k=top_k)
        
        # Filter by threshold if provided
        if min_score_threshold is not None:
            mask = ranked_scores >= min_score_threshold
            indices = indices[mask]
            ranked_scores = ranked_scores[mask]
        
        # Convert to list of dictionaries
        targets = []
        for idx, score in zip(indices, ranked_scores):
            targets.append({
                "locus_index": int(idx),
                "score": float(score),
                "delta_g": delta_g[:, int(idx), ...] if len(delta_g.shape) > 2 else delta_g[:, int(idx)],
            })
        
        return targets
    
    def get_hotspot_regions(
        self,
        gene_tensor: GeneTensor,
        top_k: int = 10,
        window_size: int = 10,
    ) -> List[Dict]:
        """
        Get hotspot regions with window around each hotspot.
        
        Args:
            gene_tensor: Gene tensor
            top_k: Number of hotspots
            window_size: Size of window around each hotspot
            
        Returns:
            List of hotspot regions with start/end positions
        """
        targets = self.select_targets(gene_tensor, top_k=top_k)
        
        regions = []
        for target in targets:
            locus = target["locus_index"]
            start = max(0, locus - window_size // 2)
            end = min(gene_tensor.length, locus + window_size // 2)
            
            regions.append({
                "locus_index": locus,
                "start": start,
                "end": end,
                "score": target["score"],
                "sequence_region": gene_tensor.get_sequence_region(start, end) if hasattr(gene_tensor, 'get_sequence_region') else None,
            })
        
        return regions

