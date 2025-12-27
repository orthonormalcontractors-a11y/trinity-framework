"""
Therapeutic strategies: cross-linking and isotope targeting.

Implements cross-linker design and radioactive isotope targeting.
"""

from typing import Optional, Dict, Any
import jax.numpy as jnp
from jax import Array
import numpy as np
import math

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.molecule_tensors import MoleculeTensor
from trinity.genetics.otr_rotations import GenerationalOTRRotation


class CrossLinkerDesigner:
    """
    Designer for covalent DNA cross-linking molecules.
    
    Designs molecules that form covalent bonds with DNA at hotspots.
    """
    
    def __init__(
        self,
        reactivity_dim: int = 8,
        dtype: type = jnp.float32,
    ):
        """
        Initialize cross-linker designer.
        
        Args:
            reactivity_dim: Dimension of reactivity space
            dtype: Data type
        """
        self.reactivity_dim = reactivity_dim
        self.dtype = dtype
    
    def design_crosslinker(
        self,
        molecule: MoleculeTensor,
        hotspot: Array,
    ) -> MoleculeTensor:
        """
        Design cross-linking molecule optimized for hotspot.
        
        Args:
            molecule: Base molecule tensor
            hotspot: Hotspot tensor (mutation region)
            
        Returns:
            Cross-linker molecule tensor with enhanced reactivity
        """
        # Create new molecule with enhanced reactivity
        crosslinker = MoleculeTensor(
            num_atoms=molecule.num_atoms,
            feature_dim=molecule.feature_dim,
            conformation_dim=molecule.conformation_dim,
            dtype=molecule.dtype
        )
        
        # Copy base structure
        crosslinker.tensor = molecule.tensor.copy()
        
        # Enhance reactivity features (use polarizability feature for reactivity)
        # Compute reactivity based on hotspot alignment
        hotspot_flat = hotspot.flatten()
        mol_features = molecule.get_feature_vector()
        
        # Compute reactivity score per atom
        if mol_features.ndim == 2:
            # Multiple atoms
            reactivity = jnp.array([
                jnp.dot(mol_features[i, :min(len(mol_features[i]), len(hotspot_flat))],
                       hotspot_flat[:min(len(mol_features[i]), len(hotspot_flat))])
                for i in range(molecule.num_atoms)
            ])
        else:
            # Single atom
            reactivity = jnp.array([
                jnp.dot(mol_features[:min(len(mol_features), len(hotspot_flat))],
                       hotspot_flat[:min(len(mol_features), len(hotspot_flat))])
            ])
        
        # Normalize reactivity
        if jnp.max(jnp.abs(reactivity)) > 0:
            reactivity = reactivity / (jnp.max(jnp.abs(reactivity)) + 1e-10)
        
        # Encode reactivity in molecule tensor (use polarizability feature index)
        reactivity_feature_idx = min(3, molecule.feature_dim - 1)  # Use polarizability or last feature
        
        # Add reactivity enhancement
        for atom_idx in range(molecule.num_atoms):
            for conf_idx in range(molecule.conformation_dim):
                current_value = crosslinker.tensor[atom_idx, reactivity_feature_idx, conf_idx]
                reactivity_value = float(reactivity[atom_idx] if atom_idx < len(reactivity) else 0.0)
                crosslinker.tensor = crosslinker.tensor.at[atom_idx, reactivity_feature_idx, conf_idx].set(
                    current_value + reactivity_value * 0.5  # Enhance by 50%
                )
        
        return crosslinker


class IsotopeDesigner:
    """
    Designer for radioactive isotope targeting.
    
    Predicts decay time and aligns reactivity for isotope carriers.
    """
    
    def __init__(
        self,
        rotation_operator: Optional[GenerationalOTRRotation] = None,
    ):
        """
        Initialize isotope designer.
        
        Args:
            rotation_operator: OTR rotation operator for reactivity alignment
        """
        self.rotation_operator = rotation_operator
    
    def predict_decay_time(
        self,
        gene_tensor: GeneTensor,
        delta_g: Array,
        molecule: MoleculeTensor,
    ) -> float:
        """
        Predict decay time using OTR framework.
        
        τ = f_OTR(G, ΔG, M)
        
        Args:
            gene_tensor: Gene tensor G
            delta_g: Mutation tensor ΔG
            molecule: Molecule tensor M
            
        Returns:
            Predicted decay time τ (in arbitrary units)
        """
        # Compute OTR-based decay time
        # Use binding score as proxy for decay time
        from trinity.genetics.interaction_tensors import DNAInteractionTensor
        
        interaction_tensor = DNAInteractionTensor()
        binding_score = interaction_tensor.compute_binding_score(molecule, delta_g)
        
        # Convert binding score to decay time
        # Higher binding = faster decay (more effective targeting)
        # Use inverse relationship: τ ∝ 1 / binding_score
        base_time = 100.0  # Base decay time
        decay_time = base_time / (abs(binding_score) + 1.0)
        
        return float(decay_time)
    
    def align_reactivity(
        self,
        molecule: MoleculeTensor,
        tau: float,
    ) -> MoleculeTensor:
        """
        Align reactivity based on decay time.
        
        R'_M = Ω_τ · R_M
        
        Args:
            molecule: Molecule tensor M
            tau: Decay time τ
            
        Returns:
            Molecule with aligned reactivity R'_M
        """
        # Create rotation based on decay time
        # Use tau to determine rotation angle
        angle = 2 * np.pi * (1.0 / (tau + 1.0))  # Normalize tau
        
        if self.rotation_operator is None:
            rotation = GenerationalOTRRotation(
                dimension=molecule.feature_dim,
                generation=0,
            )
        else:
            rotation = self.rotation_operator
        
        rotation.set_angle(angle)
        rotation_matrix = rotation.get_matrix()
        
        # Apply rotation to reactivity features
        # Reactivity is stored in polarizability feature (index 3)
        reactivity_feature_idx = min(3, molecule.feature_dim - 1)
        
        # Extract reactivity
        reactivity = molecule.tensor[:, reactivity_feature_idx, :].copy()
        
        # Reshape for rotation
        reactivity_flat = reactivity.flatten()
        
        # Apply rotation
        if rotation_matrix.shape[0] >= len(reactivity_flat):
            rotation_subset = rotation_matrix[:len(reactivity_flat), :len(reactivity_flat)]
            reactivity_rotated_flat = jnp.dot(rotation_subset, reactivity_flat)
        else:
            reactivity_rotated_flat = reactivity_flat
        
        # Reshape back
        reactivity_rotated = reactivity_rotated_flat.reshape(reactivity.shape)
        
        # Create new molecule with aligned reactivity
        aligned_molecule = MoleculeTensor(
            num_atoms=molecule.num_atoms,
            feature_dim=molecule.feature_dim,
            conformation_dim=molecule.conformation_dim,
            dtype=molecule.dtype
        )
        aligned_molecule.tensor = molecule.tensor.copy()
        aligned_molecule.tensor = aligned_molecule.tensor.at[:, reactivity_feature_idx, :].set(
            reactivity_rotated
        )
        
        return aligned_molecule

