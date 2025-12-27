"""
Molecule tensor representation for genetics module.

M ∈ ℝ^(N_atoms × F × C) where:
- N_atoms: number of atoms
- F: chemical features (H-bond donors, acceptors, charge, polarizability)
- C: conformations/3D coordinates
"""

from typing import Optional
import jax.numpy as jnp  # type: ignore
from jax import Array  # type: ignore
import numpy as np


class MoleculeTensor:
    """
    Molecule tensor representation.
    
    M ∈ ℝ^(N_atoms × F × C)
    """
    
    def __init__(
        self,
        num_atoms: int,
        feature_dim: int = 8,
        conformation_dim: int = 3,
        dtype: type = jnp.float32,
    ):
        """
        Initialize molecule tensor.
        
        Args:
            num_atoms: Number of atoms (N_atoms)
            feature_dim: Chemical features dimension (F)
            conformation_dim: Conformation dimension (C, typically 3 for 3D coordinates)
            dtype: Data type
        """
        self.num_atoms = num_atoms
        self.feature_dim = feature_dim
        self.conformation_dim = conformation_dim
        self.dtype = dtype
        
        # Initialize tensor: (N_atoms, F, C)
        self.tensor = jnp.zeros(
            (num_atoms, feature_dim, conformation_dim),
            dtype=dtype
        )
    
    def from_smiles(self, smiles: str) -> "MoleculeTensor":
        """
        Initialize from SMILES string (optional, simplified).
        
        Args:
            smiles: SMILES string
            
        Returns:
            MoleculeTensor instance
        """
        # Simplified implementation - would use RDKit in full version
        # For now, estimate number of atoms from SMILES length
        estimated_atoms = max(len(smiles) // 2, 5)
        
        # Create new tensor with estimated size
        molecule = MoleculeTensor(
            num_atoms=estimated_atoms,
            feature_dim=self.feature_dim,
            conformation_dim=self.conformation_dim,
            dtype=self.dtype
        )
        
        # Initialize with random features (placeholder)
        np.random.seed(hash(smiles) % 2**32)
        molecule.tensor = jnp.array(
            np.random.randn(estimated_atoms, self.feature_dim, self.conformation_dim),
            dtype=self.dtype
        )
        
        return molecule
    
    def get_feature_vector(self, atom_index: Optional[int] = None) -> Array:
        """
        Extract chemical features.
        
        Args:
            atom_index: Specific atom index (None = all atoms)
            
        Returns:
            Feature vector (F,) or (N_atoms, F)
        """
        if atom_index is not None:
            return self.tensor[atom_index, :, 0]  # Use first conformation
        else:
            return self.tensor[:, :, 0]  # All atoms, first conformation
    
    def get_conformation(self, conformation_index: int = 0) -> Array:
        """
        Get 3D coordinates for a conformation.
        
        Args:
            conformation_index: Conformation index
            
        Returns:
            Coordinates (N_atoms, 3) or (N_atoms, C) if C > 3
        """
        if self.conformation_dim >= 3:
            return self.tensor[:, :3, conformation_index]
        else:
            return self.tensor[:, :, conformation_index]
    
    def rotate(self, rotation_matrix: Array) -> "MoleculeTensor":
        """
        Apply rotation to molecule tensor.
        
        Args:
            rotation_matrix: Rotation matrix
            
        Returns:
            Rotated MoleculeTensor
        """
        # Reshape for rotation: (N_atoms, F, C) -> (N_atoms * C, F)
        original_shape = self.tensor.shape
        tensor_reshaped = self.tensor.reshape(-1, self.feature_dim)
        
        # Apply rotation
        rotated_reshaped = jnp.dot(tensor_reshaped, rotation_matrix.T)
        
        # Reshape back
        rotated_tensor = rotated_reshaped.reshape(original_shape)
        
        # Create new molecule tensor
        rotated_molecule = MoleculeTensor(
            num_atoms=self.num_atoms,
            feature_dim=self.feature_dim,
            conformation_dim=self.conformation_dim,
            dtype=self.dtype
        )
        rotated_molecule.tensor = rotated_tensor
        
        return rotated_molecule
    
    def norm(self, ord: int = 2) -> float:
        """Calculate tensor norm."""
        return float(jnp.linalg.norm(self.tensor.flatten(), ord=ord))
    
    def to_smiles(self, skeletal_type: str = "scaffold") -> str:
        """
        Convert molecule tensor to SMILES string.
        
        Args:
            skeletal_type: Type of skeletal structure (for compatibility)
            
        Returns:
            SMILES string
        """
        try:
            # Try to use molecular module's SMILESGenerator if available
            from trinity.molecular.structure_generation import SMILESGenerator
            from trinity.molecular.molecule_tensors import MoleculeTensor as MolecularMoleculeTensor
            
            generator = SMILESGenerator()
            # Convert to molecular module's MoleculeTensor format
            mol_tensor = MolecularMoleculeTensor(
                num_atoms=self.num_atoms,
                num_features=self.feature_dim,
                num_conformations=self.conformation_dim,
            )
            mol_tensor.tensor = self.tensor
            smiles = generator.generate_smiles(mol_tensor, skeletal_type)
            # Ensure we return a non-empty string
            if smiles and smiles.strip():
                return smiles
        except (ImportError, AttributeError, Exception) as e:
            # Fallback: generate simple SMILES based on number of atoms
            pass
        
        # Fallback: generate simple SMILES based on number of atoms
        # Create a simple chain: C-C-C-...
        if self.num_atoms == 0:
            return "C"  # Return at least one carbon for valid SMILES
        elif self.num_atoms == 1:
            return "C"
        else:
            # Simple chain: CC...C (at least 2 carbons for valid SMILES)
            # Limit to reasonable size to avoid extremely long SMILES
            num_carbons = min(max(1, self.num_atoms), 50)
            return "C" * num_carbons
    
    def get_structure_dict(self, skeletal_type: str = "scaffold") -> dict:
        """
        Get structure dictionary with atoms and bonds.
        
        Args:
            skeletal_type: Type of structure (for compatibility)
            
        Returns:
            Dictionary with atoms, bonds, SMILES, etc.
        """
        try:
            # Try to use molecular module's structure generation if available
            from trinity.molecular.structure_generation import SMILESGenerator
            from trinity.molecular.molecule_tensors import MoleculeTensor as MolecularMoleculeTensor
            
            generator = SMILESGenerator()
            mol_tensor = MolecularMoleculeTensor(
                num_atoms=self.num_atoms,
                num_features=self.feature_dim,
                num_conformations=self.conformation_dim,
            )
            mol_tensor.tensor = self.tensor
            structure_dict = generator.generate_structure_dict(mol_tensor, skeletal_type)
            # Ensure SMILES is not empty
            if not structure_dict.get('smiles') or not structure_dict['smiles'].strip():
                structure_dict['smiles'] = self.to_smiles(skeletal_type)
            return structure_dict
        except (ImportError, AttributeError, Exception) as e:
            # Fallback: create minimal structure dict
            pass
        
        # Fallback: create minimal structure dict
        # Ensure at least 1 atom for valid structure
        num_atoms = max(1, self.num_atoms)
        atoms = ['C'] * num_atoms
        bonds = [(i, i+1) for i in range(num_atoms - 1)] if num_atoms > 1 else []
        smiles = self.to_smiles(skeletal_type)
        
        # Ensure SMILES is never empty
        if not smiles or not smiles.strip():
            smiles = 'C' * max(1, num_atoms)
        
        return {
            'atoms': atoms,
            'bonds': bonds,
            'smiles': smiles,
            'num_atoms': num_atoms,
            'num_bonds': len(bonds),
            'skeletal_type': skeletal_type,
        }
    
    def __repr__(self) -> str:
        return f"MoleculeTensor(shape={self.tensor.shape}, norm={self.norm():.4f})"

