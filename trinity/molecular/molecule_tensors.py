"""
Molecular tensor representation.

Represents therapeutic molecules as high-dimensional tensors.
M ∈ ℝ^(N_atoms × F × C) where:
- N_atoms: number of atoms
- F: chemical features (H-bond donors, acceptors, charge, polarizability)
- C: conformations/3D coordinates
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, Dict, List, Tuple
import numpy as np


class MoleculeTensor:
    """
    Base molecule tensor representation.
    
    M ∈ ℝ^(N_atoms × F × C)
    """
    
    def __init__(
        self,
        num_atoms: int,
        num_features: int = 8,
        num_conformations: int = 1,
        dtype: type = jnp.float32,
    ):
        """
        Initialize molecule tensor.
        
        Args:
            num_atoms: Number of atoms (N_atoms)
            num_features: Number of chemical features (F)
            num_conformations: Number of conformations (C)
            dtype: Data type
        """
        self.num_atoms = num_atoms
        self.num_features = num_features
        self.num_conformations = num_conformations
        self.dtype = dtype
        
        # Initialize tensor: (N_atoms, F, C)
        self.tensor = jnp.zeros(
            (num_atoms, num_features, num_conformations),
            dtype=dtype
        )
        
        # Feature mapping
        self.feature_map = {
            "hbond_donor": 0,
            "hbond_acceptor": 1,
            "charge": 2,
            "polarizability": 3,
            "hydrophobicity": 4,
            "aromaticity": 5,
            "electronegativity": 6,
            "van_der_waals_radius": 7,
        }
        
        # Structure metadata (for preserving ring/connectivity information)
        self.structure_metadata = {
            "ring_sizes": [],  # List of ring sizes
            "ring_atoms": [],  # List of atom indices in each ring
            "bonds": [],  # Explicit bond list
            "skeletal_type": "scaffold",  # Type of structure
            "has_rings": False,  # Whether molecule has rings
        }
    
    def encode_features(
        self,
        hbond_donors: Optional[Array] = None,
        hbond_acceptors: Optional[Array] = None,
        charge: Optional[Array] = None,
        polarizability: Optional[Array] = None,
        hydrophobicity: Optional[Array] = None,
        aromaticity: Optional[Array] = None,
        electronegativity: Optional[Array] = None,
        van_der_waals_radius: Optional[Array] = None,
    ):
        """
        Encode chemical features into tensor.
        
        Args:
            hbond_donors: H-bond donor capability per atom
            hbond_acceptors: H-bond acceptor capability per atom
            charge: Atomic charge
            polarizability: Polarizability values
            hydrophobicity: Hydrophobicity values
            aromaticity: Aromaticity values
            electronegativity: Electronegativity values
            van_der_waals_radius: Van der Waals radius
        """
        if hbond_donors is not None:
            self.tensor = self.tensor.at[:, self.feature_map["hbond_donor"], :].set(
                hbond_donors[:, None] if hbond_donors.ndim == 1 else hbond_donors
            )
        
        if hbond_acceptors is not None:
            self.tensor = self.tensor.at[:, self.feature_map["hbond_acceptor"], :].set(
                hbond_acceptors[:, None] if hbond_acceptors.ndim == 1 else hbond_acceptors
            )
        
        if charge is not None:
            self.tensor = self.tensor.at[:, self.feature_map["charge"], :].set(
                charge[:, None] if charge.ndim == 1 else charge
            )
        
        if polarizability is not None:
            self.tensor = self.tensor.at[:, self.feature_map["polarizability"], :].set(
                polarizability[:, None] if polarizability.ndim == 1 else polarizability
            )
        
        if hydrophobicity is not None:
            self.tensor = self.tensor.at[:, self.feature_map["hydrophobicity"], :].set(
                hydrophobicity[:, None] if hydrophobicity.ndim == 1 else hydrophobicity
            )
        
        if aromaticity is not None:
            self.tensor = self.tensor.at[:, self.feature_map["aromaticity"], :].set(
                aromaticity[:, None] if aromaticity.ndim == 1 else aromaticity
            )
        
        if electronegativity is not None:
            self.tensor = self.tensor.at[:, self.feature_map["electronegativity"], :].set(
                electronegativity[:, None] if electronegativity.ndim == 1 else electronegativity
            )
        
        if van_der_waals_radius is not None:
            self.tensor = self.tensor.at[:, self.feature_map["van_der_waals_radius"], :].set(
                van_der_waals_radius[:, None] if van_der_waals_radius.ndim == 1 else van_der_waals_radius
            )
    
    def set_coordinates(
        self,
        coordinates: Array,
        conformation_index: int = 0,
    ):
        """
        Set 3D coordinates for a conformation.
        
        Args:
            coordinates: 3D coordinates (N_atoms, 3)
            conformation_index: Conformation index
        """
        # Store coordinates in last feature dimensions if available
        if self.num_features >= 3:
            self.tensor = self.tensor.at[:, -3:, conformation_index].set(coordinates)
    
    def get_coordinates(self, conformation_index: int = 0) -> Array:
        """Get 3D coordinates for a conformation."""
        if self.num_features >= 3:
            return self.tensor[:, -3:, conformation_index]
        return None
    
    def get_feature(self, feature_name: str, conformation_index: int = 0) -> Array:
        """Get specific feature values."""
        if feature_name in self.feature_map:
            return self.tensor[:, self.feature_map[feature_name], conformation_index]
        return None
    
    def encode_reactivity(self, reactivity: Array):
        """
        Encode reactivity tensor for cross-linking or decay.
        
        Args:
            reactivity: Reactivity values per atom
        """
        # Store in polarizability feature (or add new feature)
        if reactivity.ndim == 1:
            reactivity = reactivity[:, None, None]  # Broadcast to (N_atoms, 1, 1)
        self.tensor = self.tensor.at[:, self.feature_map["polarizability"], :].set(
            reactivity[:, 0, :] if reactivity.shape[1] == 1 else reactivity
        )
    
    def to_smiles(self, skeletal_type: str = "scaffold") -> str:
        """
        Convert molecule tensor to SMILES string.
        
        Args:
            skeletal_type: Type of skeletal structure
            
        Returns:
            SMILES string
        """
        from trinity.molecular.structure_generation import SMILESGenerator
        generator = SMILESGenerator()
        return generator.generate_smiles(self, skeletal_type)
    
    def get_structure_dict(self, skeletal_type: str = "scaffold") -> Dict:
        """
        Get structure dictionary with atoms and bonds.
        
        Args:
            skeletal_type: Type of structure
            
        Returns:
            Dictionary with atoms, bonds, SMILES, etc.
        """
        from trinity.molecular.structure_generation import SMILESGenerator
        generator = SMILESGenerator()
        return generator.generate_structure_dict(self, skeletal_type)
    
    def norm(self, ord: int = 2) -> float:
        """Calculate tensor norm."""
        return float(jnp.linalg.norm(self.tensor.flatten(), ord=ord))
    
    def __repr__(self) -> str:
        return f"MoleculeTensor(shape={self.tensor.shape}, norm={self.norm():.4f})"


class SmallMoleculeTensor(MoleculeTensor):
    """
    Small molecule tensor representation.
    
    Optimized for small organic molecules.
    """
    
    def __init__(
        self,
        num_atoms: int,
        num_conformations: int = 10,
    ):
        """
        Initialize small molecule tensor.
        
        Args:
            num_atoms: Number of atoms
            num_conformations: Number of conformations (default: 10)
        """
        super().__init__(
            num_atoms=num_atoms,
            num_features=8,
            num_conformations=num_conformations,
        )
    
    def from_smiles(
        self,
        smiles: str,
        generate_conformations: bool = True,
    ):
        """
        Initialize from SMILES string.
        
        Args:
            smiles: SMILES string
            generate_conformations: Generate multiple conformations
        """
        # Placeholder - would use RDKit or similar
        # For now, initialize with random features
        np.random.seed(hash(smiles) % 2**32)
        
        num_atoms = len(smiles)  # Simplified
        self.tensor = jnp.array(
            np.random.randn(num_atoms, self.num_features, self.num_conformations)
        )


class PeptideTensor(MoleculeTensor):
    """
    Peptide/protein tensor representation.
    
    Optimized for peptides and small proteins.
    """
    
    def __init__(
        self,
        num_residues: int,
        num_conformations: int = 5,
    ):
        """
        Initialize peptide tensor.
        
        Args:
            num_residues: Number of amino acid residues
            num_conformations: Number of conformations
        """
        # Estimate atoms per residue (~10)
        num_atoms = num_residues * 10
        
        super().__init__(
            num_atoms=num_atoms,
            num_features=8,
            num_conformations=num_conformations,
        )
        
        self.num_residues = num_residues
    
    def from_sequence(
        self,
        sequence: str,
    ):
        """
        Initialize from amino acid sequence.
        
        Args:
            sequence: Amino acid sequence
        """
        self.num_residues = len(sequence)
        # Initialize features based on amino acid properties
        # Placeholder implementation
        np.random.seed(hash(sequence) % 2**32)
        self.tensor = jnp.array(
            np.random.randn(self.num_atoms, self.num_features, self.num_conformations)
        )


class IsotopeCarrierTensor(MoleculeTensor):
    """
    Radioactive isotope carrier tensor.
    
    Represents molecules designed to carry radioactive isotopes.
    """
    
    def __init__(
        self,
        num_atoms: int,
        isotope_type: str = "I-131",
        num_conformations: int = 1,
    ):
        """
        Initialize isotope carrier tensor.
        
        Args:
            num_atoms: Number of atoms
            isotope_type: Type of isotope (e.g., "I-131", "Y-90")
            num_conformations: Number of conformations
        """
        super().__init__(
            num_atoms=num_atoms,
            num_features=8,
            num_conformations=num_conformations,
        )
        
        self.isotope_type = isotope_type
        self.half_life = self._get_half_life(isotope_type)
    
    def _get_half_life(self, isotope_type: str) -> float:
        """Get half-life in hours."""
        half_lives = {
            "I-131": 192.0,  # hours
            "Y-90": 64.0,
            "Lu-177": 159.0,
            "Tc-99m": 6.0,
        }
        return half_lives.get(isotope_type, 100.0)
    
    def get_decay_rate(self) -> float:
        """Get decay rate (lambda = ln(2) / half_life)."""
        import math
        return math.log(2) / self.half_life
    
    def encode_reactivity(
        self,
        reactivity: Array,
    ):
        """
        Encode reactivity tensor for cross-linking or decay.
        
        Args:
            reactivity: Reactivity values per atom
        """
        # Store in polarizability feature (or add new feature)
        self.tensor = self.tensor.at[:, self.feature_map["polarizability"], :].set(
            reactivity[:, None] if reactivity.ndim == 1 else reactivity
        )

