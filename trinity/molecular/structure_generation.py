"""
Molecular structure generation from tensor representations.

Converts molecule tensors to SMILES strings and molecular structures.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor

# Import OTR-based generators for complex structures
try:
    from trinity.molecular.otr_structure_generation import OTRRingGenerator
    from trinity.molecular.otr_functional_groups import OTRFunctionalGroupAttacher
    from trinity.molecular.otr_sidechains import OTRSideChainGenerator
    OTR_AVAILABLE = True
except ImportError:
    OTR_AVAILABLE = False


class FeatureToAtomMapper:
    """
    Maps tensor features to atomic properties and molecular fragments.
    """
    
    def __init__(self):
        """Initialize feature mapper."""
        # Atom type mapping based on features
        self.atom_types = {
            "C": {"hbond_donor": 0.0, "hbond_acceptor": 0.0, "charge": 0.0, "polarizability": 0.2},
            "N": {"hbond_donor": 0.8, "hbond_acceptor": 0.3, "charge": 0.3, "polarizability": 0.3},
            "O": {"hbond_donor": 0.6, "hbond_acceptor": 0.9, "charge": -0.2, "polarizability": 0.2},
            "F": {"hbond_donor": 0.0, "hbond_acceptor": 0.7, "charge": -0.1, "polarizability": 0.1},
            "P": {"hbond_donor": 0.4, "hbond_acceptor": 0.5, "charge": 0.2, "polarizability": 0.4},
            "S": {"hbond_donor": 0.3, "hbond_acceptor": 0.4, "charge": 0.1, "polarizability": 0.3},
        }
        
        # Fragment mapping - more diverse structures
        self.fragments = {
            "minimal_binder": ["N", "C", "O", "C", "N", "C", "O"],  # Peptide-like with branches
            "scaffold": ["C", "C", "C", "C", "C", "N", "C", "O"],  # Scaffold with heteroatoms
            "chain": ["C", "N", "C", "O", "C", "N", "C", "O", "C"],  # Alternating heteroatoms
            "ring": ["C1", "C", "C", "N", "C", "C1"],  # Heterocyclic
        }
        
        # Branching patterns for more complex structures
        self.branching_patterns = {
            "minimal_binder": [(2, 4), (4, 6)],  # Branches at positions 2 and 4
            "scaffold": [(1, 5), (3, 7)],  # Branches for scaffold
            "chain": [],  # Linear chain, no branches
            "ring": [],  # Ring, no branches
        }
    
    def map_features_to_atom(
        self,
        hbond_donor: float,
        hbond_acceptor: float,
        charge: float,
        polarizability: float,
    ) -> str:
        """
        Map features to atom type.
        
        Args:
            hbond_donor: H-bond donor capability
            hbond_acceptor: H-bond acceptor capability
            charge: Atomic charge
            polarizability: Polarizability value
            
        Returns:
            Atom type symbol
        """
        # Score each atom type
        scores = {}
        for atom, features in self.atom_types.items():
            score = 0.0
            score += 1.0 - abs(features["hbond_donor"] - hbond_donor)
            score += 1.0 - abs(features["hbond_acceptor"] - hbond_acceptor)
            score += 1.0 - abs(features["charge"] - charge)
            score += 1.0 - abs(features["polarizability"] - polarizability)
            scores[atom] = score
        
        # Return best match
        return max(scores.items(), key=lambda x: x[1])[0]
    
    def get_fragment(self, skeletal_type: str) -> List[str]:
        """Get base fragment for skeletal type."""
        return self.fragments.get(skeletal_type, self.fragments["scaffold"])


class StructureBuilder:
    """
    Builds molecular structures from feature tensors.
    """
    
    def __init__(self):
        """Initialize structure builder."""
        self.mapper = FeatureToAtomMapper()
    
    def build_from_features(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
    ) -> List[str]:
        """
        Build atom list from molecule features.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of skeletal structure
            
        Returns:
            List of atom symbols
        """
        # Get base fragment
        base_fragment = self.mapper.get_fragment(skeletal_type)
        
        # Get features for each atom
        features = jnp.mean(molecule.tensor, axis=2)  # (N_atoms, F)
        
        atoms = []
        for i in range(molecule.num_atoms):
            if i < len(base_fragment):
                # Use base fragment atom type
                atom = base_fragment[i]
            else:
                # Map features to atom type
                hbond_donor = float(features[i, molecule.feature_map["hbond_donor"]])
                hbond_acceptor = float(features[i, molecule.feature_map["hbond_acceptor"]])
                charge = float(features[i, molecule.feature_map["charge"]])
                polarizability = float(features[i, molecule.feature_map["polarizability"]])
                
                atom = self.mapper.map_features_to_atom(
                    hbond_donor, hbond_acceptor, charge, polarizability
                )
            
            atoms.append(atom)
        
        return atoms
    
    def determine_connectivity(
        self,
        atoms: List[str],
        skeletal_type: str,
    ) -> List[Tuple[int, int]]:
        """
        Determine atom connectivity (bonds) with branching.
        
        Args:
            atoms: List of atom symbols
            skeletal_type: Type of structure
            
        Returns:
            List of (atom1_idx, atom2_idx) bond pairs
        """
        bonds = []
        mapper = FeatureToAtomMapper()
        
        # Get branching pattern
        branches = mapper.branching_patterns.get(skeletal_type, [])
        
        if skeletal_type == "chain":
            # Linear chain: connect consecutive atoms
            for i in range(len(atoms) - 1):
                bonds.append((i, i + 1))
        elif skeletal_type == "ring":
            # Ring: connect in cycle
            for i in range(len(atoms)):
                bonds.append((i, (i + 1) % len(atoms)))
        else:
            # Default: connect consecutive atoms with optional branches
            for i in range(len(atoms) - 1):
                bonds.append((i, i + 1))
            
            # Add branches for more complex structures
            for branch_start, branch_end in branches:
                if branch_start < len(atoms) and branch_end < len(atoms):
                    bonds.append((branch_start, branch_end))
        
        # Remove duplicates and ensure valid bonds
        bonds = list(set(bonds))
        bonds = [(min(i, j), max(i, j)) for i, j in bonds if i != j and i < len(atoms) and j < len(atoms)]
        
        return bonds


class SMILESGenerator:
    """
    Generates SMILES strings from molecule tensors.
    """
    
    def __init__(self):
        """Initialize SMILES generator."""
        self.builder = StructureBuilder()
    
    def generate_smiles(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
    ) -> str:
        """
        Generate SMILES string from molecule tensor.
        
        Uses structure metadata if available (from OTR ring generation),
        otherwise falls back to feature-based generation.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of skeletal structure
            
        Returns:
            SMILES string
        """
        # Check if molecule has structure metadata (from OTR generation)
        if hasattr(molecule, 'structure_metadata') and molecule.structure_metadata.get("has_rings", False):
            # Use stored ring structure
            return self._generate_smiles_from_metadata(molecule)
        
        # Fallback: Build atom list from features
        atoms = self.builder.build_from_features(molecule, skeletal_type)
        
        # Determine connectivity
        bonds = self.builder.determine_connectivity(atoms, skeletal_type)
        
        # Generate SMILES
        if skeletal_type == "ring" and len(atoms) >= 6:
            # Cyclic structure: C1CCCCC1
            smiles = self._generate_ring_smiles(atoms)
        elif skeletal_type == "chain":
            # Linear chain: CCC...
            smiles = self._generate_chain_smiles(atoms, bonds)
        else:
            # Default: linear chain
            smiles = self._generate_chain_smiles(atoms, bonds)
        
        return smiles
    
    def _generate_smiles_from_metadata(self, molecule: MoleculeTensor) -> str:
        """
        Generate SMILES from stored structure metadata.
        
        Args:
            molecule: Molecule tensor with structure metadata
            
        Returns:
            SMILES string
        """
        metadata = molecule.structure_metadata
        ring_sizes = metadata.get("ring_sizes", [])
        ring_atoms = metadata.get("ring_atoms", [])
        bonds = metadata.get("bonds", [])
        
        # Build atom list
        atoms = self.builder.build_from_features(molecule, metadata.get("skeletal_type", "scaffold"))
        
        if not ring_sizes:
            # No rings, generate linear chain
            return self._generate_chain_smiles(atoms, bonds)
        
        # For single ring, use simple ring notation
        if len(ring_sizes) == 1:
            ring_size = ring_sizes[0]
            if ring_size <= len(atoms):
                return self._generate_single_ring_smiles(atoms[:ring_size], ring_size)
        
        # For fused rings, generate more complex SMILES
        # Start with first ring
        if ring_atoms and len(ring_atoms[0]) > 0:
            first_ring = ring_atoms[0]
            ring_size = ring_sizes[0] if ring_sizes else len(first_ring)
            
            # Generate first ring: C1CCCCC1
            smiles_parts = []
            for i, atom_idx in enumerate(first_ring):
                if atom_idx < len(atoms):
                    atom_clean = atoms[atom_idx].replace("1", "")
                    if i == 0:
                        smiles_parts.append(f"{atom_clean}1")
                    elif i == len(first_ring) - 1:
                        smiles_parts.append(f"{atom_clean}1")
                    else:
                        smiles_parts.append(atom_clean)
            
            # Add additional atoms/rings
            all_ring_atoms_set = set()
            for ring_list in ring_atoms:
                all_ring_atoms_set.update(ring_list)
            
            # Add non-ring atoms
            for i, atom in enumerate(atoms):
                if i not in all_ring_atoms_set:
                    atom_clean = atom.replace("1", "")
                    smiles_parts.append(atom_clean)
            
            return "".join(smiles_parts)
        
        # Fallback: use bonds to generate SMILES
        return self._generate_chain_smiles(atoms, bonds)
    
    def _generate_single_ring_smiles(self, atoms: List[str], ring_size: int) -> str:
        """Generate SMILES for a single ring."""
        if ring_size < 3:
            return "".join([a.replace("1", "") for a in atoms])
        
        ring_parts = []
        for i, atom in enumerate(atoms[:ring_size]):
            atom_clean = atom.replace("1", "")
            if i == 0:
                ring_parts.append(f"{atom_clean}1")
            elif i == ring_size - 1:
                ring_parts.append(f"{atom_clean}1")
            else:
                ring_parts.append(atom_clean)
        
        return "".join(ring_parts)
    
    def _generate_chain_smiles(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> str:
        """Generate SMILES for linear chain."""
        # Simple linear chain
        smiles_parts = []
        for i, atom in enumerate(atoms):
            # Remove numbers for non-ring atoms
            atom_clean = atom.replace("1", "")
            smiles_parts.append(atom_clean)
            
            # Add bond notation if not last atom
            if i < len(atoms) - 1:
                # Check if bonded
                if any((i, i+1) == bond or (i+1, i) == bond for bond in bonds):
                    smiles_parts.append("")  # Single bond (implicit)
        
        return "".join(smiles_parts)
    
    def _generate_ring_smiles(self, atoms: List[str]) -> str:
        """Generate SMILES for ring structure."""
        if len(atoms) < 3:
            return self._generate_chain_smiles(atoms, [])
        
        # Create ring: C1CCCCC1
        ring_atoms = []
        for i, atom in enumerate(atoms[:6]):  # Limit to 6 for ring
            atom_clean = atom.replace("1", "")
            if i == 0:
                ring_atoms.append(f"{atom_clean}1")
            elif i == len(atoms[:6]) - 1:
                ring_atoms.append(f"{atom_clean}1")
            else:
                ring_atoms.append(atom_clean)
        
        return "".join(ring_atoms)
    
    def generate_structure_dict(
        self,
        molecule: MoleculeTensor,
        skeletal_type: str = "scaffold",
    ) -> Dict:
        """
        Generate structure dictionary with atoms and bonds.
        
        Uses structure metadata if available (from OTR ring generation),
        otherwise falls back to feature-based generation.
        
        Args:
            molecule: Molecule tensor
            skeletal_type: Type of structure
            
        Returns:
            Dictionary with atoms, bonds, and coordinates
        """
        # Check if molecule has structure metadata (from OTR generation)
        if hasattr(molecule, 'structure_metadata') and molecule.structure_metadata.get("bonds"):
            # Use stored structure
            atoms = self.builder.build_from_features(molecule, skeletal_type)
            bonds = molecule.structure_metadata["bonds"]
            smiles = self.generate_smiles(molecule, skeletal_type)
        else:
            # Fallback: generate from features
            atoms = self.builder.build_from_features(molecule, skeletal_type)
            bonds = self.builder.determine_connectivity(atoms, skeletal_type)
            smiles = self.generate_smiles(molecule, skeletal_type)
        
        return {
            "atoms": atoms,
            "bonds": bonds,
            "smiles": smiles,
            "num_atoms": len(atoms),
            "num_bonds": len(bonds),
        }

