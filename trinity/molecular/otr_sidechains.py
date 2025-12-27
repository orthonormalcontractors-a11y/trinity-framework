"""
OTR-based side chain generation.

Uses OTR to generate complex side chains and attach them to core structures.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.operators.otr_rotations import OTRRotation


class EsterLinkageRotation:
    """
    OTR rotation operator for ester linkage formation.
    
    Ω_linkage composes core and sidechain via ester bond.
    """
    
    def __init__(self):
        """Initialize ester linkage rotation."""
        self.angle = np.pi / 3  # ~60 degrees for ester linkage
    
    def compose(
        self,
        core: MoleculeTensor,
        sidechain: MoleculeTensor,
        attachment_position: int = -1,
    ) -> MoleculeTensor:
        """
        Compose core and sidechain via ester linkage.
        
        Args:
            core: Core molecule tensor
            sidechain: Side chain molecule tensor
            attachment_position: Position on core to attach (default: last atom)
            
        Returns:
            Combined molecule tensor
        """
        if attachment_position < 0:
            attachment_position = core.num_atoms - 1
        
        # Create combined molecule
        total_atoms = core.num_atoms + sidechain.num_atoms
        combined = SmallMoleculeTensor(num_atoms=total_atoms)
        
        # Copy structure metadata from core if it exists
        if hasattr(core, 'structure_metadata'):
            combined.structure_metadata = core.structure_metadata.copy()
            # Update bonds to include sidechain connections
            if combined.structure_metadata.get("bonds"):
                # Add bonds connecting core to sidechain
                combined.structure_metadata["bonds"].append((attachment_position, core.num_atoms))
                # Add sidechain internal bonds (offset by core.num_atoms)
                if hasattr(sidechain, 'structure_metadata') and sidechain.structure_metadata.get("bonds"):
                    for bond in sidechain.structure_metadata["bonds"]:
                        combined.structure_metadata["bonds"].append(
                            (bond[0] + core.num_atoms, bond[1] + core.num_atoms)
                        )
        
        # Copy core
        for i in range(core.num_atoms):
            combined.tensor = combined.tensor.at[i, :, 0].set(
                core.tensor[i, :, 0]
            )
        
        # Copy sidechain
        for i in range(sidechain.num_atoms):
            combined.tensor = combined.tensor.at[core.num_atoms + i, :, 0].set(
                sidechain.tensor[i, :, 0]
            )
        
        # Modify attachment position to have ester characteristics
        # Ester linkage: high H-bond acceptor capability
        combined.tensor = combined.tensor.at[
            attachment_position, combined.feature_map["hbond_acceptor"], 0
        ].set(0.8)
        
        # First atom of sidechain also modified for ester
        combined.tensor = combined.tensor.at[
            core.num_atoms, combined.feature_map["hbond_acceptor"], 0
        ].set(0.7)
        
        return combined


class OTRSideChainGenerator:
    """
    Generates complex side chains using OTR.
    """
    
    def __init__(self):
        """Initialize OTR side chain generator."""
        pass
    
    def generate_peptide_sidechain(
        self,
        length: int = 5,
    ) -> MoleculeTensor:
        """
        Generate peptide-like side chain using OTR.
        
        Args:
            length: Length of side chain
            
        Returns:
            Peptide side chain molecule tensor
        """
        sidechain = SmallMoleculeTensor(num_atoms=length)
        
        # Peptide pattern: N-C-C-O-N-C...
        for i in range(length):
            if i % 3 == 0:  # Nitrogen positions
                sidechain.tensor = sidechain.tensor.at[
                    i, sidechain.feature_map["hbond_donor"], 0
                ].set(0.8)
            elif i % 3 == 2:  # Oxygen positions
                sidechain.tensor = sidechain.tensor.at[
                    i, sidechain.feature_map["hbond_acceptor"], 0
                ].set(0.9)
            else:  # Carbon positions
                sidechain.tensor = sidechain.tensor.at[
                    i, sidechain.feature_map["polarizability"], 0
                ].set(0.3)
        
        # Apply OTR rotation for peptide conformation
        rotation = OTRRotation(dimension=sidechain.num_features)
        rotation.set_angle(np.pi / 4)
        rotation_matrix = rotation.get_matrix()
        
        # Rotate features
        for i in range(sidechain.num_atoms):
            features = sidechain.tensor[i, :, 0]
            rotated = rotation_matrix[:len(features), :len(features)] @ features
            sidechain.tensor = sidechain.tensor.at[i, :, 0].set(rotated)
        
        return sidechain
    
    def generate_aromatic_sidechain(
        self,
        num_rings: int = 1,
    ) -> MoleculeTensor:
        """
        Generate aromatic side chain using OTR.
        
        Args:
            num_rings: Number of aromatic rings
            
        Returns:
            Aromatic side chain molecule tensor
        """
        # Aromatic ring: 6 atoms per ring
        total_atoms = num_rings * 6
        sidechain = SmallMoleculeTensor(num_atoms=total_atoms)
        
        # Aromatic: high polarizability, moderate H-bond acceptor
        for i in range(total_atoms):
            sidechain.tensor = sidechain.tensor.at[
                i, sidechain.feature_map["polarizability"], 0
            ].set(0.7)
            sidechain.tensor = sidechain.tensor.at[
                i, sidechain.feature_map["aromaticity"], 0
            ].set(0.9)
        
        # Apply OTR rotation for aromatic conformation
        rotation = OTRRotation(dimension=sidechain.num_features)
        rotation.set_angle(np.pi / 3)
        rotation_matrix = rotation.get_matrix()
        
        # Rotate features
        for i in range(sidechain.num_atoms):
            features = sidechain.tensor[i, :, 0]
            rotated = rotation_matrix[:len(features), :len(features)] @ features
            sidechain.tensor = sidechain.tensor.at[i, :, 0].set(rotated)
        
        return sidechain
    
    def generate_phenyl_sidechain(self) -> MoleculeTensor:
        """
        Generate phenyl (benzene ring) side chain.
        
        Returns:
            Phenyl side chain molecule tensor
        """
        return self.generate_aromatic_sidechain(num_rings=1)
    
    def attach_via_ester(
        self,
        core: MoleculeTensor,
        sidechain: MoleculeTensor,
        attachment_position: int = -1,
    ) -> MoleculeTensor:
        """
        Attach side chain via ester linkage using OTR.
        
        Args:
            core: Core molecule tensor
            sidechain: Side chain molecule tensor
            attachment_position: Position on core to attach
            
        Returns:
            Combined molecule tensor
        """
        linkage = EsterLinkageRotation()
        return linkage.compose(core, sidechain, attachment_position)
    
    def generate_complex_sidechain(
        self,
        sidechain_type: str = "peptide",
        **kwargs,
    ) -> MoleculeTensor:
        """
        Generate complex side chain of specified type.
        
        Args:
            sidechain_type: Type of side chain (peptide, aromatic, phenyl)
            **kwargs: Additional arguments for side chain generation
            
        Returns:
            Side chain molecule tensor
        """
        if sidechain_type == "peptide":
            length = kwargs.get("length", 5)
            return self.generate_peptide_sidechain(length)
        elif sidechain_type == "aromatic":
            num_rings = kwargs.get("num_rings", 1)
            return self.generate_aromatic_sidechain(num_rings)
        elif sidechain_type == "phenyl":
            return self.generate_phenyl_sidechain()
        else:
            return self.generate_peptide_sidechain()

