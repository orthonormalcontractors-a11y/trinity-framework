"""
OTR-based functional group attachment.

Uses OTR rotations to attach functional groups to molecular scaffolds.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.operators.otr_rotations import OTRRotation


class FunctionalGroupRotation:
    """
    OTR rotation operator for functional group attachment.
    
    Ω_attachment rotates molecule to optimal position for functional group.
    """
    
    def __init__(self, group_type: str, position: int):
        """
        Initialize functional group rotation.
        
        Args:
            group_type: Type of functional group (ester, amide, hydroxyl, ketone)
            position: Position to attach functional group
        """
        self.group_type = group_type
        self.position = position
        
        # Rotation angle depends on functional group type
        self.angle = self._get_rotation_angle()
    
    def _get_rotation_angle(self) -> float:
        """Get rotation angle for functional group type."""
        angles = {
            "ester": np.pi / 3,  # ~60 degrees
            "amide": np.pi / 4,   # ~45 degrees
            "hydroxyl": np.pi / 6,  # ~30 degrees
            "ketone": np.pi / 2,  # ~90 degrees
        }
        return angles.get(self.group_type, np.pi / 4)
    
    def apply(self, molecule: MoleculeTensor) -> MoleculeTensor:
        """
        Apply functional group rotation.
        
        Args:
            molecule: Input molecule tensor
            
        Returns:
            Molecule tensor with functional group features
        """
        # Create rotation operator
        rotation = OTRRotation(dimension=molecule.num_features)
        rotation.set_angle(self.angle)
        rotation_matrix = rotation.get_matrix()
        
        # Modify features at attachment position
        modified_molecule = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        modified_molecule.tensor = molecule.tensor.copy()
        
        # Copy structure metadata if it exists
        if hasattr(molecule, 'structure_metadata'):
            modified_molecule.structure_metadata = molecule.structure_metadata.copy()
        
        # Apply rotation to features at attachment position
        if 0 <= self.position < molecule.num_atoms:
            features = molecule.tensor[self.position, :, 0]
            rotated_features = rotation_matrix[:len(features), :len(features)] @ features
            
            # Set functional group-specific features
            if self.group_type == "ester":
                # Ester: high H-bond acceptor, moderate charge
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["hbond_acceptor"], 0
                ].set(0.8)
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["charge"], 0
                ].set(-0.2)
            elif self.group_type == "amide":
                # Amide: H-bond donor and acceptor
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["hbond_donor"], 0
                ].set(0.7)
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["hbond_acceptor"], 0
                ].set(0.6)
            elif self.group_type == "hydroxyl":
                # Hydroxyl: H-bond donor
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["hbond_donor"], 0
                ].set(0.9)
            elif self.group_type == "ketone":
                # Ketone: H-bond acceptor, polarizability
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["hbond_acceptor"], 0
                ].set(0.7)
                modified_molecule.tensor = modified_molecule.tensor.at[
                    self.position, modified_molecule.feature_map["polarizability"], 0
                ].set(0.5)
        
        return modified_molecule


class OTRFunctionalGroupAttacher:
    """
    Uses OTR rotations to attach functional groups.
    
    M_modified = Ω_attachment · M
    """
    
    def __init__(self):
        """Initialize OTR functional group attacher."""
        pass
    
    def attach_ester(
        self,
        molecule: MoleculeTensor,
        position: int,
    ) -> MoleculeTensor:
        """
        Attach ester group via OTR rotation.
        
        Args:
            molecule: Input molecule tensor
            position: Position to attach ester
            
        Returns:
            Molecule tensor with ester group
        """
        rotation = FunctionalGroupRotation("ester", position)
        return rotation.apply(molecule)
    
    def attach_amide(
        self,
        molecule: MoleculeTensor,
        position: int,
    ) -> MoleculeTensor:
        """
        Attach amide group via OTR rotation.
        
        Args:
            molecule: Input molecule tensor
            position: Position to attach amide
            
        Returns:
            Molecule tensor with amide group
        """
        rotation = FunctionalGroupRotation("amide", position)
        return rotation.apply(molecule)
    
    def attach_hydroxyl(
        self,
        molecule: MoleculeTensor,
        position: int,
    ) -> MoleculeTensor:
        """
        Attach hydroxyl group via OTR rotation.
        
        Args:
            molecule: Input molecule tensor
            position: Position to attach hydroxyl
            
        Returns:
            Molecule tensor with hydroxyl group
        """
        rotation = FunctionalGroupRotation("hydroxyl", position)
        return rotation.apply(molecule)
    
    def attach_ketone(
        self,
        molecule: MoleculeTensor,
        position: int,
    ) -> MoleculeTensor:
        """
        Attach ketone group via OTR rotation.
        
        Args:
            molecule: Input molecule tensor
            position: Position to attach ketone
            
        Returns:
            Molecule tensor with ketone group
        """
        rotation = FunctionalGroupRotation("ketone", position)
        return rotation.apply(molecule)
    
    def attach_multiple(
        self,
        molecule: MoleculeTensor,
        attachments: List[Tuple[str, int]],
    ) -> MoleculeTensor:
        """
        Attach multiple functional groups.
        
        Args:
            molecule: Input molecule tensor
            attachments: List of (group_type, position) tuples
            
        Returns:
            Molecule tensor with multiple functional groups
        """
        result = molecule
        for group_type, position in attachments:
            if group_type == "ester":
                result = self.attach_ester(result, position)
            elif group_type == "amide":
                result = self.attach_amide(result, position)
            elif group_type == "hydroxyl":
                result = self.attach_hydroxyl(result, position)
            elif group_type == "ketone":
                result = self.attach_ketone(result, position)
        
        return result

