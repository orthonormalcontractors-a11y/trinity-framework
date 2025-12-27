"""
QM-Enhanced Functional Groups for OTR.

Integrates quantum mechanical calculations to enhance OTR-based
functional group generation. QM supports OTR, does not overwrite it.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.molecular.otr_functional_groups import OTRFunctionalGroupAttacher, FunctionalGroupRotation
from trinity.molecular.quantum_support import (
    QMEnhancedFunctionalGroup,
    QMOTRValidator,
    MolecularOrbitalCalculator,
    FunctionalGroupTrainingData,
)


class QMOTRFunctionalGroupAttacher:
    """
    Attaches functional groups using OTR, enhanced with QM validation.
    
    OTR generates the structure, QM validates and refines features.
    """
    
    def __init__(self, use_qm_enhancement: bool = True):
        """
        Initialize QM-OTR functional group attacher.
        
        Args:
            use_qm_enhancement: Whether to use QM enhancement (default: True)
        """
        self.otr_attacher = OTRFunctionalGroupAttacher()
        self.qm_enhancer = QMEnhancedFunctionalGroup()
        self.validator = QMOTRValidator()
        self.use_qm_enhancement = use_qm_enhancement
    
    def attach_ester(
        self,
        molecule: MoleculeTensor,
        position: int,
        validate_with_qm: bool = True,
    ) -> Tuple[MoleculeTensor, Dict]:
        """
        Attach ester group using OTR, enhanced with QM.
        
        Args:
            molecule: Input molecule tensor
            position: Position to attach ester
            validate_with_qm: Whether to validate with QM
            
        Returns:
            Tuple of (enhanced molecule, QM validation results)
        """
        # Step 1: OTR generates the structure
        otr_molecule = self.otr_attacher.attach_ester(molecule, position)
        
        # Step 2: Get structure info for QM
        structure_dict = otr_molecule.get_structure_dict("scaffold")
        atoms = structure_dict["atoms"]
        bonds = structure_dict["bonds"]
        
        # Step 3: QM validates and enhances (if enabled)
        validation_results = {}
        if validate_with_qm and self.use_qm_enhancement:
            validation = self.validator.validate_functional_group(
                otr_molecule, "ester", position, atoms, bonds
            )
            enhanced_molecule = self.qm_enhancer.enhance_with_qm(
                otr_molecule, "ester", position, atoms, bonds
            )
            validation_results = validation
            return enhanced_molecule, validation_results
        
        return otr_molecule, validation_results
    
    def attach_amide(
        self,
        molecule: MoleculeTensor,
        position: int,
        validate_with_qm: bool = True,
    ) -> Tuple[MoleculeTensor, Dict]:
        """Attach amide group using OTR, enhanced with QM."""
        otr_molecule = self.otr_attacher.attach_amide(molecule, position)
        structure_dict = otr_molecule.get_structure_dict("scaffold")
        atoms = structure_dict["atoms"]
        bonds = structure_dict["bonds"]
        
        validation_results = {}
        if validate_with_qm and self.use_qm_enhancement:
            validation = self.validator.validate_functional_group(
                otr_molecule, "amide", position, atoms, bonds
            )
            enhanced_molecule = self.qm_enhancer.enhance_with_qm(
                otr_molecule, "amide", position, atoms, bonds
            )
            validation_results = validation
            return enhanced_molecule, validation_results
        
        return otr_molecule, validation_results
    
    def attach_hydroxyl(
        self,
        molecule: MoleculeTensor,
        position: int,
        validate_with_qm: bool = True,
    ) -> Tuple[MoleculeTensor, Dict]:
        """Attach hydroxyl group using OTR, enhanced with QM."""
        otr_molecule = self.otr_attacher.attach_hydroxyl(molecule, position)
        structure_dict = otr_molecule.get_structure_dict("scaffold")
        atoms = structure_dict["atoms"]
        bonds = structure_dict["bonds"]
        
        validation_results = {}
        if validate_with_qm and self.use_qm_enhancement:
            validation = self.validator.validate_functional_group(
                otr_molecule, "hydroxyl", position, atoms, bonds
            )
            enhanced_molecule = self.qm_enhancer.enhance_with_qm(
                otr_molecule, "hydroxyl", position, atoms, bonds
            )
            validation_results = validation
            return enhanced_molecule, validation_results
        
        return otr_molecule, validation_results
    
    def attach_ketone(
        self,
        molecule: MoleculeTensor,
        position: int,
        validate_with_qm: bool = True,
    ) -> Tuple[MoleculeTensor, Dict]:
        """Attach ketone group using OTR, enhanced with QM."""
        otr_molecule = self.otr_attacher.attach_ketone(molecule, position)
        structure_dict = otr_molecule.get_structure_dict("scaffold")
        atoms = structure_dict["atoms"]
        bonds = structure_dict["bonds"]
        
        validation_results = {}
        if validate_with_qm and self.use_qm_enhancement:
            validation = self.validator.validate_functional_group(
                otr_molecule, "ketone", position, atoms, bonds
            )
            enhanced_molecule = self.qm_enhancer.enhance_with_qm(
                otr_molecule, "ketone", position, atoms, bonds
            )
            validation_results = validation
            return enhanced_molecule, validation_results
        
        return otr_molecule, validation_results
    
    def attach_multiple_with_qm(
        self,
        molecule: MoleculeTensor,
        attachments: List[Tuple[str, int]],
        validate_with_qm: bool = True,
    ) -> Tuple[MoleculeTensor, List[Dict]]:
        """
        Attach multiple functional groups with QM validation.
        
        Args:
            molecule: Input molecule tensor
            attachments: List of (group_type, position) tuples
            validate_with_qm: Whether to validate with QM
            
        Returns:
            Tuple of (enhanced molecule, list of validation results)
        """
        result = molecule
        validation_results = []
        
        for group_type, position in attachments:
            if group_type == "ester":
                result, validation = self.attach_ester(result, position, validate_with_qm)
            elif group_type == "amide":
                result, validation = self.attach_amide(result, position, validate_with_qm)
            elif group_type == "hydroxyl":
                result, validation = self.attach_hydroxyl(result, position, validate_with_qm)
            elif group_type == "ketone":
                result, validation = self.attach_ketone(result, position, validate_with_qm)
            else:
                validation = {}
            
            validation_results.append(validation)
        
        return result, validation_results


class ComplexFunctionalGroupLibrary:
    """
    Library of complex functional groups with QM-validated properties.
    
    Provides training data and reference structures for OTR generation.
    """
    
    def __init__(self):
        """Initialize functional group library."""
        self.training_data_gen = FunctionalGroupTrainingData()
        self.mo_calculator = MolecularOrbitalCalculator()
        
        # Complex functional groups database
        self.complex_groups = {
            "carboxyl": {
                "atoms": ["C", "O", "O", "H"],
                "bonds": [(0, 1), (0, 2), (2, 3)],
                "qm_properties": {"homo_lumo_gap": 8.2, "homo": -10.6},
            },
            "amino": {
                "atoms": ["N", "H", "H"],
                "bonds": [(0, 1), (0, 2)],
                "qm_properties": {"homo_lumo_gap": 9.5, "homo": -9.8},
            },
            "thiol": {
                "atoms": ["S", "H"],
                "bonds": [(0, 1)],
                "qm_properties": {"homo_lumo_gap": 9.0, "homo": -10.2},
            },
            "aldehyde": {
                "atoms": ["C", "O", "H"],
                "bonds": [(0, 1), (0, 2)],
                "qm_properties": {"homo_lumo_gap": 8.3, "homo": -10.7},
            },
            "nitrile": {
                "atoms": ["C", "N"],
                "bonds": [(0, 1)],
                "qm_properties": {"homo_lumo_gap": 9.2, "homo": -11.0},
            },
        }
    
    def get_complex_group(
        self,
        group_name: str,
    ) -> Dict:
        """
        Get complex functional group data.
        
        Args:
            group_name: Name of functional group
            
        Returns:
            Dictionary with atoms, bonds, and QM properties
        """
        return self.complex_groups.get(group_name, {})
    
    def generate_training_data(
        self,
        num_samples: int = 1000,
    ) -> Dict:
        """
        Generate training dataset for functional groups.
        
        Args:
            num_samples: Number of training samples
            
        Returns:
            Training dataset
        """
        group_types = list(self.complex_groups.keys()) + ["ester", "amide", "hydroxyl", "ketone"]
        return self.training_data_gen.generate_training_dataset(
            group_types,
            num_samples_per_type=num_samples // len(group_types)
        )
    
    def validate_otr_structure(
        self,
        molecule: MoleculeTensor,
        expected_group_type: str,
    ) -> Dict:
        """
        Validate OTR-generated structure against QM reference.
        
        Args:
            molecule: OTR-generated molecule
            expected_group_type: Expected functional group type
            
        Returns:
            Validation results
        """
        reference = self.complex_groups.get(expected_group_type, {})
        if not reference:
            return {"is_valid": False, "message": "Unknown functional group type"}
        
        structure_dict = molecule.get_structure_dict("scaffold")
        atoms = structure_dict["atoms"]
        bonds = structure_dict["bonds"]
        
        # Calculate QM properties
        electronic_props = self.mo_calculator.calculate_electronic_properties(
            molecule, atoms, bonds
        )
        
        # Compare with reference
        ref_gap = reference.get("qm_properties", {}).get("homo_lumo_gap")
        actual_gap = electronic_props.get("homo_lumo_gap")
        
        if ref_gap and actual_gap:
            gap_match = abs(actual_gap - ref_gap) < 1.0
            return {
                "is_valid": gap_match,
                "gap_match": gap_match,
                "reference_gap": ref_gap,
                "actual_gap": actual_gap,
                "electronic_properties": electronic_props,
            }
        
        return {"is_valid": True, "electronic_properties": electronic_props}

