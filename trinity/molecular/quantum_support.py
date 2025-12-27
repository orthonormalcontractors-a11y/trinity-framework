"""
Quantum Mechanical Support for OTR-based Molecular Design.

Uses Molecular Orbital Theory (MOT) and quantum mechanics to validate
and enhance OTR-generated structures. QM supports OTR, does not overwrite it.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, List, Dict, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor


class MolecularOrbitalCalculator:
    """
    Calculates molecular orbitals using simplified Hückel theory.
    
    Supports OTR by providing quantum mechanical validation of OTR-generated structures.
    """
    
    def __init__(self):
        """Initialize molecular orbital calculator."""
        # Hückel parameters (simplified MO theory)
        self.huckel_params = {
            "C": {"alpha": -11.4, "beta": -2.0},  # eV
            "N": {"alpha": -14.0, "beta": -2.5},
            "O": {"alpha": -17.0, "beta": -2.0},
            "F": {"alpha": -20.0, "beta": -1.5},
            "P": {"alpha": -10.0, "beta": -1.8},
            "S": {"alpha": -12.0, "beta": -1.9},
        }
    
    def calculate_molecular_orbitals(
        self,
        molecule: MoleculeTensor,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> Dict:
        """
        Calculate molecular orbitals for OTR-generated structure.
        
        Args:
            molecule: OTR-generated molecule tensor
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Dictionary with MO energies, coefficients, HOMO, LUMO
        """
        num_atoms = len(atoms)
        if num_atoms == 0:
            return {"energies": [], "coefficients": [], "homo": None, "lumo": None}
        
        # Build Hückel matrix H
        H = np.zeros((num_atoms, num_atoms))
        
        # Diagonal: alpha values (Coulomb integrals)
        for i, atom in enumerate(atoms):
            atom_clean = atom.replace("1", "")
            alpha = self.huckel_params.get(atom_clean, {"alpha": -11.4})["alpha"]
            H[i, i] = alpha
        
        # Off-diagonal: beta values (resonance integrals) for bonds
        beta_default = -2.0
        for i, j in bonds:
            if i < num_atoms and j < num_atoms:
                atom_i = atoms[i].replace("1", "")
                atom_j = atoms[j].replace("1", "")
                beta_i = self.huckel_params.get(atom_i, {"beta": beta_default})["beta"]
                beta_j = self.huckel_params.get(atom_j, {"beta": beta_default})["beta"]
                beta = (beta_i + beta_j) / 2.0
                H[i, j] = beta
                H[j, i] = beta
        
        # Solve eigenvalue problem: H · C = E · C
        eigenvalues, eigenvectors = np.linalg.eigh(H)
        
        # Sort by energy (ascending)
        idx = np.argsort(eigenvalues)
        energies = eigenvalues[idx]
        coefficients = eigenvectors[:, idx]
        
        # Find HOMO and LUMO
        num_electrons = sum(self._count_electrons(atom) for atom in atoms)
        # HOMO is the highest occupied orbital (filled orbitals)
        homo_idx = min((num_electrons // 2) - 1, len(energies) - 1) if num_electrons > 0 else 0
        homo_idx = max(0, homo_idx)  # Ensure non-negative
        lumo_idx = min(homo_idx + 1, len(energies) - 1) if homo_idx + 1 < len(energies) else homo_idx
        
        return {
            "energies": energies,
            "coefficients": coefficients,
            "homo": energies[homo_idx] if homo_idx >= 0 else None,
            "lumo": energies[lumo_idx] if lumo_idx < len(energies) else None,
            "homo_lumo_gap": energies[lumo_idx] - energies[homo_idx] if lumo_idx < len(energies) and homo_idx >= 0 else None,
            "matrix": H,
        }
    
    def _count_electrons(self, atom: str) -> int:
        """Count valence electrons for atom."""
        atom_clean = atom.replace("1", "")
        electron_counts = {
            "C": 4, "N": 5, "O": 6, "F": 7,
            "P": 5, "S": 6, "H": 1,
        }
        return electron_counts.get(atom_clean, 4)
    
    def calculate_electronic_properties(
        self,
        molecule: MoleculeTensor,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> Dict:
        """
        Calculate electronic properties using MO theory.
        
        Args:
            molecule: OTR-generated molecule tensor
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Dictionary with electronic properties
        """
        mo_data = self.calculate_molecular_orbitals(molecule, atoms, bonds)
        
        # Calculate additional properties
        energies = mo_data["energies"]
        if len(energies) == 0:
            return {
                "homo": None,
                "lumo": None,
                "homo_lumo_gap": None,
                "ionization_potential": None,
                "electron_affinity": None,
                "reactivity_index": None,
            }
        
        homo = mo_data["homo"]
        lumo = mo_data["lumo"]
        gap = mo_data["homo_lumo_gap"]
        
        # Ionization potential ≈ -HOMO (Koopmans' theorem approximation)
        ip = -homo if homo is not None else None
        
        # Electron affinity ≈ -LUMO
        ea = -lumo if lumo is not None else None
        
        # Reactivity index (simplified)
        reactivity = 1.0 / gap if gap and gap > 0 else 0.0
        
        return {
            "homo": homo,
            "lumo": lumo,
            "homo_lumo_gap": gap,
            "ionization_potential": ip,
            "electron_affinity": ea,
            "reactivity_index": reactivity,
            "mo_energies": energies.tolist(),
        }


class QMOTRValidator:
    """
    Validates OTR-generated structures using quantum mechanics.
    
    QM supports OTR by providing validation, not replacement.
    """
    
    def __init__(self):
        """Initialize QM-OTR validator."""
        self.mo_calculator = MolecularOrbitalCalculator()
    
    def validate_functional_group(
        self,
        molecule: MoleculeTensor,
        functional_group_type: str,
        position: int,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> Dict:
        """
        Validate functional group attachment using QM.
        
        Uses MO theory to check if OTR-generated functional group
        has reasonable electronic properties.
        
        Args:
            molecule: OTR-generated molecule with functional group
            functional_group_type: Type of functional group
            position: Position of attachment
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Validation results with QM properties
        """
        # Calculate MO properties
        mo_data = self.mo_calculator.calculate_molecular_orbitals(molecule, atoms, bonds)
        electronic_props = self.mo_calculator.calculate_electronic_properties(molecule, atoms, bonds)
        
        # Expected properties for functional groups (from QM literature)
        expected_properties = self._get_expected_properties(functional_group_type)
        
        # Validate against expected properties
        validation_score = 1.0
        validation_details = {}
        
        if electronic_props["homo_lumo_gap"] is not None:
            expected_gap = expected_properties.get("homo_lumo_gap")
            if expected_gap:
                gap_diff = abs(electronic_props["homo_lumo_gap"] - expected_gap)
                validation_score *= np.exp(-gap_diff / 2.0)  # Penalize large differences
                validation_details["gap_match"] = gap_diff < 1.0
        
        # Check HOMO/LUMO energies
        if electronic_props["homo"] is not None:
            expected_homo = expected_properties.get("homo")
            if expected_homo:
                homo_diff = abs(electronic_props["homo"] - expected_homo)
                validation_details["homo_match"] = homo_diff < 1.0
        
        return {
            "is_valid": validation_score > 0.5,
            "validation_score": validation_score,
            "electronic_properties": electronic_props,
            "mo_data": mo_data,
            "validation_details": validation_details,
            "message": f"QM validation: {'PASS' if validation_score > 0.5 else 'REVIEW'}",
        }
    
    def _get_expected_properties(self, functional_group_type: str) -> Dict:
        """Get expected QM properties for functional groups."""
        # Values from quantum chemistry literature (simplified)
        properties = {
            "ester": {
                "homo_lumo_gap": 8.5,  # eV
                "homo": -10.5,
                "lumo": -2.0,
            },
            "amide": {
                "homo_lumo_gap": 9.0,
                "homo": -10.0,
                "lumo": -1.0,
            },
            "hydroxyl": {
                "homo_lumo_gap": 10.0,
                "homo": -11.0,
                "lumo": -1.0,
            },
            "ketone": {
                "homo_lumo_gap": 8.0,
                "homo": -10.8,
                "lumo": -2.8,
            },
        }
        return properties.get(functional_group_type, {})


class QMEnhancedFunctionalGroup:
    """
    Enhanced functional group with QM-validated properties.
    
    Uses QM to refine OTR-generated functional group features.
    """
    
    def __init__(self):
        """Initialize QM-enhanced functional group."""
        self.validator = QMOTRValidator()
        self.mo_calculator = MolecularOrbitalCalculator()
    
    def enhance_with_qm(
        self,
        molecule: MoleculeTensor,
        functional_group_type: str,
        position: int,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> MoleculeTensor:
        """
        Enhance OTR-generated functional group using QM.
        
        QM refines the features but does not overwrite OTR structure.
        
        Args:
            molecule: OTR-generated molecule
            functional_group_type: Type of functional group
            position: Position of attachment
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Enhanced molecule tensor (OTR structure preserved, QM-refined features)
        """
        # Validate using QM
        validation = self.validator.validate_functional_group(
            molecule, functional_group_type, position, atoms, bonds
        )
        
        # Get QM properties
        electronic_props = validation["electronic_properties"]
        
        # Refine features based on QM (but keep OTR structure)
        enhanced_molecule = SmallMoleculeTensor(num_atoms=molecule.num_atoms)
        enhanced_molecule.tensor = molecule.tensor.copy()
        
        # Copy structure metadata
        if hasattr(molecule, 'structure_metadata'):
            enhanced_molecule.structure_metadata = molecule.structure_metadata.copy()
        
        # Refine features at attachment position using QM data
        if 0 <= position < molecule.num_atoms and electronic_props.get("homo") is not None:
            # Map QM properties to OTR features
            homo = electronic_props["homo"]
            gap = electronic_props.get("homo_lumo_gap", 8.0)
            
            # Refine H-bond acceptor based on LUMO energy
            if electronic_props.get("lumo") is not None:
                lumo = electronic_props["lumo"]
                # Lower LUMO = better acceptor (normalized)
                hbond_acceptor_refined = np.clip((-lumo - 1.0) / 10.0, 0.0, 1.0)
                enhanced_molecule.tensor = enhanced_molecule.tensor.at[
                    position, enhanced_molecule.feature_map["hbond_acceptor"], 0
                ].set(float(hbond_acceptor_refined))
            
            # Refine H-bond donor based on HOMO energy
            # Higher HOMO (less negative) = better donor
            hbond_donor_refined = np.clip((-homo - 8.0) / 5.0, 0.0, 1.0)
            enhanced_molecule.tensor = enhanced_molecule.tensor.at[
                position, enhanced_molecule.feature_map["hbond_donor"], 0
            ].set(float(hbond_donor_refined))
            
            # Refine polarizability based on HOMO-LUMO gap
            # Smaller gap = more polarizable
            polarizability_refined = np.clip(1.0 - (gap / 15.0), 0.0, 1.0)
            enhanced_molecule.tensor = enhanced_molecule.tensor.at[
                position, enhanced_molecule.feature_map["polarizability"], 0
            ].set(float(polarizability_refined))
        
        return enhanced_molecule


class FunctionalGroupTrainingData:
    """
    Generates training data for functional groups using QM calculations.
    
    QM provides training data to improve OTR functional group generation.
    """
    
    def __init__(self):
        """Initialize training data generator."""
        self.mo_calculator = MolecularOrbitalCalculator()
        self.validator = QMOTRValidator()
    
    def generate_training_dataset(
        self,
        functional_group_types: List[str],
        num_samples_per_type: int = 100,
    ) -> Dict:
        """
        Generate training dataset with QM-calculated properties.
        
        Args:
            functional_group_types: List of functional group types
            num_samples_per_type: Number of samples per type
            
        Returns:
            Training dataset dictionary
        """
        dataset = {
            "functional_groups": {},
            "qm_properties": {},
            "otr_features": {},
        }
        
        for group_type in functional_group_types:
            samples = []
            qm_props_list = []
            otr_features_list = []
            
            for i in range(num_samples_per_type):
                # Generate sample molecule with functional group
                # (This would use OTR to generate, then QM to calculate)
                sample_data = self._generate_sample(group_type, i)
                samples.append(sample_data)
                qm_props_list.append(sample_data["qm_properties"])
                otr_features_list.append(sample_data["otr_features"])
            
            dataset["functional_groups"][group_type] = samples
            dataset["qm_properties"][group_type] = qm_props_list
            dataset["otr_features"][group_type] = otr_features_list
        
        return dataset
    
    def _generate_sample(
        self,
        functional_group_type: str,
        sample_idx: int,
    ) -> Dict:
        """Generate a single training sample."""
        # Create simple test molecule
        from trinity.molecular import SmallMoleculeTensor
        molecule = SmallMoleculeTensor(num_atoms=10)
        
        # Generate atoms and bonds (simplified)
        atoms = ["C"] * 8 + ["O", "C"]
        bonds = [(i, i+1) for i in range(9)]
        
        # Calculate QM properties
        mo_data = self.mo_calculator.calculate_molecular_orbitals(molecule, atoms, bonds)
        electronic_props = self.mo_calculator.calculate_electronic_properties(molecule, atoms, bonds)
        
        # Get OTR features
        features = jnp.mean(molecule.tensor, axis=2)
        
        return {
            "functional_group_type": functional_group_type,
            "qm_properties": electronic_props,
            "mo_data": {
                "energies": mo_data["energies"].tolist() if len(mo_data["energies"]) > 0 else [],
                "homo": float(mo_data["homo"]) if mo_data["homo"] is not None else None,
                "lumo": float(mo_data["lumo"]) if mo_data["lumo"] is not None else None,
            },
            "otr_features": {
                "hbond_donor": float(features[0, molecule.feature_map["hbond_donor"]]),
                "hbond_acceptor": float(features[0, molecule.feature_map["hbond_acceptor"]]),
                "charge": float(features[0, molecule.feature_map["charge"]]),
                "polarizability": float(features[0, molecule.feature_map["polarizability"]]),
            },
        }

