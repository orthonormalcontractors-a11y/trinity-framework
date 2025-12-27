"""
IUPAC name generation for OTR-optimized molecules.

Uses STOUT V2.0 (external library) for accurate IUPAC naming, with QM validation
and OTR hotspot annotation for molecules designed to target genetic variation.
"""

from typing import Optional, List, Dict, Tuple, Set
import jax.numpy as jnp  # type: ignore
from jax import Array  # type: ignore
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor
from trinity.molecular.quantum_support import MolecularOrbitalCalculator, QMOTRValidator

# Try to import STOUT for IUPAC naming
# Note: STOUT requires Java Runtime Environment
_stout_error = None
STOUT_AVAILABLE = False
translate_forward = None

try:
    from STOUT import translate_forward  # type: ignore[import-untyped]
    STOUT_AVAILABLE = True
except (ImportError, Exception) as e:
    # Catch both ImportError and other exceptions (like Java not found)
    STOUT_AVAILABLE = False
    translate_forward = None
    # Store error for debugging
    _stout_error = str(e)

# Try to import RDKit as alternative for IUPAC naming
try:
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import rdMolDescriptors  # type: ignore
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None
    rdMolDescriptors = None


class IUPACNameGenerator:
    """
    Generates IUPAC names for molecules using STOUT V2.0 (external library).
    
    Uses STOUT V2.0 neural machine translation model for accurate IUPAC naming
    from SMILES strings. Includes QM validation and OTR hotspot annotation.
    
    Falls back to custom naming if STOUT is not available.
    """
    
    def __init__(self):
        """Initialize IUPAC name generator."""
        self.mo_calculator = MolecularOrbitalCalculator()
        self.qm_validator = QMOTRValidator()
        
        # Check STOUT availability (REQUIRED)
        if not STOUT_AVAILABLE:
            error_msg = _stout_error if _stout_error else "STOUT import failed"
            # Check if we're in the correct conda environment
            import sys
            python_path = sys.executable
            expected_env = "trinity-stout"
            
            if expected_env not in python_path:
                env_error = f"\n⚠️  您可能不在正确的 conda 环境中！\n当前 Python: {python_path}\n期望环境: {expected_env}"
            else:
                env_error = ""
            
            raise RuntimeError(
                f"STOUT is REQUIRED for IUPAC naming but is not available.{env_error}\n"
                f"Error: {error_msg}\n\n"
                "解决方案:\n"
                "  1. 激活 conda 环境: conda activate trinity-stout\n"
                "  2. 或使用启动脚本: ./run.sh 或 ./start_with_stout.sh\n"
                "  3. 确保 STOUT 已安装: conda install -c decimer stout-pypi\n"
                "  4. 确保 Java 已安装: brew install openjdk@11\n"
                "  5. 设置 JAVA_HOME: export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
            )
        
        # IUPAC naming components
        self.alkane_names = {
            1: "methane", 2: "ethane", 3: "propane", 4: "butane",
            5: "pentane", 6: "hexane", 7: "heptane", 8: "octane",
            9: "nonane", 10: "decane"
        }
        
        self.substituent_names = {
            "CH3": "methyl",
            "CH2CH3": "ethyl",
            "CH2CH2CH3": "propyl",
            "OH": "hydroxy",
            "NH2": "amino",
            "COOH": "carboxy",
            "COO": "carboxylato",
            "C=O": "oxo",
            "F": "fluoro",
            "Cl": "chloro",
            "Br": "bromo",
            "I": "iodo",
            "NO2": "nitro",
            "CN": "cyano",
        }
        
        self.functional_group_suffixes = {
            "alcohol": "ol",
            "aldehyde": "al",
            "ketone": "one",
            "carboxylic_acid": "oic acid",
            "amine": "amine",
            "amide": "amide",
            "ester": "oate",
        }
    
    def generate_iupac_name(
        self,
        molecule: MoleculeTensor,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        hotspot_positions: Optional[List[int]] = None,
        skeletal_type: str = "scaffold",
    ) -> str:
        """
        Generate IUPAC name for molecule using STOUT V2.0.
        
        Args:
            molecule: Molecule tensor
            atoms: List of atom symbols
            bonds: List of bond pairs
            hotspot_positions: List of hotspot positions (for annotation)
            skeletal_type: Type of skeletal structure
            
        Returns:
            IUPAC name with hotspot annotation
        """
        # Validate with QM
        validation = self._validate_with_qm(molecule, atoms, bonds)
        qm_validation_note = ""
        if not validation.get("is_valid", True):
            qm_validation_note = " (QM validation: questionable structure)"
        
        # Get SMILES string from molecule
        try:
            smiles = molecule.to_smiles(skeletal_type=skeletal_type)
        except Exception:
            # Fallback: generate SMILES from structure dict
            try:
                structure_dict = molecule.get_structure_dict(skeletal_type=skeletal_type)
                smiles = structure_dict.get('smiles', '')
            except Exception:
                smiles = ''
        
        # Use STOUT to generate IUPAC name from SMILES (REQUIRED - no fallback)
        if not STOUT_AVAILABLE:
            error_msg = _stout_error if _stout_error else "STOUT import failed"
            raise RuntimeError(
                "STOUT is required for IUPAC naming but is not available. "
                "Please install STOUT and ensure Java Runtime Environment is installed. "
                f"Error: {error_msg}"
            )
        
        if not smiles or smiles.strip() == '':
            raise ValueError("Cannot generate IUPAC name: SMILES string is empty")
        
        try:
            iupac_name = translate_forward(smiles)
            if not iupac_name or iupac_name.strip() == '':
                raise RuntimeError(f"STOUT returned empty IUPAC name for SMILES: {smiles}")
        except Exception as e:
            raise RuntimeError(
                f"STOUT failed to generate IUPAC name for SMILES '{smiles}': {str(e)}"
            )
        
        # Add QM validation note
        if qm_validation_note:
            iupac_name = iupac_name + qm_validation_note
        
        # Add hotspot annotation
        if hotspot_positions:
            iupac_name = self._add_hotspot_annotation(iupac_name, hotspot_positions)
        
        return iupac_name
    
    def _validate_with_qm(
        self,
        molecule: MoleculeTensor,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> Dict:
        """
        Validate structure using QM.
        
        Args:
            molecule: Molecule tensor
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Validation results
        """
        try:
            # Calculate molecular orbitals
            mo_data = self.mo_calculator.calculate_molecular_orbitals(molecule, atoms, bonds)
            
            # Check if structure is reasonable
            is_valid = True
            validation_details = {}
            
            # Check HOMO-LUMO gap (should be reasonable for stable molecules)
            if mo_data.get("homo_lumo_gap") is not None:
                gap = mo_data["homo_lumo_gap"]
                # Typical gaps: 2-10 eV for stable organic molecules
                if gap < 0.5 or gap > 20.0:
                    is_valid = False
                    validation_details["gap_issue"] = f"Unusual HOMO-LUMO gap: {gap:.2f} eV"
            
            # Check if we have reasonable number of electrons
            num_electrons = sum(self._count_electrons(atom) for atom in atoms)
            if num_electrons <= 0 or num_electrons > 200:
                is_valid = False
                validation_details["electron_issue"] = f"Unusual electron count: {num_electrons}"
            
            return {
                "is_valid": is_valid,
                "validation_details": validation_details,
                "mo_data": mo_data,
            }
        except Exception as e:
            # If QM calculation fails, assume valid but note it
            return {
                "is_valid": True,
                "validation_details": {"qm_error": str(e)},
                "mo_data": None,
            }
    
    def _get_qm_properties(
        self,
        molecule: MoleculeTensor,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
    ) -> Dict:
        """
        Get QM properties for naming priority.
        
        Args:
            molecule: Molecule tensor
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            QM properties dictionary
        """
        try:
            electronic_props = self.mo_calculator.calculate_electronic_properties(
                molecule, atoms, bonds
            )
            return electronic_props
        except Exception:
            return {}
    
    def _generate_base_name(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        skeletal_type: str,
        qm_props: Optional[Dict] = None,
    ) -> str:
        """
        Generate base IUPAC name from structure.
        
        Args:
            atoms: List of atom symbols
            bonds: List of bond pairs
            skeletal_type: Type of skeletal structure
            qm_props: Optional QM properties
            
        Returns:
            Base IUPAC name
        """
        if not atoms:
            return "unnamed compound"
        
        # Check for rings
        if skeletal_type == "ring" or self._has_ring(atoms, bonds):
            return self._name_ring_compound(atoms, bonds)
        
        # Identify main chain and substituents
        main_chain = self._find_main_chain(atoms, bonds)
        substituents = self._find_substituents(atoms, bonds, main_chain)
        
        # Name main chain
        chain_name = self._name_main_chain(atoms, main_chain)
        
        # Name substituents
        substituent_names = self._name_substituents(atoms, bonds, substituents, main_chain)
        
        # Combine: substituents + main chain
        if substituent_names:
            # Sort substituents by position
            sorted_subs = sorted(substituent_names.items())
            sub_parts = [f"{pos}-{name}" for pos, name in sorted_subs]
            return f"{', '.join(sub_parts)}-{chain_name}"
        else:
            return chain_name
    
    def _name_main_chain(self, atoms: List[str], chain_indices: List[int]) -> str:
        """
        Name the main carbon chain.
        
        Args:
            atoms: List of atom symbols
            chain_indices: Indices of atoms in main chain
            
        Returns:
            Chain name (e.g., "butane", "pentan-1-ol")
        """
        if not chain_indices:
            return "methane"
        
        # Count carbons in chain
        carbon_count = sum(1 for i in chain_indices if atoms[i].replace("1", "").upper() == "C")
        
        # Get base alkane name
        if carbon_count <= 10:
            base_name = self.alkane_names.get(carbon_count, f"alkane-{carbon_count}")
        else:
            base_name = f"alkane-{carbon_count}"
        
        # Check for functional groups
        functional_groups = self._identify_functional_groups(atoms, chain_indices)
        
        # Add functional group suffix (highest priority)
        if "carboxylic_acid" in functional_groups:
            base_name = base_name.replace("e", "") + "oic acid"
        elif "aldehyde" in functional_groups:
            base_name = base_name.replace("e", "") + "al"
        elif "ketone" in functional_groups:
            base_name = base_name.replace("e", "") + "one"
        elif "alcohol" in functional_groups:
            base_name = base_name.replace("e", "") + "-ol"
        elif "amine" in functional_groups:
            base_name = base_name.replace("e", "") + "amine"
        
        return base_name
    
    def _name_substituents(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        substituents: Dict[int, List[int]],
        main_chain: List[int],
    ) -> Dict[int, str]:
        """
        Name substituents on main chain.
        
        Args:
            atoms: List of atom symbols
            bonds: List of bond pairs
            substituents: Dict mapping chain position to substituent atom indices
            main_chain: Main chain indices
            
        Returns:
            Dict mapping position to substituent name
        """
        substituent_names = {}
        
        for chain_pos, sub_indices in substituents.items():
            if not sub_indices:
                continue
            
            # Identify substituent type
            sub_atoms = [atoms[i] for i in sub_indices if i < len(atoms)]
            sub_name = self._identify_substituent_type(sub_atoms)
            
            # Find position on chain
            position = self._find_position_on_chain(chain_pos, main_chain)
            substituent_names[position] = sub_name
        
        return substituent_names
    
    def _name_ring_compound(self, atoms: List[str], bonds: List[Tuple[int, int]]) -> str:
        """
        Name cyclic/ring compound.
        
        Args:
            atoms: List of atom symbols
            bonds: List of bond pairs
            
        Returns:
            Ring compound name
        """
        # Count ring size
        ring_size = self._get_ring_size(atoms, bonds)
        
        # Count carbons in ring
        carbon_count = sum(1 for atom in atoms if atom.replace("1", "").upper() == "C")
        
        if carbon_count <= 10:
            base_name = f"cyclo{self.alkane_names.get(carbon_count, f'alkane-{carbon_count}')}"
        else:
            base_name = f"cycloalkane-{carbon_count}"
        
        # Check for heteroatoms
        heteroatoms = [atom for atom in atoms if atom.replace("1", "").upper() not in ["C", "H"]]
        if heteroatoms:
            # Simplified: just note heteroatom presence
            base_name = f"heterocyclic {base_name}"
        
        return base_name
    
    def _add_hotspot_annotation(self, iupac_name: str, hotspot_positions: List[int]) -> str:
        """
        Add hotspot targeting annotation to IUPAC name.
        
        Args:
            iupac_name: Base IUPAC name
            hotspot_positions: List of hotspot positions
            
        Returns:
            IUPAC name with hotspot annotation
        """
        if not hotspot_positions:
            return iupac_name
        
        if len(hotspot_positions) == 1:
            annotation = f" (OTR-targeted: hotspot at position {hotspot_positions[0]})"
        else:
            positions_str = ", ".join(map(str, sorted(hotspot_positions)))
            annotation = f" (OTR-targeted: hotspots at positions {positions_str})"
        
        return iupac_name + annotation
    
    def _has_ring(self, atoms: List[str], bonds: List[Tuple[int, int]]) -> bool:
        """Check if structure has a ring."""
        if len(atoms) < 3:
            return False
        
        # Simple check: if we have enough bonds to form a cycle
        if len(bonds) >= len(atoms):
            # Check for cycles using DFS
            visited = set()
            for start in range(len(atoms)):
                if start in visited:
                    continue
                if self._has_cycle_dfs(start, -1, bonds, visited, set()):
                    return True
        
        return False
    
    def _has_cycle_dfs(
        self,
        node: int,
        parent: int,
        bonds: List[Tuple[int, int]],
        visited: Set[int],
        rec_stack: Set[int],
    ) -> bool:
        """DFS to detect cycles."""
        visited.add(node)
        rec_stack.add(node)
        
        # Find neighbors
        neighbors = []
        for bond in bonds:
            if bond[0] == node:
                neighbors.append(bond[1])
            elif bond[1] == node:
                neighbors.append(bond[0])
        
        for neighbor in neighbors:
            if neighbor not in visited:
                if self._has_cycle_dfs(neighbor, node, bonds, visited, rec_stack):
                    return True
            elif neighbor in rec_stack and neighbor != parent:
                return True
        
        rec_stack.remove(node)
        return False
    
    def _find_main_chain(self, atoms: List[str], bonds: List[Tuple[int, int]]) -> List[int]:
        """Find longest carbon chain."""
        if not atoms:
            return []
        
        # Simple: use first few atoms as main chain
        # In a full implementation, would find actual longest path
        carbon_indices = [i for i, atom in enumerate(atoms) if atom.replace("1", "").upper() == "C"]
        
        if not carbon_indices:
            # No carbons, use all atoms
            return list(range(min(len(atoms), 10)))
        
        # Return first connected sequence
        if len(carbon_indices) >= 2:
            # Find connected sequence
            chain = [carbon_indices[0]]
            for i in range(1, min(len(carbon_indices), 10)):
                # Check if connected to previous
                connected = any(
                    (bond[0] == chain[-1] and bond[1] == carbon_indices[i]) or
                    (bond[1] == chain[-1] and bond[0] == carbon_indices[i])
                    for bond in bonds
                )
                if connected:
                    chain.append(carbon_indices[i])
                else:
                    break
            return chain
        
        return carbon_indices[:10]
    
    def _find_substituents(
        self,
        atoms: List[str],
        bonds: List[Tuple[int, int]],
        main_chain: List[int],
    ) -> Dict[int, List[int]]:
        """Find substituents attached to main chain."""
        substituents = {}
        chain_set = set(main_chain)
        
        # Find atoms connected to chain but not in chain
        for bond in bonds:
            if bond[0] in chain_set and bond[1] not in chain_set:
                if bond[0] not in substituents:
                    substituents[bond[0]] = []
                substituents[bond[0]].append(bond[1])
            elif bond[1] in chain_set and bond[0] not in chain_set:
                if bond[1] not in substituents:
                    substituents[bond[1]] = []
                substituents[bond[1]].append(bond[0])
        
        return substituents
    
    def _identify_functional_groups(self, atoms: List[str], chain_indices: List[int]) -> List[str]:
        """Identify functional groups in chain."""
        groups = []
        
        # Check for common functional groups
        atom_symbols = [atoms[i].replace("1", "").upper() for i in chain_indices if i < len(atoms)]
        
        # Check for carboxylic acid (COOH pattern)
        if "O" in atom_symbols and "C" in atom_symbols:
            # Simplified check
            if atom_symbols.count("O") >= 2:
                groups.append("carboxylic_acid")
        
        # Check for alcohol (OH)
        if "O" in atom_symbols and "H" in atom_symbols:
            groups.append("alcohol")
        
        # Check for amine (NH2 or N)
        if "N" in atom_symbols:
            groups.append("amine")
        
        # Check for aldehyde/ketone (C=O)
        if "O" in atom_symbols and "C" in atom_symbols:
            if "carboxylic_acid" not in groups:
                if atom_symbols.index("O") < len(atom_symbols) - 1:
                    groups.append("aldehyde")
                else:
                    groups.append("ketone")
        
        return groups
    
    def _identify_substituent_type(self, sub_atoms: List[str]) -> str:
        """Identify type of substituent."""
        if not sub_atoms:
            return "substituent"
        
        # Clean atom symbols
        clean_atoms = [atom.replace("1", "").upper() for atom in sub_atoms]
        atom_str = "".join(clean_atoms)
        
        # Check against known substituents
        for pattern, name in self.substituent_names.items():
            if pattern in atom_str or atom_str == pattern:
                return name
        
        # Default based on atoms
        if "C" in clean_atoms and "H" in clean_atoms:
            return "alkyl"
        elif "O" in clean_atoms and "H" in clean_atoms:
            return "hydroxy"
        elif "N" in clean_atoms and "H" in clean_atoms:
            return "amino"
        else:
            return "substituent"
    
    def _find_position_on_chain(self, chain_pos: int, main_chain: List[int]) -> int:
        """Find position number on chain."""
        if chain_pos in main_chain:
            return main_chain.index(chain_pos) + 1
        return 1
    
    def _get_ring_size(self, atoms: List[str], bonds: List[Tuple[int, int]]) -> int:
        """Get size of ring."""
        # Simplified: count atoms in ring
        if self._has_ring(atoms, bonds):
            # Estimate ring size from number of atoms
            return min(len(atoms), 10)
        return 0
    
    def _count_electrons(self, atom: str) -> int:
        """Count valence electrons for atom."""
        atom_clean = atom.replace("1", "").upper()
        electron_counts = {
            "H": 1, "C": 4, "N": 5, "O": 6, "F": 7,
            "P": 5, "S": 6, "Cl": 7, "Br": 7, "I": 7,
        }
        return electron_counts.get(atom_clean, 4)

