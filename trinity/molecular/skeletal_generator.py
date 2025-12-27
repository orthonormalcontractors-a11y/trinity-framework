"""
Skeletal molecule generator using OTR mathematics.

Generates basic molecular scaffolds that target specific DNA regions
using OTR projections and rotations.
"""

import jax.numpy as jnp
from jax import Array
from typing import List, Dict, Optional, Tuple
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, SmallMoleculeTensor
from trinity.molecular.mutation_hotspots import MutationHotspotDetector, TargetRegionSelector
from trinity.genetics.gene_tensors import GeneTensor
from trinity.operators.otr_rotations import OTRRotation


class SkeletalMoleculeGenerator:
    """
    Generates skeletal molecular scaffolds optimized for DNA targeting.
    
    Uses OTR mathematics to design minimal binding units that counteract
    specific DNA regions.
    """
    
    def __init__(
        self,
        hotspot_detector: Optional[MutationHotspotDetector] = None,
    ):
        """
        Initialize skeletal molecule generator.
        
        Args:
            hotspot_detector: Hotspot detector for identifying target regions
        """
        if hotspot_detector is None:
            hotspot_detector = MutationHotspotDetector()
        
        self.hotspot_detector = hotspot_detector
        self.target_selector = TargetRegionSelector(hotspot_detector)
    
    def generate_skeletal_molecule(
        self,
        target_dna: GeneTensor,
        target_region: Optional[Dict] = None,
        skeletal_type: str = "minimal_binder",
        num_atoms: Optional[int] = None,
    ) -> SmallMoleculeTensor:
        """
        Generate skeletal molecule targeting specific DNA region.
        
        Args:
            target_dna: Target DNA gene tensor
            target_region: Specific region to target (None = auto-detect)
            skeletal_type: Type of skeletal molecule
                - "minimal_binder": Minimal binding unit
                - "scaffold": Basic molecular scaffold
                - "chain": Linear chain structure
                - "ring": Ring structure
            num_atoms: Number of atoms (None = auto-determine)
            
        Returns:
            Skeletal molecule tensor optimized for target region
        """
        # Identify target region if not provided
        if target_region is None:
            targets = self.target_selector.select_targets(target_dna, top_k=1)
            if targets:
                target_region = targets[0]
            else:
                # Default: use first locus
                delta_g = self.hotspot_detector.detect(target_dna)
                target_region = {
                    "locus_index": 0,
                    "delta_g": delta_g[:, 0, ...] if len(delta_g.shape) > 2 else delta_g[:, 0],
                }
        
        # Get target mutation tensor
        delta_g_target = target_region.get("delta_g", None)
        if delta_g_target is None:
            delta_g = self.hotspot_detector.detect(target_dna)
            locus_idx = target_region.get("locus_index", 0)
            delta_g_target = delta_g[:, locus_idx, ...] if len(delta_g.shape) > 2 else delta_g[:, locus_idx]
        
        # Determine optimal number of atoms based on target
        if num_atoms is None:
            num_atoms = self._determine_optimal_size(delta_g_target, skeletal_type)
        
        # Generate skeletal structure
        molecule = self._generate_skeletal_structure(
            skeletal_type=skeletal_type,
            num_atoms=num_atoms,
            target_delta_g=delta_g_target,
        )
        
        # Optimize features using OTR
        molecule = self._optimize_with_otr(molecule, delta_g_target, target_dna)
        
        return molecule
    
    def _determine_optimal_size(
        self,
        delta_g_target: Array,
        skeletal_type: str,
    ) -> int:
        """
        Determine optimal number of atoms for skeletal molecule.
        
        Args:
            delta_g_target: Target mutation tensor
            skeletal_type: Type of skeletal structure
            
        Returns:
            Optimal number of atoms
        """
        # Base size on target complexity
        target_norm = float(jnp.linalg.norm(delta_g_target.flatten()))
        
        # Scale based on skeletal type
        base_sizes = {
            "minimal_binder": 5,
            "scaffold": 10,
            "chain": 8,
            "ring": 6,
        }
        
        base_size = base_sizes.get(skeletal_type, 8)
        
        # Scale with target complexity
        complexity_factor = min(2.0, max(0.5, target_norm / 10.0))
        optimal_size = int(base_size * complexity_factor)
        
        return max(3, min(optimal_size, 20))  # Clamp between 3 and 20
    
    def _generate_skeletal_structure(
        self,
        skeletal_type: str,
        num_atoms: int,
        target_delta_g: Array,
    ) -> SmallMoleculeTensor:
        """
        Generate basic skeletal structure.
        
        Args:
            skeletal_type: Type of structure
            num_atoms: Number of atoms
            target_delta_g: Target mutation tensor
            
        Returns:
            Skeletal molecule tensor
        """
        molecule = SmallMoleculeTensor(num_atoms=num_atoms, num_conformations=1)
        
        if skeletal_type == "minimal_binder":
            # Minimal binding unit: optimize for H-bonding
            molecule = self._create_minimal_binder(molecule, target_delta_g)
        elif skeletal_type == "scaffold":
            # Basic scaffold: balanced features
            molecule = self._create_scaffold(molecule, target_delta_g)
        elif skeletal_type == "chain":
            # Linear chain: sequential connectivity
            molecule = self._create_chain(molecule, target_delta_g)
        elif skeletal_type == "ring":
            # Ring structure: cyclic connectivity
            molecule = self._create_ring(molecule, target_delta_g)
        else:
            # Default: scaffold
            molecule = self._create_scaffold(molecule, target_delta_g)
        
        return molecule
    
    def _create_minimal_binder(
        self,
        molecule: SmallMoleculeTensor,
        target_delta_g: Array,
    ) -> SmallMoleculeTensor:
        """Create minimal binding unit optimized for H-bonding."""
        # High H-bond donor/acceptor capability
        hbond_donors = jnp.ones(molecule.num_atoms) * 0.8
        hbond_acceptors = jnp.ones(molecule.num_atoms) * 0.7
        
        # Moderate charge for electrostatic interaction
        charge = jnp.linspace(-0.3, 0.3, molecule.num_atoms)
        
        # High polarizability for DNA interaction
        polarizability = jnp.ones(molecule.num_atoms) * 0.6
        
        molecule.encode_features(
            hbond_donors=hbond_donors,
            hbond_acceptors=hbond_acceptors,
            charge=charge,
            polarizability=polarizability,
        )
        
        return molecule
    
    def _create_scaffold(
        self,
        molecule: SmallMoleculeTensor,
        target_delta_g: Array,
    ) -> SmallMoleculeTensor:
        """Create basic molecular scaffold."""
        # Balanced features
        hbond_donors = jnp.ones(molecule.num_atoms) * 0.5
        hbond_acceptors = jnp.ones(molecule.num_atoms) * 0.5
        charge = jnp.zeros(molecule.num_atoms)
        polarizability = jnp.ones(molecule.num_atoms) * 0.4
        
        molecule.encode_features(
            hbond_donors=hbond_donors,
            hbond_acceptors=hbond_acceptors,
            charge=charge,
            polarizability=polarizability,
        )
        
        return molecule
    
    def _create_chain(
        self,
        molecule: SmallMoleculeTensor,
        target_delta_g: Array,
    ) -> SmallMoleculeTensor:
        """Create linear chain structure."""
        # Alternating features along chain
        hbond_donors = jnp.array([0.7 if i % 2 == 0 else 0.3 for i in range(molecule.num_atoms)])
        hbond_acceptors = jnp.array([0.3 if i % 2 == 0 else 0.7 for i in range(molecule.num_atoms)])
        charge = jnp.linspace(-0.2, 0.2, molecule.num_atoms)
        polarizability = jnp.ones(molecule.num_atoms) * 0.5
        
        molecule.encode_features(
            hbond_donors=hbond_donors,
            hbond_acceptors=hbond_acceptors,
            charge=charge,
            polarizability=polarizability,
        )
        
        return molecule
    
    def _create_ring(
        self,
        molecule: SmallMoleculeTensor,
        target_delta_g: Array,
    ) -> SmallMoleculeTensor:
        """Create ring structure."""
        # Uniform features for ring
        hbond_donors = jnp.ones(molecule.num_atoms) * 0.6
        hbond_acceptors = jnp.ones(molecule.num_atoms) * 0.6
        charge = jnp.zeros(molecule.num_atoms)
        polarizability = jnp.ones(molecule.num_atoms) * 0.7  # Higher for aromatic-like
        
        molecule.encode_features(
            hbond_donors=hbond_donors,
            hbond_acceptors=hbond_acceptors,
            charge=charge,
            polarizability=polarizability,
        )
        
        return molecule
    
    def _optimize_with_otr(
        self,
        molecule: SmallMoleculeTensor,
        target_delta_g: Array,
        target_dna: GeneTensor,
    ) -> SmallMoleculeTensor:
        """
        Optimize skeletal molecule using OTR mathematics.
        
        Uses OTR rotations to align molecule features with target DNA region.
        
        Args:
            molecule: Initial skeletal molecule
            target_delta_g: Target mutation tensor
            target_dna: Target DNA gene tensor
            
        Returns:
            Optimized skeletal molecule
        """
        # Compute OTR rotation to align molecule with target
        # Ω_M such that M' = Ω_M · M maximizes binding to ΔG
        
        # Get molecule features
        M_features = jnp.mean(molecule.tensor, axis=2).flatten()  # (N_atoms * F,)
        delta_g_flat = target_delta_g.flatten()
        
        # Compute optimal rotation angle using OTR projection
        # Find rotation that maximizes alignment
        
        # Create rotation operator
        rotation_dim = min(len(M_features), len(delta_g_flat), 64)
        rotation = OTRRotation(dimension=rotation_dim)
        
        # Optimize rotation angle
        best_angle = 0.0
        best_alignment = 0.0
        
        # Try different rotation angles
        for angle in jnp.linspace(0, 2 * jnp.pi, 20):
            rotation.set_angle(angle)
            rotation_matrix = rotation.get_matrix()
            
            # Rotate molecule features
            M_rotated = rotation_matrix[:len(M_features), :min(rotation_dim, len(M_features))] @ M_features[:min(rotation_dim, len(M_features))]
            
            # Compute alignment with target
            alignment = jnp.dot(M_rotated[:min(len(M_rotated), len(delta_g_flat))], 
                               delta_g_flat[:min(len(M_rotated), len(delta_g_flat))])
            
            if float(alignment) > best_alignment:
                best_alignment = float(alignment)
                best_angle = float(angle)
        
        # Apply best rotation
        rotation.set_angle(best_angle)
        rotation_matrix = rotation.get_matrix()
        
        # Rotate molecule tensor along feature dimension
        # M shape: (N_atoms, F, C)
        original_shape = molecule.tensor.shape
        
        # Reshape to (N_atoms * C, F) for rotation along features
        M_reshaped = molecule.tensor.reshape(-1, molecule.num_features)  # (N_atoms * C, F)
        
        # Apply rotation to features
        rot_dim = min(rotation_matrix.shape[0], M_reshaped.shape[1], molecule.num_features)
        if rot_dim > 0:
            # Rotate features: M' = M @ R^T (rotate feature space)
            M_rotated_features = M_reshaped[:, :rot_dim] @ rotation_matrix[:rot_dim, :rot_dim].T
            
            # Pad or truncate to original feature dimension
            if M_rotated_features.shape[1] < molecule.num_features:
                padding = jnp.zeros((M_rotated_features.shape[0], molecule.num_features - M_rotated_features.shape[1]))
                M_rotated_features = jnp.concatenate([M_rotated_features, padding], axis=1)
            elif M_rotated_features.shape[1] > molecule.num_features:
                M_rotated_features = M_rotated_features[:, :molecule.num_features]
            
            # Reshape back to original shape
            molecule.tensor = M_rotated_features.reshape(original_shape)
        
        return molecule
    
    def generate_counteraction_molecule(
        self,
        target_dna: GeneTensor,
        target_sequence: Optional[str] = None,
        counteraction_type: str = "neutralize",
    ) -> Dict:
        """
        Generate skeletal molecule that counteracts specific DNA region.
        
        Args:
            target_dna: Target DNA gene tensor
            target_sequence: Specific sequence to target (None = use OTR hotspots)
            counteraction_type: Type of counteraction
                - "neutralize": Neutralize harmful sequences
                - "bind": Bind to prevent mutations
                - "repair": Repair damaged regions
                - "inhibit": Inhibit specific functions
            
        Returns:
            Dictionary with counteraction molecule and properties
        """
        # Identify target region using OTR
        if target_sequence is None:
            # Use OTR to find mutation hotspots
            targets = self.target_selector.select_targets(target_dna, top_k=1)
            if targets:
                target_region = targets[0]
            else:
                # Fallback: use first region
                delta_g = self.hotspot_detector.detect(target_dna)
                target_region = {
                    "locus_index": 0,
                    "delta_g": delta_g[:, 0, ...] if len(delta_g.shape) > 2 else delta_g[:, 0],
                }
        else:
            # Find sequence in DNA
            locus_idx = self._find_sequence_in_dna(target_dna, target_sequence)
            delta_g = self.hotspot_detector.detect(target_dna)
            target_region = {
                "locus_index": locus_idx,
                "delta_g": delta_g[:, locus_idx, ...] if len(delta_g.shape) > 2 else delta_g[:, locus_idx],
            }
        
        # Generate skeletal molecule based on counteraction type
        skeletal_type_map = {
            "neutralize": "minimal_binder",
            "bind": "scaffold",
            "repair": "chain",
            "inhibit": "ring",
        }
        
        skeletal_type = skeletal_type_map.get(counteraction_type, "scaffold")
        
        molecule = self.generate_skeletal_molecule(
            target_dna=target_dna,
            target_region=target_region,
            skeletal_type=skeletal_type,
        )
        
        # Calculate counteraction effectiveness
        delta_g_target = target_region["delta_g"]
        from trinity.molecular.interaction_tensors import BindingScoreCalculator
        binding_calc = BindingScoreCalculator()
        binding_score = binding_calc.calculate_score(molecule, delta_g_target)
        
        return {
            "molecule": molecule,
            "target_region": target_region,
            "counteraction_type": counteraction_type,
            "binding_score": binding_score,
            "effectiveness": float(binding_score ** 2),  # Squared for effectiveness metric
        }
    
    def _find_sequence_in_dna(
        self,
        gene_tensor: GeneTensor,
        sequence: str,
    ) -> int:
        """
        Find sequence location in DNA.
        
        Args:
            gene_tensor: Gene tensor
            sequence: Sequence to find
            
        Returns:
            Locus index where sequence starts
        """
        if hasattr(gene_tensor, 'sequence') and gene_tensor.sequence:
            try:
                idx = gene_tensor.sequence.upper().find(sequence.upper())
                return max(0, idx) if idx >= 0 else 0
            except:
                pass
        
        # Fallback: return middle of gene
        return gene_tensor.length // 2


class SkeletalDesignPipeline:
    """
    Complete pipeline for generating skeletal counteraction molecules.
    
    Integrates OTR mathematics with skeletal molecule generation.
    """
    
    def __init__(self):
        """Initialize skeletal design pipeline."""
        self.generator = SkeletalMoleculeGenerator()
    
    def design_counteraction(
        self,
        target_dna: GeneTensor,
        target_sequence: Optional[str] = None,
        counteraction_type: str = "neutralize",
        num_variants: int = 5,
    ) -> List[Dict]:
        """
        Design multiple skeletal counteraction molecules.
        
        Args:
            target_dna: Target DNA gene tensor
            target_sequence: Specific sequence to target
            counteraction_type: Type of counteraction
            num_variants: Number of molecule variants to generate
            
        Returns:
            List of counteraction molecule designs
        """
        designs = []
        
        for i in range(num_variants):
            # Generate variant with different sizes
            variant_generator = SkeletalMoleculeGenerator()
            
            # Vary target region slightly for diversity
            if target_sequence is None:
                targets = variant_generator.target_selector.select_targets(
                    target_dna, top_k=num_variants
                )
                if i < len(targets):
                    target_region = targets[i]
                else:
                    target_region = targets[0] if targets else None
            else:
                target_region = None
            
            design = variant_generator.generate_counteraction_molecule(
                target_dna=target_dna,
                target_sequence=target_sequence,
                counteraction_type=counteraction_type,
            )
            
            designs.append(design)
        
        # Sort by effectiveness
        designs.sort(key=lambda x: x["effectiveness"], reverse=True)
        
        return designs

