"""
Therapeutic strategies: cross-linking and isotope carriers.

Designs molecules for covalent DNA binding and radioactive decay targeting.
"""

import jax.numpy as jnp
from jax import Array
from typing import Optional, Dict, List
import numpy as np

from trinity.molecular.molecule_tensors import MoleculeTensor, IsotopeCarrierTensor, SmallMoleculeTensor
from trinity.molecular.interaction_tensors import BindingScoreCalculator
from trinity.molecular.molecular_design import MolecularDesigner
from trinity.molecular.temporal_optimization import TimingOptimizer


class CrossLinkerDesigner:
    """
    Designs cross-linking molecules for covalent DNA binding.
    
    Cross-linkers covalently bind DNA hotspots to prevent replication.
    """
    
    def __init__(
        self,
        molecular_designer: Optional[MolecularDesigner] = None,
    ):
        """
        Initialize cross-linker designer.
        
        Args:
            molecular_designer: Molecular designer (None = create default)
        """
        if molecular_designer is None:
            molecular_designer = MolecularDesigner()
        
        self.designer = molecular_designer
    
    def design_cross_linker(
        self,
        delta_g: Array,
        num_atoms: int = 20,
        reactivity_required: float = 0.8,
    ) -> Dict:
        """
        Design cross-linking molecule.
        
        Args:
            delta_g: Mutation tensor for target hotspot
            num_atoms: Number of atoms in molecule
            reactivity_required: Required reactivity for cross-linking
            
        Returns:
            Designed cross-linker molecule and properties
        """
        # Create initial molecule
        molecule = SmallMoleculeTensor(num_atoms=num_atoms)
        
        # Encode high reactivity for cross-linking
        reactivity = jnp.ones(num_atoms) * reactivity_required
        molecule.encode_reactivity(reactivity)
        
        # Optimize for binding
        result = self.designer.design_molecule(
            initial_molecule=molecule,
            delta_g_list=[delta_g],
            optimize=True,
        )
        
        return {
            "molecule": result["molecule"],
            "effectiveness": result["effectiveness"],
            "reactivity": reactivity,
            "strategy": "cross_linking",
        }


class IsotopeCarrierDesigner:
    """
    Designs isotope carrier molecules for radioactive decay targeting.
    
    Carriers deliver radioactive isotopes to mutation hotspots.
    """
    
    def __init__(
        self,
        molecular_designer: Optional[MolecularDesigner] = None,
        timing_optimizer: Optional[TimingOptimizer] = None,
    ):
        """
        Initialize isotope carrier designer.
        
        Args:
            molecular_designer: Molecular designer
            timing_optimizer: Timing optimizer
        """
        if molecular_designer is None:
            molecular_designer = MolecularDesigner()
        
        if timing_optimizer is None:
            timing_optimizer = TimingOptimizer()
        
        self.designer = molecular_designer
        self.timing_optimizer = timing_optimizer
    
    def design_isotope_carrier(
        self,
        delta_g: Array,
        isotope_type: str = "I-131",
        num_atoms: int = 15,
    ) -> Dict:
        """
        Design isotope carrier molecule.
        
        Args:
            delta_g: Mutation tensor for target hotspot
            isotope_type: Type of isotope
            num_atoms: Number of atoms in carrier
            
        Returns:
            Designed isotope carrier and properties
        """
        # Create isotope carrier
        carrier = IsotopeCarrierTensor(
            num_atoms=num_atoms,
            isotope_type=isotope_type,
        )
        
        # Optimize for binding
        result = self.designer.design_molecule(
            initial_molecule=carrier,
            delta_g_list=[delta_g],
            optimize=True,
        )
        
        # Optimize timing
        from trinity.genetics.gene_tensors import GeneTensor
        gene_tensor = GeneTensor(length=delta_g.shape[1] if len(delta_g.shape) > 1 else 100)
        
        timing_result = self.timing_optimizer.optimize_timing(
            gene_tensor=gene_tensor,
            delta_g=delta_g,
            molecule=carrier,
        )
        
        return {
            "molecule": result["molecule"],
            "effectiveness": result["effectiveness"],
            "isotope_type": isotope_type,
            "half_life": carrier.half_life,
            "optimal_timing": timing_result["optimal_timing"],
            "decay_timing": timing_result.get("decay_timing"),
            "strategy": "isotope_decay",
        }


class SafetyEvaluator:
    """
    Evaluates safety profiles of therapeutic molecules.
    """
    
    def __init__(self):
        """Initialize safety evaluator."""
        pass
    
    def evaluate_safety(
        self,
        molecule: MoleculeTensor,
        target_delta_g: Array,
        off_target_regions: Optional[List[Array]] = None,
    ) -> Dict:
        """
        Evaluate safety profile.
        
        Args:
            molecule: Therapeutic molecule
            target_delta_g: Target mutation tensor
            off_target_regions: List of off-target regions to check
            
        Returns:
            Safety metrics
        """
        binding_calculator = BindingScoreCalculator()
        
        # Calculate binding to target
        target_binding = binding_calculator.calculate_score(molecule, target_delta_g)
        
        # Calculate off-target binding
        off_target_binding = []
        if off_target_regions:
            for region in off_target_regions:
                binding = binding_calculator.calculate_score(molecule, region)
                off_target_binding.append(binding)
        
        # Selectivity = target / (target + off_target)
        if off_target_binding:
            total_off_target = sum(off_target_binding)
            selectivity = target_binding / (target_binding + total_off_target + 1e-8)
        else:
            selectivity = 1.0
        
        # Safety score (higher is safer)
        safety_score = selectivity * target_binding
        
        return {
            "target_binding": float(target_binding),
            "off_target_binding": [float(b) for b in off_target_binding],
            "selectivity": float(selectivity),
            "safety_score": float(safety_score),
        }


class StrategySelector:
    """
    Selects optimal therapeutic strategy based on mutation characteristics.
    """
    
    def __init__(self):
        """Initialize strategy selector."""
        self.cross_linker_designer = CrossLinkerDesigner()
        self.isotope_designer = IsotopeCarrierDesigner()
        self.safety_evaluator = SafetyEvaluator()
    
    def select_strategy(
        self,
        delta_g: Array,
        mutation_type: Optional[str] = None,
        urgency: str = "medium",  # low, medium, high
    ) -> Dict:
        """
        Select optimal therapeutic strategy.
        
        Args:
            delta_g: Mutation tensor
            mutation_type: Type of mutation (optional)
            urgency: Urgency level
            
        Returns:
            Selected strategy and designed molecule
        """
        # Analyze mutation characteristics
        mutation_norm = float(jnp.linalg.norm(delta_g.flatten()))
        mutation_severity = "high" if mutation_norm > 0.5 else "medium" if mutation_norm > 0.2 else "low"
        
        # Select strategy based on urgency and severity
        if urgency == "high" or mutation_severity == "high":
            # Use cross-linker for immediate action
            result = self.cross_linker_designer.design_cross_linker(delta_g)
            strategy = "cross_linking"
        else:
            # Use isotope for targeted, delayed action
            result = self.isotope_designer.design_isotope_carrier(delta_g)
            strategy = "isotope_decay"
        
        # Evaluate safety
        safety = self.safety_evaluator.evaluate_safety(
            result["molecule"],
            delta_g,
        )
        
        return {
            "strategy": strategy,
            "molecule": result["molecule"],
            "effectiveness": result["effectiveness"],
            "safety": safety,
            "mutation_severity": mutation_severity,
            **result,
        }

