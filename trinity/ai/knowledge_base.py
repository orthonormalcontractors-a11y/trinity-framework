"""
Knowledge base storage and management for Linda AI.

Stores Trinity framework knowledge, documentation, and learned information.
"""

import json
import os
import sqlite3
from typing import Dict, List, Optional
from datetime import datetime
import ast
import inspect
import importlib


class KnowledgeBase:
    """
    Knowledge base for storing and retrieving Trinity framework information.
    """
    
    def __init__(self, base_path: str = "./linda_knowledge"):
        """
        Initialize knowledge base.
        
        Args:
            base_path: Base directory for knowledge storage
        """
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        
        # Initialize SQLite database
        self.db_path = os.path.join(base_path, "knowledge.db")
        self._init_database()
        
        # Load initial knowledge
        self._load_framework_knowledge()
    
    def _init_database(self):
        """Initialize SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create tables
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT,
                topic TEXT,
                content TEXT,
                code_example TEXT,
                formula TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_message TEXT,
                linda_response TEXT,
                context TEXT,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learned_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT,
                topic TEXT,
                content TEXT,
                confidence REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
    
    def _load_framework_knowledge(self):
        """Load initial Trinity framework knowledge."""
        # Check if already loaded
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM knowledge")
        count = cursor.fetchone()[0]
        conn.close()
        
        if count > 0:
            return  # Already loaded
        
        # Load framework knowledge
        knowledge_entries = [
            {
                "category": "overview",
                "topic": "Trinity Framework Overview",
                "content": """The Trinity Framework is a computational framework for sequence-structure-intervention modeling based on Orthogonal Tensor Rotation (OTR) theory. It models the relationship between:

1. **Genetic sequence information** (sequence space H_S) - represented as vectors/tensors in high-dimensional space
2. **Protein structural configurations** (structure space H_P) - represented as geometric tensors/manifolds  
3. **Pathological perturbations** (disease states) - modeled as misaligned rotations

The framework enables simulation-based inverse design, predicting which interventions would restore alignment in diseased states. It uses mathematical operators to transform between sequence and structure spaces, allowing researchers to understand how genetic changes affect protein structure and function.""",
                "code_example": "from trinity.core import SequenceSpace, StructureSpace\nfrom trinity.operators import OTRRotation",
                "formula": "S ∈ H_S, P ∈ H_P"
            },
            {
                "category": "concept",
                "topic": "Orthogonal Tensor Rotation (OTR) - Complete Definition",
                "content": """Orthogonal Tensor Rotation (OTR) is a high-dimensional mathematical framework that generalizes standard linear algebra rotations to tensors of arbitrary rank. It's designed to model systems where:

• States are multi-dimensional tensors, not just vectors
• Interactions and projections are inherently non-commutative
• Rotations occur in high-dimensional spaces, often with hidden "moduli" or structure (8D or 11D framework)

Formally, for a tensor T of rank r, an OTR operator Ω acts as:

T' = Ω · T

Where "·" is a tensor contraction along appropriate indices. Unlike simple matrix multiplication, each index can rotate independently or in coupled ways.

Key properties:
1. Orthogonality: Ω^T Ω = I in the generalized tensor sense
2. Invertibility: Ω^(-1) = Ω^T (transpose generalized to tensors)
3. High-dimensional rotation: Can mix multiple subspaces simultaneously

Rotation operators are constructed via exponential maps:
Ω_f = exp(∑_{i<j} θ_{ij} (E_{ij} - E_{ji}))

Where E_{ij} are basis tensors for the rotation algebra and θ_{ij} are rotation angles between dimensions/subspaces.""",
                "code_example": "from trinity.operators import OTRRotation\nrotation = OTRRotation(dimension=64)\nrotated_tensor = rotation.apply(tensor)",
                "formula": "T' = Ω · T, Ω_f = exp(∑_{i<j} θ_{ij} (E_{ij} - E_{ji}))"
            },
            {
                "category": "concept",
                "topic": "Tensor Representation of Genetic Data",
                "content": """A gene or genomic region can be represented as a rank-3 or rank-4 tensor:

G_{ijkl} ∈ ℝ^(4×L×D×E)

Where:
• 4 = nucleotide types (A,C,G,T)
• L = gene length
• D = epigenetic dimensions
• E = environmental/expression or regulatory context

Mutations can be modeled as projections into special subspaces:

ΔG = P_mut · G

Where P_mut is a projection operator onto mutation-prone subspaces.

For multiple genes or loci, use Kronecker products:
Ω_total = ⨂_{i=1}^N Ω_f^(i),  P_total = ⨂_{i=1}^N P_H^(i)

This allows independent rotations/projections while maintaining tensor algebra and scales efficiently to full-genome analysis.""",
                "code_example": "from trinity.genetics import GeneTensor\ngene = GeneTensor(length=100, context_dim=8)\ngene.from_sequence('ATGCATGC', context_data=context)",
                "formula": "G_{ijkl} ∈ ℝ^(4×L×D×E), ΔG = P_mut · G"
            },
            {
                "category": "concept",
                "topic": "Projection Operators for Mutation Prediction",
                "content": """Projection onto a subspace is fundamental for mutation prediction:

P_H = |v_H⟩⟨v_H|

Where v_H is a vector/tensor encoding high-dimensional mutation-prone directions (Higgs-like projection directions).

The probability of a mutation is related to the squared norm of the projected tensor:

Prob_mutation(G) = ||P_H · (Ω_f · G)||² / ||G||²

This computes the projection of rotated gene tensor onto mutation-prone subspace. The squared norm gives a probability-like quantity.

For non-commutative interactions, the commutator captures context-dependent mutation likelihood:

ΔG = [Ω_f, P_H] · G = Ω_f · (P_H · G) - P_H · (Ω_f · G)

Non-zero commutator means the order of rotations and projections matters, naturally encoding context-dependent mutation likelihood.""",
                "code_example": "from trinity.genetics import MutationLikelihood, HiggsProjection\nhiggs_proj = HiggsProjection(dimension=gene.tensor.size)\nmut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)\nprobability = mut_likelihood.compute(gene_tensor=gene.tensor, rotation_operator=rotation.get_matrix())",
                "formula": "Prob_mutation(G) = ||P_H · (Ω_f · G)||² / ||G||²"
            },
            {
                "category": "concept",
                "topic": "Time-Evolution of Genetic Tensors",
                "content": """To model evolution or mutation over time:

G(t) = T exp(∫_0^t Ω_f(τ) dτ) · G_0

Where:
• T = time-ordering operator (necessary if [Ω_f(t_1), Ω_f(t_2)] ≠ 0)
• G_0 = initial gene state
• Ω_f(τ) = time-dependent rotation operator

This can simulate:
• Mutations over generations
• Epigenetic changes
• Regulatory effects dynamically

The time-ordering operator ensures correct handling of non-commutative rotations when the rotation operator changes over time.""",
                "code_example": "from trinity.simulation import EvolutionSimulator\nsimulator = EvolutionSimulator(initial_sequence=S_0, rotation_operator=rotation)\nevolved = simulator.evolve(time_steps=100)",
                "formula": "G(t) = T exp(∫_0^t Ω_f(τ) dτ) · G_0"
            },
            {
                "category": "concept",
                "topic": "Tensor Algebra for Mutational Interaction",
                "content": """Non-commutative tensor multiplication captures interactions:

ΔG = [Ω_f, P_H] · G = Ω_f · (P_H · G) - P_H · (Ω_f · G)

Key points:
• Non-zero commutator → order of rotations and projections matters
• This naturally encodes context-dependent mutation likelihood
• Real genetic regulation is context-dependent, matching this behavior

For rank-r tensors, the operator acts along paired indices:

(Ω_f · G)_{i_1 ... i_r} = ∑_{j_1 ... j_r} Ω_{i_1 j_1} ... Ω_{i_r j_r} G_{j_1 ... j_r}

This is the generalized tensor rotation formula.""",
                "code_example": "from trinity.genetics import GenerationalOTRRotation\nrotation = GenerationalOTRRotation(dimension=64, generation=1)\nmutated_gene = rotation.apply(gene_tensor)",
                "formula": "ΔG = [Ω_f, P_H] · G"
            },
            {
                "category": "optimization",
                "topic": "Sparse and Block Tensor Optimization",
                "content": """For efficient computation with large genomes:

1. **Block Tensor Optimization**: Split genome tensor into blocks for independent loci
   G'_block = ∑_j Ω_block · G_block

2. **Sparse Tensors**: Encode only active/mutation-prone nucleotides
   - Most entries are zero except regulatory hotspots
   - Reduces memory and computation cost dramatically

3. **Kronecker Products**: For combining multiple genetic factors
   Ω_total = ⨂_{i=1}^N Ω_f^(i)
   P_total = ⨂_{i=1}^N P_H^(i)

4. **Efficient Contraction**: Use block-diagonal rotations and sparse tensor operations
   - Reduces computation from O(L³) to O(L · D³)
   - Scales to full-genome analysis

These optimizations make OTR computationally feasible for real-world genetic analysis.""",
                "code_example": "from trinity.genetics.efficient_computation import BlockDiagonalRotation, SparseGeneTensor\nrotation = BlockDiagonalRotation(blocks=[...])\nsparse_gene = SparseGeneTensor.from_dense(gene_tensor)",
                "formula": "G'_block = ∑_j Ω_block · G_block"
            },
            {
                "category": "concept",
                "topic": "How Trinity Framework Works",
                "content": """The Trinity Framework works through five main layers:

1. **Representation Layer**: Embeds sequences and structures into high-dimensional tensor spaces
2. **Operator Layer**: Applies OTR rotations and projections to transform between spaces
3. **Evaluation Layer**: Measures alignment and structural similarity
4. **Optimization Layer**: Solves inverse design problems to find interventions
5. **Data Integration Layer**: Connects to biological databases (PDB, Ensembl, UniProt)

The core idea is that disease can be modeled as a rotation in sequence space that misaligns the structure. By finding the inverse rotation (intervention), we can restore proper alignment. This is formulated as an optimization problem: min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0)) where Ω_c is the intervention operator, Ω_d is the disease rotation, and Π_f is the folding projection.""",
                "code_example": "from trinity.optimization import InverseDesignSolver\nsolver = InverseDesignSolver()",
                "formula": "min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0))"
            },
            {
                "category": "concept",
                "topic": "OTR Rotation Operator",
                "content": "The OTR (Orthogonal Tensor Rotation) operator is a mathematical transformation used to model genetic and structural changes. It's defined as Ω_f = R(n · θ₀) where n is the generational cycle index, θ₀ ≈ 42° is the fundamental rotation angle, and R(θ) is an orthogonal rotation matrix.",
                "code_example": "from trinity.genetics import GenerationalOTRRotation\nrotation = GenerationalOTRRotation(dimension=64, generation=1)",
                "formula": "Ω_f = R(n · θ₀)"
            },
            {
                "category": "concept",
                "topic": "Gene Tensor",
                "content": "A gene tensor is a high-dimensional representation G ∈ R^{4×L×D} where 4 represents nucleotides (A,C,G,T), L is gene length, and D is context dimension for epigenetic/regulatory information.",
                "code_example": "from trinity.genetics import GeneTensor\ngene = GeneTensor(length=100, context_dim=8)\ngene.from_sequence('ATGCATGC', context_data=context)",
                "formula": "G ∈ R^{4×L×D}"
            },
            {
                "category": "concept",
                "topic": "Mutation Likelihood",
                "content": "Mutation likelihood is computed using the Higgs projection operator. The probability is calculated as P(mutation) ≈ ||P_H · Ω_f · G||² / ||G||² where P_H is the Higgs projection matrix.",
                "code_example": "from trinity.genetics import MutationLikelihood, HiggsProjection\nhiggs_proj = HiggsProjection(dimension=gene.tensor.size)\nmut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)\nprobability = mut_likelihood.compute(gene_tensor=gene.tensor, rotation_operator=rotation.get_matrix())",
                "formula": "P(mutation) ≈ ||P_H · Ω_f · G||² / ||G||²"
            },
            {
                "category": "concept",
                "topic": "Superfield Representation",
                "content": "Superfield combines gene tensor with histone modifications: Ψ_f = Ω_f · (G + η H) where G is the gene tensor, H encodes histone patterns, and η scales the epigenetic contribution.",
                "code_example": "from trinity.genetics import SuperfieldRepresentation\nsuperfield = SuperfieldRepresentation(gene_tensor=gene, histone_patterns=histone_data, eta=0.3)\npsi = superfield.compute_superfield()",
                "formula": "Ψ_f = Ω_f · (G + η H)"
            },
            {
                "category": "concept",
                "topic": "Inverse Design",
                "content": "Inverse design solves: min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0)) to find intervention operator Ω_c that restores alignment in diseased state.",
                "code_example": "from trinity.optimization import InverseDesignSolver\nsolver = InverseDesignSolver()\nsolution = solver.solve(sequence=S_0, pathology_rotation=pathology, folding_operator=folding_op)",
                "formula": "min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0))"
            },
            {
                "category": "api",
                "topic": "SequenceSpace",
                "content": "SequenceSpace represents high-dimensional sequence embedding space H_S ⊂ R^n. Use embed() to embed sequences and project() for subspace projections.",
                "code_example": "from trinity.core import SequenceSpace\nspace = SequenceSpace(dimension=128)\nembedded = space.embed(sequence)",
                "formula": "H_S ⊂ R^n"
            },
            {
                "category": "api",
                "topic": "StructureSpace",
                "content": "StructureSpace represents geometric tensor space H_P ⊂ R^{n×d} for protein structures. Use embed() to encode structures and compute_distance_matrix() for pairwise distances.",
                "code_example": "from trinity.core import StructureSpace\nspace = StructureSpace(dimension=64, geometric_dim=3)\nencoded = space.embed(coordinates)",
                "formula": "H_P ⊂ R^{n×d}"
            },
            {
                "category": "api",
                "topic": "FoldingOperator",
                "content": "FoldingOperator projects sequences to structures: Π_f : H_S → H_P. It can be linear or nonlinear (neural network-based).",
                "code_example": "from trinity.operators import FoldingOperator\nfolding_op = FoldingOperator(input_dim=128, output_dim=64, geometric_dim=3)\nstructure = folding_op.project(sequence)",
                "formula": "Π_f : H_S → H_P"
            },
        ]
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for entry in knowledge_entries:
            cursor.execute("""
                INSERT INTO knowledge (category, topic, content, code_example, formula)
                VALUES (?, ?, ?, ?, ?)
            """, (
                entry["category"],
                entry["topic"],
                entry["content"],
                entry["code_example"],
                entry["formula"]
            ))
        
        # Add molecular design knowledge
        molecular_knowledge = [
            {
                "category": "molecular_design",
                "topic": "Molecular Design Pipeline",
                "content": """The Trinity Framework includes a complete molecular design pipeline for therapeutic targeting:
1. Mutation Prediction: G → Ω_f → P_H → ΔG identifies mutation hotspots
2. Target Selection: Identifies top-k hotspots for targeting
3. Molecule Generation: Creates therapeutic molecules (small molecules, peptides, isotope carriers)
4. OTR Alignment: Rotates M → M' = Ω_M · M to maximize binding
5. Temporal Optimization: Computes optimal timing τ and rotates reactivity R_M
6. Effectiveness Evaluation: E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i""",
                "code_example": """from trinity.molecular import MolecularDesignPipeline
pipeline = MolecularDesignPipeline()
result = pipeline.design_therapeutic(gene_tensor=gene, strategy='auto')""",
                "formula": "E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i"
            },
            {
                "category": "molecular_design",
                "topic": "Mutation Hotspot Detection",
                "content": """Mutation hotspots are identified using OTR projections: ΔG = P_H · (Ω_f · G) where P_H is the mutation projection operator and Ω_f is the generational OTR rotation. Hotspot scores are calculated as ||ΔG||² per locus.""",
                "code_example": """from trinity.molecular import MutationHotspotDetector
detector = MutationHotspotDetector()
delta_g = detector.detect(gene_tensor, generation=1)
scores = detector.get_hotspot_scores(gene_tensor)""",
                "formula": "ΔG = P_H · (Ω_f · G)"
            },
            {
                "category": "molecular_design",
                "topic": "Binding Score Calculation",
                "content": """Binding scores measure how well a molecule binds to DNA mutation hotspots: BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩ where T_DNA is the DNA-molecule interaction tensor encoding electrostatic, Van der Waals, and hydrogen bonding interactions.""",
                "code_example": """from trinity.molecular import BindingScoreCalculator
calculator = BindingScoreCalculator()
score = calculator.calculate_score(molecule, delta_g)""",
                "formula": "BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩"
            },
            {
                "category": "molecular_design",
                "topic": "Skeletal Molecule Generation",
                "content": """Skeletal molecules are minimal molecular scaffolds optimized for DNA targeting using OTR mathematics. Types include: minimal_binder (high H-bonding), scaffold (balanced), chain (linear), and ring (cyclic). Generated using OTR rotations to align with target DNA regions.""",
                "code_example": """from trinity.molecular import SkeletalMoleculeGenerator
generator = SkeletalMoleculeGenerator()
molecule = generator.generate_skeletal_molecule(target_dna=gene, skeletal_type='minimal_binder')""",
                "formula": "M' = Ω_M · M_skeletal"
            },
            {
                "category": "molecular_design",
                "topic": "Therapeutic Strategies",
                "content": """Two main therapeutic strategies: 1) Cross-linkers - covalently bind DNA hotspots to prevent replication, 2) Isotope carriers - deliver radioactive decay to mutation hotspots. Strategy selection is based on mutation severity and urgency.""",
                "code_example": """from trinity.molecular import CrossLinkerDesigner, IsotopeCarrierDesigner
cross_linker = CrossLinkerDesigner()
result = cross_linker.design_cross_linker(delta_g)""",
                "formula": None
            },
            {
                "category": "molecular_design",
                "topic": "Temporal Optimization",
                "content": """Temporal optimization predicts optimal timing for therapeutic action: τ = f_OTR(G, ΔG, M). Reactivity tensors are rotated: R'_M = Ω_τ · R_M to synchronize with hotspot temporal exposure.""",
                "code_example": """from trinity.molecular import TimingOptimizer
optimizer = TimingOptimizer()
timing_result = optimizer.optimize_timing(gene_tensor, delta_g, molecule)""",
                "formula": "τ = f_OTR(G, ΔG, M), R'_M = Ω_τ · R_M"
            },
        ]
        
        for entry in molecular_knowledge:
            cursor.execute("""
                INSERT INTO knowledge (category, topic, content, code_example, formula)
                VALUES (?, ?, ?, ?, ?)
            """, (
                entry["category"],
                entry["topic"],
                entry["content"],
                entry.get("code_example"),
                entry.get("formula")
            ))
        
        # Add genetics module molecular design knowledge
        genetics_molecular_knowledge = [
            {
                "category": "molecular_design",
                "topic": "Genetics Module Hotspot Identification",
                "content": """The genetics module provides HotspotIdentifier for identifying mutation hotspots using OTR: ΔG = P_H · (Ω_f · G). The identify_hotspots() method computes mutation difference tensors and returns top-k loci with highest ||ΔG|| scores. This integrates directly with GeneTensor rank-4 tensors (4×L×D×E).""",
                "code_example": """from trinity.genetics import HotspotIdentifier, GeneTensor
identifier = HotspotIdentifier()
result = identifier.identify_hotspots(gene_tensor, top_k=10)
hotspots = result['hotspots']  # List of (position, score) tuples""",
                "formula": "ΔG = P_H · (Ω_f · G)"
            },
            {
                "category": "molecular_design",
                "topic": "Genetics Module Molecule Tensor",
                "content": """GeneticsMoleculeTensor represents therapeutic molecules as M ∈ ℝ^(N_atoms × F × C) where N_atoms is number of atoms, F is chemical features (H-bond donors, acceptors, charge, polarizability), and C is conformation dimension (typically 3 for 3D coordinates). Supports rotation operations M' = Ω_M · M for OTR alignment.""",
                "code_example": """from trinity.genetics import GeneticsMoleculeTensor
molecule = GeneticsMoleculeTensor(num_atoms=20, feature_dim=8, conformation_dim=3)
features = molecule.get_feature_vector(atom_index=0)
coords = molecule.get_conformation()""",
                "formula": "M ∈ ℝ^(N_atoms × F × C)"
            },
            {
                "category": "molecular_design",
                "topic": "DNA-Molecule Interaction Tensor",
                "content": """DNAInteractionTensor computes binding scores: BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩ where T_DNA encodes electrostatic, Van der Waals, and hydrogen bonding interactions. The interaction tensor is learnable and can be optimized for specific binding patterns.""",
                "code_example": """from trinity.genetics import DNAInteractionTensor
interaction_tensor = DNAInteractionTensor()
binding_score = interaction_tensor.compute_binding_score(molecule, delta_g)""",
                "formula": "BindingScore(M, ΔG) = ⟨M | T_DNA | ΔG⟩"
            },
            {
                "category": "molecular_design",
                "topic": "Binding Projection Operator",
                "content": """BindingProjection projects molecules onto binding-prone conformational space: M_projected = P_bind · M. The projection operator P_bind = |v_bind⟩⟨v_bind| identifies conformations that favor DNA binding. Used in effectiveness calculations.""",
                "code_example": """from trinity.genetics import BindingProjection
projection = BindingProjection(dimension=64)
projected = projection.project(molecule, delta_g=hotspot_tensor)""",
                "formula": "M_projected = P_bind · M"
            },
            {
                "category": "molecular_design",
                "topic": "Molecular Designer - OTR Alignment",
                "content": """MolecularDesigner aligns molecules with DNA hotspots using OTR rotations: M' = Ω_M · M. The align_molecule() method optimizes rotation to maximize binding. Effectiveness is computed as E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i across multiple hotspots.""",
                "code_example": """from trinity.genetics import MolecularDesigner
designer = MolecularDesigner()
aligned = designer.align_molecule(molecule, delta_g=hotspot_tensor)
effectiveness = designer.compute_effectiveness(molecule, gene_tensor, hotspots=[10, 25, 50])""",
                "formula": "E(M) = Σ_i ||P_bind · (Ω_M · M) · (Ω_f · G_i)||² · w_i"
            },
            {
                "category": "molecular_design",
                "topic": "Cross-Linker Designer",
                "content": """CrossLinkerDesigner designs covalent DNA cross-linking molecules optimized for hotspots. Enhances reactivity features based on hotspot alignment. Cross-linkers form covalent bonds with DNA to prevent replication at mutation sites.""",
                "code_example": """from trinity.genetics import CrossLinkerDesigner
designer = CrossLinkerDesigner()
crosslinker = designer.design_crosslinker(molecule, hotspot=hotspot_tensor)""",
                "formula": None
            },
            {
                "category": "molecular_design",
                "topic": "Isotope Designer - Decay Time Prediction",
                "content": """IsotopeDesigner predicts decay time using OTR: τ = f_OTR(G, ΔG, M) and aligns reactivity: R'_M = Ω_τ · R_M. The decay time prediction uses binding scores as proxy, and reactivity alignment synchronizes with hotspot temporal exposure.""",
                "code_example": """from trinity.genetics import IsotopeDesigner
designer = IsotopeDesigner()
decay_time = designer.predict_decay_time(gene_tensor, delta_g, molecule)
aligned = designer.align_reactivity(molecule, tau=decay_time)""",
                "formula": "τ = f_OTR(G, ΔG, M), R'_M = Ω_τ · R_M"
            },
            {
                "category": "molecular_design",
                "topic": "Molecular Optimization Pipeline",
                "content": """MolecularOptimizationPipeline implements complete 6-step optimization: 1) Mutation prediction G → ΔG, 2) Target selection (top-k hotspots), 3) Molecule generation, 4) OTR alignment M → M', 5) Temporal optimization (τ and reactivity), 6) Effectiveness evaluation E(M). Supports strategies: 'binding', 'crosslink', 'isotope'.""",
                "code_example": """from trinity.genetics import MolecularOptimizationPipeline
pipeline = MolecularOptimizationPipeline()
result = pipeline.optimize(gene_tensor, top_k=10, max_iterations=100, strategy='binding')
effectiveness = result['effectiveness']
optimized_molecule = result['optimized_molecule']""",
                "formula": "6-step pipeline: G → ΔG → hotspots → M → M' → τ → E(M)"
            },
            {
                "category": "concept",
                "topic": "Rank-4 Gene Tensor",
                "content": """GeneTensor now supports rank-4 tensors G ∈ ℝ^(4×L×D×E) where E is the environment dimension for environmental/expression context. This enables richer representation of gene state including environmental factors. Methods: get_environment_tensor(), get_hotspot_regions(), compute_hotspot_score().""",
                "code_example": """from trinity.genetics import GeneTensor
gene = GeneTensor(length=100, context_dim=8, environment_dim=4)
gene.from_sequence('ATGC' * 25, environment_data=env_data)
hotspot_regions = gene.get_hotspot_regions(threshold=0.5)""",
                "formula": "G ∈ ℝ^(4×L×D×E)"
            },
        ]
        
        for entry in genetics_molecular_knowledge:
            cursor.execute("""
                INSERT INTO knowledge (category, topic, content, code_example, formula)
                VALUES (?, ?, ?, ?, ?)
            """, (
                entry["category"],
                entry["topic"],
                entry["content"],
                entry.get("code_example"),
                entry.get("formula")
            ))
        
        conn.commit()
        conn.close()
    
    def search(self, query: str, category: Optional[str] = None) -> List[Dict]:
        """
        Search knowledge base.
        
        Args:
            query: Search query
            category: Optional category filter
            
        Returns:
            List of matching knowledge entries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if category:
            cursor.execute("""
                SELECT category, topic, content, code_example, formula
                FROM knowledge
                WHERE category = ? AND (topic LIKE ? OR content LIKE ?)
                ORDER BY topic
            """, (category, f"%{query}%", f"%{query}%"))
        else:
            cursor.execute("""
                SELECT category, topic, content, code_example, formula
                FROM knowledge
                WHERE topic LIKE ? OR content LIKE ?
                ORDER BY topic
            """, (f"%{query}%", f"%{query}%"))
        
        results = []
        for row in cursor.fetchall():
            results.append({
                "category": row[0],
                "topic": row[1],
                "content": row[2],
                "code_example": row[3],
                "formula": row[4]
            })
        
        conn.close()
        return results
    
    def add_knowledge(self, category: str, topic: str, content: str,
                     code_example: Optional[str] = None,
                     formula: Optional[str] = None):
        """
        Add new knowledge entry.
        
        Args:
            category: Knowledge category
            topic: Topic name
            content: Content description
            code_example: Optional code example
            formula: Optional mathematical formula
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO knowledge (category, topic, content, code_example, formula)
            VALUES (?, ?, ?, ?, ?)
        """, (category, topic, content, code_example, formula))
        
        conn.commit()
        conn.close()
    
    def log_conversation(self, user_message: str, linda_response: str,
                        context: Optional[str] = None):
        """
        Log conversation for learning.
        
        Args:
            user_message: User's message
            linda_response: Linda's response
            context: Optional context information
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO conversations (user_message, linda_response, context)
            VALUES (?, ?, ?)
        """, (user_message, linda_response, context))
        
        conn.commit()
        conn.close()
    
    def add_learned_knowledge(self, source: str, topic: str, content: str,
                             confidence: float = 0.5):
        """
        Add learned knowledge from external sources.
        
        Args:
            source: Source of knowledge (e.g., 'web_search')
            topic: Topic name
            content: Content description
            confidence: Confidence score (0-1)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO learned_knowledge (source, topic, content, confidence)
            VALUES (?, ?, ?, ?)
        """, (source, topic, content, confidence))
        
        conn.commit()
        conn.close()
    
    def get_framework_modules(self) -> Dict:
        """
        Extract framework module information.
        
        Returns:
            Dictionary of module information
        """
        modules_info = {}
        
        try:
            import trinity.core as core_module
            import trinity.genetics as genetics_module
            import trinity.operators as operators_module
            import trinity.optimization as optimization_module
            
            for module_name, module in [
                ("core", core_module),
                ("genetics", genetics_module),
                ("operators", operators_module),
                ("optimization", optimization_module),
            ]:
                modules_info[module_name] = {}
                
                for name, obj in inspect.getmembers(module):
                    if inspect.isclass(obj) or inspect.isfunction(obj):
                        doc = inspect.getdoc(obj)
                        if doc:
                            modules_info[module_name][name] = {
                                "doc": doc,
                                "type": "class" if inspect.isclass(obj) else "function"
                            }
        
        except Exception as e:
            pass  # Gracefully handle import errors
        
        return modules_info

