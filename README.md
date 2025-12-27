# Trinity Framework

A production-ready computational framework for sequence-structure-intervention modeling based on Orthogonal Tensor Rotation (OTR) theory.

## Overview

Trinity models the relationship between:
- **Genetic sequence information** (sequence space $\mathcal{H}_S$)
- **Protein structural configurations** (structure space $\mathcal{H}_P$)
- **Pathological perturbations** (disease states as misaligned rotations)

The framework enables simulation-based inverse design, where abstract operators predict which structural or sequence-aligned interventions would restore alignment in a diseased state.

## Core Concepts

### Mathematical Framework

1. **Sequence Space**: Genetic sequences embedded as vectors/tensors in high-dimensional space
   - $S \in \mathcal{H}_S \subset \mathbb{R}^n$

2. **Structure Space**: Protein structures as geometric tensors/manifolds
   - $P \in \mathcal{H}_P \subset \mathbb{R}^{n \times d}$

3. **Folding Operator**: Nonlinear projection from sequence to structure
   - $\Pi_f : \mathcal{H}_S \rightarrow \mathcal{H}_P$

4. **Pathology**: Disease states as misaligned rotations
   - $S_{\text{disease}} = \Omega_d S_{\text{healthy}}$

5. **Intervention**: Corrective operators
   - $\Omega_c \approx \Omega_d^{-1}$

### Inverse Design Problem

$$\min_{\Omega_c} \; \mathcal{L}\big(\Pi_f(\Omega_c \Omega_d S_0),\; \Pi_f(S_0)\big)$$

subject to operator norm bounds, sparsity constraints, and stability requirements.

## Genetic-Specific Features

### Generational OTR Rotations

Rotations indexed by generational cycles:
$$\Omega_f = R(n \cdot \theta_0)$$

where $n$ is the generational cycle and $\theta_0 \approx 42°$ is the fundamental rotation angle.

### High-Dimensional Gene Tensors

Genes represented as rank-3+ tensors:
$$G \in \mathbb{R}^{4 \times L \times D}$$

where:
- 4: nucleotides (A, C, G, T)
- L: gene length
- D: context dimensions (protein folding, methylation, expression, etc.)

### Mutation Likelihood

Mutation probability computed via projection:
$$\text{MutationProbability}(G) \approx \frac{\| P_H \cdot \Omega_f \cdot G \|^2}{\|G\|^2}$$

where $P_H = |v_H\rangle \langle v_H|$ is the Higgs projection onto mutation-prone subspaces.

### Superfield Representation

Combined gene-histone representation:
$$\Psi_f = \Omega_f \cdot (G + \eta H)$$

where $H$ encodes histone modifications and $\eta$ scales epigenetic contribution.

### Efficient Computation

- **Block-diagonal rotations**: Independent gene loci
- **Sparse tensors**: Regulatory hotspots only
- **Kronecker products**: $\Omega_{\text{total}} = \bigotimes_{i=1}^N \Omega_f^{(i)}$
- **Complexity reduction**: From $O(L^3)$ to $O(L \cdot D^3)$

## Installation

```bash
pip install -r requirements.txt
# or
pip install -e .
```

## Quick Start

### Basic Usage

```python
from trinity.core import SequenceSpace, StructureSpace
from trinity.operators import OTRRotation, FoldingOperator
from trinity.optimization import InverseDesignSolver

# Create sequence and structure spaces
seq_space = SequenceSpace(dimension=128)
struct_space = StructureSpace(dimension=64, geometric_dim=3)

# Define folding operator
folding_op = FoldingOperator(input_dim=128, output_dim=64)

# Create rotation operators
pathology_rotation = OTRRotation(orthogonal=False)  # Ω_d
intervention_rotation = OTRRotation(orthogonal=True)  # Ω_c

# Solve inverse design problem
solver = InverseDesignSolver()
solution = solver.solve(
    sequence=S_0,
    pathology_rotation=pathology_rotation,
    folding_operator=folding_op,
    target_structure=P_0
)
```

### Genetic OTR Usage

```python
from trinity.genetics import (
    GeneTensor,
    GenerationalOTRRotation,
    MutationLikelihood,
    SuperfieldRepresentation,
)

# Create gene tensor
gene = GeneTensor(length=100, context_dim=8)
gene.from_sequence("ATGCATGC...", context_data=context)

# Create generational rotation
rotation = GenerationalOTRRotation(
    dimension=gene.tensor.size,
    generation=1,
    theta_0=42.0 * np.pi / 180.0
)

# Compute mutation likelihood
mut_likelihood = MutationLikelihood()
probability = mut_likelihood.compute(
    gene_tensor=gene.tensor,
    rotation_operator=rotation.get_matrix()
)

# Create superfield representation
superfield = SuperfieldRepresentation(
    gene_tensor=gene,
    histone_patterns=histone_data,
    eta=0.3
)
psi = superfield.compute_superfield()
```

## Architecture

The framework is organized in five core layers:

1. **Representation Layer**: Sequence embeddings and structure encodings
2. **Operator Layer**: OTR rotations, projections, and compositions
3. **Evaluation Layer**: Alignment metrics and loss functions
4. **Optimization Layer**: Inverse design solvers
5. **Data Integration Layer**: PDB, Ensembl, UniProt adapters
6. **Genetics Layer**: Gene tensors, generational rotations, mutation analysis

## Data Integration

Trinity integrates with external biological databases:

- **PDB**: Protein structure data via RCSB API
- **Ensembl**: Genetic sequence data
- **UniProt**: Protein sequences and annotations

## Examples

See `examples/` directory for:
- `toy_model.py` - Simple proof-of-concept
- `real_data_example.py` - Real data integration
- `inverse_design_demo.py` - Inverse design demonstration
- `evolution_simulation.py` - Time-ordered evolution
- `genetic_otr_example.py` - Genetic-specific features

## Documentation

See `docs/` for detailed mathematical specifications and API documentation.

## License

MIT License
