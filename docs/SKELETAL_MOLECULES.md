# Skeletal Molecule Generation for DNA Counteraction

## Overview

The skeletal molecule generator creates minimal molecular scaffolds optimized to target and counteract specific DNA regions using OTR mathematics. These skeletal molecules serve as basic binding units that can be further optimized or used as starting points for therapeutic design.

## Key Features

- **OTR-Based Targeting**: Uses OTR projections to identify optimal DNA target regions
- **Skeletal Structure Generation**: Creates minimal molecular scaffolds (binders, scaffolds, chains, rings)
- **Counteraction Design**: Generates molecules that neutralize, bind, repair, or inhibit specific DNA regions
- **Sequence-Specific Targeting**: Can target specific nucleotide sequences or use OTR hotspots

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│      Skeletal Molecule Generation Pipeline             │
│                                                          │
│  1. DNA Target Identification (OTR hotspots)        │
│     ↓                                                    │
│  2. Skeletal Structure Generation                      │
│     ↓                                                    │
│  3. OTR Optimization (Ω_M alignment)                  │
│     ↓                                                    │
│  4. Counteraction Effectiveness Evaluation            │
└─────────────────────────────────────────────────────────┘
```

## Usage

### Basic Skeletal Molecule Generation

```python
from trinity.molecular import SkeletalMoleculeGenerator
from trinity.genetics import GeneTensor

# Create target DNA
gene = GeneTensor(length=100, context_dim=8)
gene.from_sequence("ATGCATGC" * 12)

# Generate skeletal molecule
generator = SkeletalMoleculeGenerator()
molecule = generator.generate_skeletal_molecule(
    target_dna=gene,
    skeletal_type="minimal_binder",  # or "scaffold", "chain", "ring"
    num_atoms=6,
)
```

### Counteraction Molecule Generation

```python
# Generate molecule that counteracts DNA region
result = generator.generate_counteraction_molecule(
    target_dna=gene,
    target_sequence=None,  # None = use OTR hotspots
    counteraction_type="neutralize",  # or "bind", "repair", "inhibit"
)

print(f"Binding score: {result['binding_score']}")
print(f"Effectiveness: {result['effectiveness']}")
```

### Complete Design Pipeline

```python
from trinity.molecular import SkeletalDesignPipeline

pipeline = SkeletalDesignPipeline()
designs = pipeline.design_counteraction(
    target_dna=gene,
    counteraction_type="neutralize",
    num_variants=5,
)

# Get best design
best_design = designs[0]
```

## Skeletal Types

### 1. Minimal Binder
- **Purpose**: Minimal binding unit optimized for H-bonding
- **Features**: High H-bond donors/acceptors, moderate charge, high polarizability
- **Use Case**: Direct DNA binding

```python
molecule = generator.generate_skeletal_molecule(
    target_dna=gene,
    skeletal_type="minimal_binder",
)
```

### 2. Scaffold
- **Purpose**: Basic molecular scaffold with balanced features
- **Features**: Balanced H-bonding, neutral charge, moderate polarizability
- **Use Case**: General-purpose binding scaffold

```python
molecule = generator.generate_skeletal_molecule(
    target_dna=gene,
    skeletal_type="scaffold",
)
```

### 3. Chain
- **Purpose**: Linear chain structure with alternating features
- **Features**: Alternating H-bond donors/acceptors, linear charge gradient
- **Use Case**: Extended binding interfaces

```python
molecule = generator.generate_skeletal_molecule(
    target_dna=gene,
    skeletal_type="chain",
)
```

### 4. Ring
- **Purpose**: Ring structure with uniform features
- **Features**: Uniform H-bonding, high polarizability (aromatic-like)
- **Use Case**: Stable binding motifs

```python
molecule = generator.generate_skeletal_molecule(
    target_dna=gene,
    skeletal_type="ring",
)
```

## Counteraction Types

### Neutralize
- **Purpose**: Neutralize harmful DNA sequences
- **Skeletal Type**: Minimal binder
- **Mechanism**: High-affinity binding to prevent harmful interactions

### Bind
- **Purpose**: Bind to prevent mutations
- **Skeletal Type**: Scaffold
- **Mechanism**: Stable binding to mutation-prone regions

### Repair
- **Purpose**: Repair damaged regions
- **Skeletal Type**: Chain
- **Mechanism**: Extended structure for repair complex formation

### Inhibit
- **Purpose**: Inhibit specific DNA functions
- **Skeletal Type**: Ring
- **Mechanism**: Stable ring structure for functional inhibition

## OTR Mathematics

### Target Identification
```
ΔG = P_H · (Ω_f · G)
```
- `G`: Gene tensor
- `Ω_f`: Generational OTR rotation
- `P_H`: Mutation projection operator
- `ΔG`: Mutation tensor identifying hotspots

### Molecule Optimization
```
M' = Ω_M · M
```
- `M`: Initial skeletal molecule
- `Ω_M`: OTR rotation optimized for target alignment
- `M'`: Optimized skeletal molecule

### Binding Score
```
BindingScore(M', ΔG) = ⟨M' | T_DNA | ΔG⟩
```
- `T_DNA`: DNA-molecule interaction tensor
- Measures alignment between molecule and target DNA region

## Integration with Molecular Design Pipeline

Skeletal molecules can be used as starting points for the full molecular design pipeline:

```python
from trinity.molecular import SkeletalMoleculeGenerator, MolecularDesignPipeline

# Generate skeletal molecule
generator = SkeletalMoleculeGenerator()
skeletal = generator.generate_skeletal_molecule(target_dna=gene)

# Use in full pipeline
pipeline = MolecularDesignPipeline()
result = pipeline.design_therapeutic(
    gene_tensor=gene,
    strategy="auto",
)

# Skeletal molecule can be used as initial_molecule in design_molecule()
```

## Examples

See `examples/skeletal_molecule_example.py` for complete examples including:
- Minimal binder generation
- Scaffold generation
- Chain and ring structures
- Counteraction molecule design
- Sequence-specific targeting
- Complete design pipeline

## Mathematical Summary

**Target Identification:**
```
ΔG = P_H · (Ω_f · G)
```

**Skeletal Generation:**
```
M_skeletal = GenerateSkeleton(type, num_atoms, ΔG)
```

**OTR Optimization:**
```
M' = argmax_Ω_M BindingScore(Ω_M · M_skeletal, ΔG)
```

**Counteraction Effectiveness:**
```
E(M') = ||P_bind · (Ω_M · M_skeletal) · (Ω_f · G)||²
```

## Advantages

1. **Minimal Structures**: Lightweight, easy to synthesize
2. **OTR-Optimized**: Mathematically optimized for target regions
3. **Flexible**: Multiple skeletal types for different applications
4. **Targeted**: Can target specific sequences or use OTR hotspots
5. **Extensible**: Can be used as starting points for full molecular design

## Future Enhancements

- Integration with SMILES generation
- 3D structure prediction
- Synthetic accessibility scoring
- Multi-target skeletal molecules
- Dynamic skeletal evolution

