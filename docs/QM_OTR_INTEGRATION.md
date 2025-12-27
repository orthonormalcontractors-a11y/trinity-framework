# Quantum Mechanical Support for OTR

## Overview

This module integrates Molecular Orbital Theory (MOT) and quantum mechanical calculations to support and enhance OTR-based molecular design. **QM supports OTR, it does not overwrite it.**

## Philosophy

- **OTR is Primary**: OTR mathematics generates molecular structures
- **QM is Support**: QM validates, refines, and provides training data
- **No Overwriting**: QM never replaces OTR structure, only enhances features

## Architecture

```
OTR Generation → QM Validation → QM Enhancement → Final Structure
     (Primary)      (Support)       (Refinement)    (OTR + QM)
```

## Components

### 1. MolecularOrbitalCalculator

Calculates molecular orbitals using simplified Hückel theory.

**Mathematical Formulation:**
```
H · C = E · C

Where:
- H: Hückel matrix (Coulomb + Resonance integrals)
- C: Molecular orbital coefficients
- E: Orbital energies
```

**Key Methods:**
- `calculate_molecular_orbitals()`: Solve Hückel eigenvalue problem
- `calculate_electronic_properties()`: Calculate HOMO, LUMO, gap, IP, EA

### 2. QMOTRValidator

Validates OTR-generated structures using QM.

**Validation Process:**
1. OTR generates structure
2. QM calculates electronic properties
3. Compare with expected QM values
4. Return validation score

**Does NOT modify structure** - only validates.

### 3. QMEnhancedFunctionalGroup

Enhances OTR-generated functional groups using QM.

**Enhancement Process:**
1. OTR generates functional group structure
2. QM calculates electronic properties
3. Map QM properties to OTR features:
   - HOMO → H-bond donor capability
   - LUMO → H-bond acceptor capability
   - Gap → Polarizability
4. Refine OTR features (structure preserved)

### 4. QMOTRFunctionalGroupAttacher

Attaches functional groups using OTR + QM.

**Workflow:**
```python
# Step 1: OTR generates structure
otr_molecule = otr_attacher.attach_ester(molecule, position)

# Step 2: QM validates
validation = qm_validator.validate_functional_group(...)

# Step 3: QM enhances features (structure unchanged)
enhanced = qm_enhancer.enhance_with_qm(otr_molecule, ...)
```

### 5. ComplexFunctionalGroupLibrary

Library of complex functional groups with QM-validated properties.

**Provides:**
- Reference structures
- Expected QM properties
- Training data generation

## Usage Example

```python
from trinity.molecular import QMOTRFunctionalGroupAttacher

# Attach functional group with QM support
attacher = QMOTRFunctionalGroupAttacher(use_qm_enhancement=True)

# OTR generates, QM validates and enhances
molecule, validation = attacher.attach_ester(molecule, position=5)

# Check QM validation
if validation["is_valid"]:
    print("QM validation: PASS")
    print(f"HOMO-LUMO gap: {validation['electronic_properties']['homo_lumo_gap']} eV")
```

## Training Data Generation

```python
from trinity.molecular import ComplexFunctionalGroupLibrary

library = ComplexFunctionalGroupLibrary()
training_data = library.generate_training_data(num_samples=1000)

# Use for training OTR models
# QM provides labels, OTR learns to match QM properties
```

## Key Principles

1. **OTR Generates**: All structures come from OTR mathematics
2. **QM Validates**: QM checks if structures are reasonable
3. **QM Enhances**: QM refines features, not structure
4. **QM Trains**: QM provides training data for OTR improvement
5. **No Overwriting**: QM never replaces OTR, only supports it

## Mathematical Relationship

```
M_OTR = Ω_attachment · M_base          (OTR generation)
M_QM = QM_validate(M_OTR)              (QM validation)
M_final = QM_enhance(M_OTR, M_QM)      (QM enhancement)

Where M_final preserves OTR structure but has QM-refined features.
```

