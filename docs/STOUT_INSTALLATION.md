# STOUT Installation Guide

## Problem

STOUT-pypi requires TensorFlow 2.10.1, which may not be available in newer Python environments or may conflict with other dependencies.

## Solution Options

### Option 1: Install via Conda (Recommended)

Conda can better handle the dependency resolution for STOUT:

```bash
# Create a new conda environment (optional but recommended)
conda create -n trinity python=3.10
conda activate trinity

# Install STOUT via conda
conda install -c decimer stout-pypi

# Install other dependencies
pip install -r requirements.txt
```

### Option 2: Use Docker Container

If you have Docker, you can use a pre-configured environment:

```bash
# Pull a container with STOUT pre-installed
docker pull kohulan/stout:latest
```

### Option 3: Manual Dependency Installation

If you must use pip, try installing dependencies in order:

```bash
# Install TensorFlow 2.10.1 first (if available for your platform)
pip install tensorflow==2.10.1

# Then install STOUT
pip install STOUT-pypi
```

**Note**: TensorFlow 2.10.1 may not be available for all platforms (especially Apple Silicon Macs).

### Option 4: Use Fallback Naming

The system will automatically fall back to custom IUPAC naming if STOUT is not available. While less accurate, it still provides functional naming with QM validation and OTR annotations.

## Current Status

If you see the message:
```
(STOUT not available, using fallback)
```

The system is using the custom fallback naming logic. This is functional but less accurate than STOUT.

## Verification

To check if STOUT is installed:

```python
from STOUT import translate_forward
print("STOUT is available!")
```

## Alternative: RDKit (Future Enhancement)

RDKit can also generate IUPAC names, but requires conda installation:

```bash
conda install -c conda-forge rdkit
```

This feature may be added in a future update.

