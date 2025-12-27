"""
Visualization utilities for molecular design.

Provides functions for visualizing molecules, DNA targets, and binding interactions.
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, List, Dict
import jax.numpy as jnp
from jax import Array

from trinity.molecular.molecule_tensors import MoleculeTensor
from trinity.genetics.gene_tensors import GeneTensor


def plot_molecule_features(
    molecule: MoleculeTensor,
    conformation_index: int = 0,
    save_path: Optional[str] = None,
):
    """
    Plot molecular features as a heatmap.
    
    Args:
        molecule: Molecule tensor
        conformation_index: Which conformation to plot
        save_path: Optional path to save figure
    """
    # Extract features for one conformation
    features = molecule.tensor[:, :, conformation_index].T  # (F, N_atoms)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(features, aspect='auto', cmap='viridis')
    
    ax.set_xlabel('Atom Index')
    ax.set_ylabel('Feature Type')
    ax.set_title(f'Molecular Features (Conformation {conformation_index})')
    
    # Feature labels
    feature_names = [
        "H-bond Donor", "H-bond Acceptor", "Charge", "Polarizability",
        "Hydrophobicity", "Aromaticity", "Electronegativity", "Van der Waals"
    ]
    ax.set_yticks(range(min(len(feature_names), features.shape[0])))
    ax.set_yticklabels(feature_names[:features.shape[0]])
    
    plt.colorbar(im, ax=ax, label='Feature Value')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    
    plt.close()


def plot_hotspot_scores(
    scores: Array,
    gene_length: int,
    top_k: int = 10,
    save_path: Optional[str] = None,
):
    """
    Plot hotspot scores along gene length.
    
    Args:
        scores: Hotspot scores array (L,)
        gene_length: Length of gene
        top_k: Number of top hotspots to highlight
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Convert to numpy if needed
    if hasattr(scores, 'numpy'):
        scores_np = scores.numpy()
    else:
        scores_np = np.array(scores)
    
    # Plot all scores
    ax.plot(range(len(scores_np)), scores_np, 'b-', alpha=0.5, label='All scores')
    
    # Highlight top-k hotspots
    top_indices = np.argsort(scores_np)[-top_k:][::-1]
    top_scores = scores_np[top_indices]
    
    ax.scatter(top_indices, top_scores, c='red', s=100, 
              label=f'Top {top_k} hotspots', zorder=5)
    
    # Annotate top hotspots
    for idx, score in zip(top_indices[:5], top_scores[:5]):
        ax.annotate(f'L{idx}', (idx, score), xytext=(5, 5), 
                   textcoords='offset points', fontsize=8)
    
    ax.set_xlabel('Locus Index')
    ax.set_ylabel('Hotspot Score')
    ax.set_title('Mutation Hotspot Scores')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    
    plt.close()


def plot_binding_interaction(
    molecule: MoleculeTensor,
    delta_g: Array,
    binding_score: float,
    save_path: Optional[str] = None,
):
    """
    Visualize binding interaction between molecule and DNA.
    
    Args:
        molecule: Molecule tensor
        delta_g: Mutation tensor (target DNA region)
        binding_score: Calculated binding score
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Molecule features
    mol_features = jnp.mean(molecule.tensor, axis=2).T  # (F, N_atoms)
    if hasattr(mol_features, 'numpy'):
        mol_features = mol_features.numpy()
    else:
        mol_features = np.array(mol_features)
    
    im1 = axes[0].imshow(mol_features, aspect='auto', cmap='Blues')
    axes[0].set_xlabel('Atom Index')
    axes[0].set_ylabel('Feature Type')
    axes[0].set_title('Molecule Features')
    plt.colorbar(im1, ax=axes[0])
    
    # Plot 2: DNA target region
    if delta_g.ndim > 1:
        dna_features = delta_g.flatten()[:min(100, len(delta_g.flatten()))]
    else:
        dna_features = delta_g[:min(100, len(delta_g))]
    
    if hasattr(dna_features, 'numpy'):
        dna_features = dna_features.numpy()
    else:
        dna_features = np.array(dna_features)
    
    axes[1].plot(dna_features, 'g-', linewidth=2)
    axes[1].set_xlabel('Feature Index')
    axes[1].set_ylabel('Feature Value')
    axes[1].set_title(f'Target DNA Region (Binding Score: {binding_score:.4f})')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Molecule-DNA Binding Interaction', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    
    plt.close()


def plot_design_pipeline_results(
    results: Dict,
    save_path: Optional[str] = None,
):
    """
    Visualize complete design pipeline results.
    
    Args:
        results: Dictionary with pipeline results
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Effectiveness scores
    if 'effectiveness' in results:
        eff = results['effectiveness']
        if isinstance(eff, dict):
            eff_score = eff.get('effectiveness', 0)
        else:
            eff_score = float(eff)
        
        axes[0, 0].barh(['Effectiveness'], [eff_score], color='blue', alpha=0.7)
        axes[0, 0].set_xlim(0, 1)
        axes[0, 0].set_title('Effectiveness Score')
        axes[0, 0].set_xlabel('Score')
    
    # Plot 2: Safety metrics
    if 'safety' in results:
        safety = results['safety']
        safety_score = safety.get('safety_score', 0)
        selectivity = safety.get('selectivity', 0)
        
        axes[0, 1].bar(['Safety Score', 'Selectivity'], 
                      [safety_score, selectivity], 
                      color=['green', 'orange'], alpha=0.7)
        axes[0, 1].set_ylim(0, 1)
        axes[0, 1].set_title('Safety Metrics')
        axes[0, 1].set_ylabel('Score')
    
    # Plot 3: Target regions
    if 'targets' in results:
        targets = results['targets']
        if targets:
            scores = [t.get('score', 0) for t in targets]
            indices = [t.get('locus_index', 0) for t in targets]
            
            axes[1, 0].scatter(indices, scores, c='red', s=100, alpha=0.7)
            axes[1, 0].set_xlabel('Locus Index')
            axes[1, 0].set_ylabel('Hotspot Score')
            axes[1, 0].set_title(f'Target Regions ({len(targets)} hotspots)')
            axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Timing information
    if 'timing' in results:
        timing = results['timing']
        optimal_timing = timing.get('optimal_timing', 0)
        
        axes[1, 1].barh(['Optimal Timing'], [optimal_timing], color='purple', alpha=0.7)
        axes[1, 1].set_xlabel('Time (hours)')
        axes[1, 1].set_title('Temporal Optimization')
    
    plt.suptitle('Molecular Design Pipeline Results', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    
    plt.close()


def plot_skeletal_molecule_comparison(
    molecules: List[MoleculeTensor],
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
):
    """
    Compare multiple skeletal molecules.
    
    Args:
        molecules: List of molecule tensors
        labels: Optional labels for each molecule
        save_path: Optional path to save figure
    """
    if labels is None:
        labels = [f'Molecule {i+1}' for i in range(len(molecules))]
    
    fig, axes = plt.subplots(1, len(molecules), figsize=(5*len(molecules), 4))
    
    if len(molecules) == 1:
        axes = [axes]
    
    for i, (mol, label) in enumerate(zip(molecules, labels)):
        features = jnp.mean(mol.tensor, axis=2).T  # (F, N_atoms)
        if hasattr(features, 'numpy'):
            features = features.numpy()
        else:
            features = np.array(features)
        
        im = axes[i].imshow(features, aspect='auto', cmap='viridis')
        axes[i].set_title(label)
        axes[i].set_xlabel('Atom Index')
        axes[i].set_ylabel('Feature Type')
        plt.colorbar(im, ax=axes[i])
    
    plt.suptitle('Skeletal Molecule Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
    else:
        plt.show()
    
    plt.close()

