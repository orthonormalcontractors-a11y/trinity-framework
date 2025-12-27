"""Visualization utilities."""

from typing import Optional
import matplotlib.pyplot as plt
import numpy as np
import jax.numpy as jnp
from jax import Array


def plot_evolution(
    time_points: Array,
    states: Array,
    labels: Optional[list[str]] = None,
    title: str = "Evolution Trajectory",
    save_path: Optional[str] = None,
):
    """
    Plot evolution trajectory.
    
    Args:
        time_points: Time points
        states: States at each time point (n_times, n_dim)
        labels: Optional labels for dimensions
        title: Plot title
        save_path: Optional path to save figure
    """
    time_points = np.array(time_points)
    states = np.array(states)
    
    if states.ndim == 1:
        states = states[None, :]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot first few dimensions or principal components
    n_dims_to_plot = min(5, states.shape[1])
    
    for i in range(n_dims_to_plot):
        label = labels[i] if labels and i < len(labels) else f"Dim {i}"
        ax.plot(time_points, states[:, i], label=label, alpha=0.7)
    
    ax.set_xlabel("Time")
    ax.set_ylabel("State Value")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    
    plt.close()


def plot_structure_comparison(
    structure1: Array,
    structure2: Array,
    labels: tuple[str, str] = ("Structure 1", "Structure 2"),
    title: str = "Structure Comparison",
    save_path: Optional[str] = None,
):
    """
    Plot comparison of two structures.
    
    Args:
        structure1: First structure (n, 3)
        structure2: Second structure (n, 3)
        labels: Labels for structures
        title: Plot title
        save_path: Optional path to save figure
    """
    struct1 = np.array(structure1)
    struct2 = np.array(structure2)
    
    if struct1.shape[1] != 3 or struct2.shape[1] != 3:
        raise ValueError("Structures must be (n, 3)")
    
    fig = plt.figure(figsize=(12, 5))
    
    # 3D plot
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.scatter(
        struct1[:, 0], struct1[:, 1], struct1[:, 2], alpha=0.6, label=labels[0]
    )
    ax1.scatter(
        struct2[:, 0], struct2[:, 1], struct2[:, 2], alpha=0.6, label=labels[1]
    )
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")
    ax1.set_title("3D Structures")
    ax1.legend()
    
    # Distance comparison
    ax2 = fig.add_subplot(122)
    distances = np.linalg.norm(struct1 - struct2, axis=1)
    ax2.plot(distances, alpha=0.7)
    ax2.set_xlabel("Residue Index")
    ax2.set_ylabel("Distance (Angstroms)")
    ax2.set_title("Pairwise Distances")
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    
    plt.close()

