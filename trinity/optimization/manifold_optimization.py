"""
Manifold optimization for inverse design.

Learns healthy structure manifolds and optimizes within them.
"""

from typing import Optional, List, Tuple
import jax.numpy as jnp
from jax import Array
import jax.random as jrandom
import numpy as np
from sklearn.decomposition import PCA


class HealthyManifoldLearner:
    """
    Learns healthy structure manifold using PCA/autoencoder.

    Projects structures onto healthy subspace and measures distance within manifold.
    """

    def __init__(self, n_components: int = 10, method: str = "pca"):
        """
        Initialize healthy manifold learner.

        Args:
            n_components: Number of components for manifold representation
            method: Method for manifold learning ('pca', 'autoencoder')
        """
        self.n_components = n_components
        self.method = method
        self.healthy_basis = None  # Learned basis vectors
        self.healthy_mean = None   # Mean of healthy structures
        self.pca_model = None      # Scikit-learn PCA model

    def fit(self, healthy_structures: Array, key: Optional[jrandom.PRNGKey] = None):
        """
        Learn healthy manifold from sample structures.

        Args:
            healthy_structures: Array of healthy structures (n_samples, n_features)
            key: Random key for reproducibility
        """
        if key is None:
            key = jrandom.PRNGKey(42)

        # Convert to numpy for sklearn and flatten
        structures_np = np.array(healthy_structures)
        original_shape = structures_np.shape[1:]  # Save shape after batch dimension
        structures_flat = structures_np.reshape(structures_np.shape[0], -1)

        if self.method == "pca":
            # Learn PCA-based healthy manifold
            self.pca_model = PCA(n_components=self.n_components)
            projected = self.pca_model.fit_transform(structures_flat)

            # Store basis vectors and mean
            self.healthy_basis = jnp.array(self.pca_model.components_)
            self.healthy_mean = jnp.array(self.pca_model.mean_)

        elif self.method == "autoencoder":
            # Placeholder for autoencoder implementation
            # For now, fall back to PCA
            self.pca_model = PCA(n_components=self.n_components)
            projected = self.pca_model.fit_transform(structures_np)

            self.healthy_basis = jnp.array(self.pca_model.components_)
            self.healthy_mean = jnp.array(self.pca_model.mean_)

        else:
            raise ValueError(f"Unknown method: {self.method}")

    def project_to_manifold(self, structure: Array) -> Array:
        """
        Project structure onto healthy manifold.

        Args:
            structure: Structure to project

        Returns:
            Projected structure onto healthy manifold
        """
        if self.healthy_basis is None:
            raise ValueError("Must fit manifold first")

        structure_centered = structure - self.healthy_mean
        coefficients = jnp.dot(structure_centered, self.healthy_basis.T)
        projected = jnp.dot(coefficients, self.healthy_basis) + self.healthy_mean

        return projected

    def distance_in_manifold(self, structure1: Array, structure2: Array) -> float:
        """
        Measure distance between structures within healthy manifold.

        Args:
            structure1: First structure
            structure2: Second structure

        Returns:
            Distance within manifold
        """
        proj1 = self.project_to_manifold(structure1)
        proj2 = self.project_to_manifold(structure2)
        return float(jnp.linalg.norm(proj1 - proj2))

    def orthogonal_drift_penalty(self, structure: Array) -> float:
        """
        Penalize drift orthogonal to healthy manifold.

        Args:
            structure: Structure to evaluate

        Returns:
            Penalty for orthogonal drift
        """
        projected = self.project_to_manifold(structure)
        drift = structure - projected
        return float(jnp.linalg.norm(drift) ** 2)

    def generate_healthy_samples(
        self,
        n_samples: int,
        variance: float = 0.1,
        key: Optional[jrandom.PRNGKey] = None
    ) -> Array:
        """
        Generate new samples from healthy manifold.

        Args:
            n_samples: Number of samples to generate
            variance: Variance for sampling
            key: Random key

        Returns:
            Generated healthy structures
        """
        if key is None:
            key = jrandom.PRNGKey(42)

        if self.healthy_basis is None:
            raise ValueError("Must fit manifold first")

        # Sample in manifold coordinates
        manifold_coords = jrandom.normal(key, (n_samples, self.n_components)) * variance

        # Convert back to structure space
        generated = jnp.dot(manifold_coords, self.healthy_basis) + self.healthy_mean

        return generated


class ManifoldConstrainedOptimizer:
    """
    Optimizes within healthy manifold constraints.

    Ensures optimization stays within learned healthy subspace.
    """

    def __init__(self, manifold_learner: HealthyManifoldLearner):
        """
        Initialize manifold-constrained optimizer.

        Args:
            manifold_learner: Trained healthy manifold learner
        """
        self.manifold_learner = manifold_learner

    def constrain_to_manifold(self, structure: Array) -> Array:
        """
        Constrain structure to healthy manifold.

        Args:
            structure: Structure to constrain

        Returns:
            Structure projected onto manifold
        """
        return self.manifold_learner.project_to_manifold(structure)

    def manifold_gradient(
        self,
        objective_fn,
        structure: Array,
        learning_rate: float = 0.01
    ) -> Array:
        """
        Compute gradient constrained to manifold.

        Args:
            objective_fn: Objective function
            structure: Current structure
            learning_rate: Learning rate

        Returns:
            Updated structure constrained to manifold
        """
        # Compute gradient of objective
        grad_fn = jnp.grad(objective_fn)
        gradient = grad_fn(structure)

        # Project gradient onto manifold tangent space
        # This is a simplified version - full Riemannian optimization would be more complex
        projected_grad = self.project_gradient_to_manifold(structure, gradient)

        # Update in manifold
        new_structure = structure - learning_rate * projected_grad

        # Constrain to manifold
        constrained_structure = self.constrain_to_manifold(new_structure)

        return constrained_structure

    def project_gradient_to_manifold(self, structure: Array, gradient: Array) -> Array:
        """
        Project gradient onto manifold tangent space.

        Args:
            structure: Current structure
            gradient: Gradient to project

        Returns:
            Projected gradient
        """
        # For PCA manifold, tangent space is the span of basis vectors
        # Project gradient onto basis
        projected = jnp.dot(gradient, self.manifold_learner.healthy_basis.T)
        projected = jnp.dot(projected, self.manifold_learner.healthy_basis)

        return projected
