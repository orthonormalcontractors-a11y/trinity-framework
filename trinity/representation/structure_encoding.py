"""
Structure encoding for protein structures.

Supports both geometric tensor encodings and graph neural network encodings.
"""

from typing import Optional, Tuple
import jax.numpy as jnp
from jax import Array
import numpy as np
import networkx as nx


class GeometricEncoder:
    """
    Coordinate-based geometric encoder for protein structures.
    
    Encodes structures as distance matrices, contact maps, and coordinate tensors.
    """
    
    def __init__(
        self,
        geometric_dim: int = 3,
        use_distance_matrix: bool = True,
        use_contact_map: bool = True,
        contact_threshold: float = 8.0,
        dtype: type = jnp.float32,
    ):
        """
        Initialize geometric encoder.
        
        Args:
            geometric_dim: Geometric dimension (typically 3 for 3D structures)
            use_distance_matrix: Whether to compute distance matrices
            use_contact_map: Whether to compute contact maps
            contact_threshold: Distance threshold for contacts (Angstroms)
            dtype: Data type for computations
        """
        self.geometric_dim = geometric_dim
        self.use_distance_matrix = use_distance_matrix
        self.use_contact_map = use_contact_map
        self.contact_threshold = contact_threshold
        self.dtype = dtype
    
    def encode(self, coordinates: Array) -> dict:
        """
        Encode structure from coordinates.
        
        Args:
            coordinates: Structure coordinates (n, d) where n is number of atoms/residues
            
        Returns:
            Dictionary with encoded features:
            - 'coordinates': Original coordinates
            - 'distance_matrix': Pairwise distance matrix (if enabled)
            - 'contact_map': Binary contact map (if enabled)
        """
        coords = jnp.array(coordinates, dtype=self.dtype)
        
        if coords.ndim != 2:
            raise ValueError(f"Coordinates must be 2D (n, d), got {coords.ndim}D")
        
        if coords.shape[1] != self.geometric_dim:
            raise ValueError(
                f"Geometric dimension must be {self.geometric_dim}, got {coords.shape[1]}"
            )
        
        encoded = {"coordinates": coords}
        
        if self.use_distance_matrix:
            encoded["distance_matrix"] = self._compute_distance_matrix(coords)
        
        if self.use_contact_map:
            encoded["contact_map"] = self._compute_contact_map(coords)
        
        return encoded
    
    def _compute_distance_matrix(self, coordinates: Array) -> Array:
        """Compute pairwise distance matrix."""
        diff = coordinates[:, None, :] - coordinates[None, :, :]  # (n, n, d)
        distances = jnp.sqrt(jnp.sum(diff ** 2, axis=-1))  # (n, n)
        return distances
    
    def _compute_contact_map(self, coordinates: Array) -> Array:
        """Compute binary contact map."""
        distances = self._compute_distance_matrix(coordinates)
        return (distances < self.contact_threshold).astype(self.dtype)
    
    def encode_to_tensor(
        self, coordinates: Array, output_dim: Optional[int] = None
    ) -> Array:
        """
        Encode structure to fixed-size tensor representation.
        
        Args:
            coordinates: Structure coordinates (n, d)
            output_dim: Target dimension. If None, uses input dimension.
            
        Returns:
            Encoded tensor
        """
        encoded = self.encode(coordinates)
        
        # Combine features
        features = [encoded["coordinates"]]
        
        if "distance_matrix" in encoded:
            features.append(encoded["distance_matrix"])
        
        if "contact_map" in encoded:
            features.append(encoded["contact_map"])
        
        # Concatenate or flatten
        combined = jnp.concatenate([f.flatten() for f in features])
        
        if output_dim is not None:
            # Project to target dimension if needed
            if combined.shape[0] != output_dim:
                # Simple linear projection (could be learned)
                projection = jnp.eye(output_dim, combined.shape[0], dtype=self.dtype)
                combined = jnp.dot(projection, combined)
        
        return combined


class GraphEncoder:
    """
    Graph neural network encoder for protein structures.
    
    Encodes structures as graphs with nodes (atoms/residues) and edges (bonds/contacts).
    """
    
    def __init__(
        self,
        node_features_dim: int = 64,
        edge_features_dim: int = 32,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dtype: type = jnp.float32,
    ):
        """
        Initialize graph encoder.
        
        Args:
            node_features_dim: Dimension of node features
            edge_features_dim: Dimension of edge features
            hidden_dim: Hidden layer dimension
            num_layers: Number of GNN layers
            dtype: Data type for computations
        """
        self.node_features_dim = node_features_dim
        self.edge_features_dim = edge_features_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dtype = dtype
        
        # Initialize GNN parameters (simplified - would use proper GNN library in production)
        self.params = self._initialize_params()
    
    def _initialize_params(self) -> dict:
        """Initialize GNN parameters."""
        params = {}
        key = np.random.PRNGKey(0)
        
        # Node feature projection
        params["node_proj"] = jnp.array(
            np.random.randn(self.node_features_dim, self.hidden_dim).astype(
                np.float32
            )
            * np.sqrt(2.0 / self.node_features_dim),
            dtype=self.dtype,
        )
        
        # Edge feature projection
        params["edge_proj"] = jnp.array(
            np.random.randn(self.edge_features_dim, self.hidden_dim).astype(
                np.float32
            )
            * np.sqrt(2.0 / self.edge_features_dim),
            dtype=self.dtype,
        )
        
        # GNN layers
        for i in range(self.num_layers):
            params[f"layer_{i}"] = {
                "w": jnp.array(
                    np.random.randn(self.hidden_dim, self.hidden_dim).astype(
                        np.float32
                    )
                    * np.sqrt(2.0 / self.hidden_dim),
                    dtype=self.dtype,
                )
            }
        
        return params
    
    def encode(
        self,
        coordinates: Array,
        adjacency: Optional[Array] = None,
        node_features: Optional[Array] = None,
    ) -> Array:
        """
        Encode structure as graph.
        
        Args:
            coordinates: Structure coordinates (n, d)
            adjacency: Optional adjacency matrix (n, n). If None, computes from distances.
            node_features: Optional node features (n, f). If None, uses coordinates.
            
        Returns:
            Graph-encoded representation
        """
        coords = jnp.array(coordinates, dtype=self.dtype)
        n_nodes = coords.shape[0]
        
        # Compute adjacency if not provided
        if adjacency is None:
            distances = self._compute_distances(coords)
            adjacency = (distances < 8.0).astype(self.dtype)  # Contact threshold
        
        # Initialize node features
        if node_features is None:
            node_features = coords
        
        # Project node features
        if node_features.shape[1] != self.node_features_dim:
            # Simple projection (would be learned in production)
            if node_features.shape[1] < self.node_features_dim:
                # Pad
                padding = jnp.zeros(
                    (n_nodes, self.node_features_dim - node_features.shape[1]),
                    dtype=self.dtype,
                )
                node_features = jnp.concatenate([node_features, padding], axis=1)
            else:
                # Truncate
                node_features = node_features[:, : self.node_features_dim]
        
        # Apply GNN layers (simplified message passing)
        h = jnp.dot(node_features, self.params["node_proj"])
        
        for i in range(self.num_layers):
            # Message aggregation
            messages = jnp.dot(adjacency, h)  # Sum over neighbors
            
            # Update
            h = jnp.dot(messages, self.params[f"layer_{i}"]["w"])
            h = jnp.tanh(h)  # Activation
        
        # Pool to graph-level representation
        graph_repr = jnp.mean(h, axis=0)  # Mean pooling
        
        return graph_repr
    
    def _compute_distances(self, coordinates: Array) -> Array:
        """Compute pairwise distances."""
        diff = coordinates[:, None, :] - coordinates[None, :, :]
        distances = jnp.sqrt(jnp.sum(diff ** 2, axis=-1))
        return distances


class StructureRepresentation:
    """
    Unified interface for structure representations.
    
    Supports both geometric and graph encodings.
    """
    
    def __init__(
        self,
        encoding_type: str = "geometric",
        geometric_encoder: Optional[GeometricEncoder] = None,
        graph_encoder: Optional[GraphEncoder] = None,
        output_dim: Optional[int] = None,
    ):
        """
        Initialize structure representation.
        
        Args:
            encoding_type: Type of encoding ('geometric', 'graph', or 'both')
            geometric_encoder: Optional geometric encoder
            graph_encoder: Optional graph encoder
            output_dim: Target output dimension
        """
        self.encoding_type = encoding_type
        self.output_dim = output_dim
        
        if encoding_type in ["geometric", "both"]:
            self.geometric_encoder = (
                geometric_encoder or GeometricEncoder()
            )
        else:
            self.geometric_encoder = None
        
        if encoding_type in ["graph", "both"]:
            self.graph_encoder = graph_encoder or GraphEncoder()
        else:
            self.graph_encoder = None
    
    def encode(self, coordinates: Array) -> dict:
        """
        Encode structure using selected encoding(s).
        
        Args:
            coordinates: Structure coordinates (n, d)
            
        Returns:
            Dictionary with encoded representation(s)
        """
        encoded = {}
        
        if self.geometric_encoder is not None:
            encoded["geometric"] = self.geometric_encoder.encode(coordinates)
        
        if self.graph_encoder is not None:
            encoded["graph"] = self.graph_encoder.encode(coordinates)
        
        return encoded
    
    def encode_to_vector(self, coordinates: Array) -> Array:
        """
        Encode structure to fixed-size vector.
        
        Args:
            coordinates: Structure coordinates (n, d)
            
        Returns:
            Encoded vector
        """
        encoded = self.encode(coordinates)
        
        vectors = []
        if "geometric" in encoded:
            geom_vec = self.geometric_encoder.encode_to_tensor(
                coordinates, output_dim=self.output_dim
            )
            vectors.append(geom_vec)
        
        if "graph" in encoded:
            graph_vec = encoded["graph"]
            if self.output_dim is not None and graph_vec.shape[0] != self.output_dim:
                # Project if needed
                projection = jnp.eye(
                    self.output_dim, graph_vec.shape[0], dtype=graph_vec.dtype
                )
                graph_vec = jnp.dot(projection, graph_vec)
            vectors.append(graph_vec)
        
        if len(vectors) == 1:
            return vectors[0]
        else:
            # Concatenate both representations
            return jnp.concatenate(vectors)

