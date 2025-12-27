"""
Real data example: Using PDB, Ensembl, and UniProt data.

Demonstrates data integration and real-world usage.
"""

import jax.numpy as jnp
import numpy as np
from trinity.data import PDBAdapter, EnsemblAdapter, UniProtAdapter
from trinity.representation import SequenceEmbedder, StructureRepresentation
from trinity.operators import PathologyRotation, InterventionRotation
from trinity.operators.projection_operators import FoldingOperator
from trinity.optimization import InverseDesignSolver


def main():
    """Run real data example."""
    print("Trinity Framework - Real Data Example")
    print("=" * 50)
    
    # Initialize data adapters
    print("Initializing data adapters...")
    pdb_adapter = PDBAdapter(cache_dir="./cache/pdb")
    ensembl_adapter = EnsemblAdapter(cache_dir="./cache/ensembl")
    uniprot_adapter = UniProtAdapter(cache_dir="./cache/uniprot")
    
    # Example: Fetch PDB structure
    print("\nFetching PDB structure (1A2B)...")
    try:
        pdb_data = pdb_adapter.get("1A2B", use_cache=True)
        
        if pdb_data.get("coordinates") is not None:
            coords = np.array(pdb_data["coordinates"])
            print(f"  Fetched structure: {coords.shape[0]} residues")
            print(f"  Sequence length: {len(pdb_data.get('sequence', ''))}")
        else:
            print("  Structure not available (using synthetic data)")
            coords = np.random.randn(50, 3).astype(np.float32)
    except Exception as e:
        print(f"  Error fetching PDB: {e}")
        print("  Using synthetic data instead")
        coords = np.random.randn(50, 3).astype(np.float32)
    
    # Example: Fetch UniProt sequence
    print("\nFetching UniProt sequence (P00520)...")
    try:
        uniprot_data = uniprot_adapter.get("P00520", use_cache=True)
        sequence_str = uniprot_data.get("sequence", "")
        if sequence_str:
            print(f"  Fetched sequence: {len(sequence_str)} amino acids")
        else:
            print("  Sequence not available (using synthetic data)")
            sequence_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL")
    except Exception as e:
        print(f"  Error fetching UniProt: {e}")
        print("  Using synthetic data instead")
        sequence_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"
    
    # Encode sequence
    print("\nEncoding sequence...")
    embedder = SequenceEmbedder(
        vocab_size=23,  # 20 amino acids + special tokens
        embedding_dim=64,
        sequence_type="protein",
    )
    
    # Tokenize and embed
    tokens = embedder.tokenize(sequence_str[:100])  # Use first 100 residues
    sequence_embedding = embedder.embed_pooled(tokens, pooling="mean")
    print(f"  Sequence embedding: shape {sequence_embedding.shape}")
    
    # Encode structure
    print("\nEncoding structure...")
    struct_encoder = StructureRepresentation(encoding_type="geometric")
    structure_encoding = struct_encoder.encode_to_vector(coords)
    print(f"  Structure encoding: shape {structure_encoding.shape}")
    
    # Create folding operator
    print("\nCreating folding operator...")
    folding_op = FoldingOperator(
        input_dim=sequence_embedding.shape[0],
        output_dim=coords.shape[0],
        geometric_dim=3,
        linear=True,
    )
    
    # Project sequence to structure
    projected_structure = folding_op.project(sequence_embedding)
    print(f"  Projected structure: shape {projected_structure.shape}")
    
    # Create pathology and intervention
    print("\nSimulating pathology and intervention...")
    pathology = PathologyRotation(
        dimension=sequence_embedding.shape[0],
        severity=0.2,
    )
    
    # Apply pathology
    diseased_seq = pathology.apply(sequence_embedding)
    diseased_struct = folding_op.project(diseased_seq)
    
    # Solve for intervention
    print("  Solving inverse design...")
    solver = InverseDesignSolver(max_iterations=50)
    
    solution = solver.solve(
        sequence=sequence_embedding,
        pathology_rotation=pathology,
        folding_operator=folding_op,
        target_structure=projected_structure,
    )
    
    print(f"  Optimization completed: loss={solution['loss']:.6f}")
    
    # Evaluate intervention
    intervention = solution["intervention"]
    restored_struct = solution["intervened_structure"]
    
    error_before = jnp.linalg.norm(diseased_struct - projected_structure)
    error_after = jnp.linalg.norm(restored_struct - projected_structure)
    
    print(f"\n  Error before intervention: {error_before:.4f}")
    print(f"  Error after intervention: {error_after:.4f}")
    print(f"  Improvement: {error_before - error_after:.4f}")
    
    print("\n" + "=" * 50)
    print("Real data example completed!")


if __name__ == "__main__":
    main()

