"""
Example script for gene analysis and visualization using the scripting environment.

This script demonstrates how to use the OTR gene analysis and visualization
modules in the Trinity Framework scripting environment.
"""

import numpy as np
import jax.numpy as jnp
from trinity.genetics import (
    GeneTensor,
    OTRGeneAnalyzer,
    OTRPlotGenerator,
    MutationLikelihood,
    GenerationalOTRRotation,
    HotspotIdentifier,
)


def example_mutation_likelihood_analysis():
    """Example: Analyze mutation likelihood across gene positions."""
    print("=" * 60)
    print("Example 1: Mutation Likelihood Analysis")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=100, context_dim=8)
    sequence = "ATGCATGCATGC" * 8  # Repeat to ~96 bases
    context_data = np.random.randn(100, 8).astype(np.float32)
    gene.from_sequence(sequence[:100], context_data=context_data)
    
    print(f"Gene tensor shape: {gene.tensor.shape}")
    print(f"Gene norm: {gene.norm():.4f}")
    
    # Analyze mutation likelihood
    analyzer = OTRGeneAnalyzer()
    mut_data = analyzer.analyze_mutation_likelihood(gene, generation=1)
    
    print(f"\nMutation Likelihood Results:")
    print(f"  Mean likelihood: {mut_data['mean_likelihood']:.6f}")
    print(f"  Max likelihood: {mut_data['max_likelihood']:.6f}")
    print(f"  Max position: {mut_data['max_position']}")
    
    # Generate plot
    plotter = OTRPlotGenerator()
    fig = plotter.plot_mutation_likelihood(mut_data, save_path="mutation_likelihood.png")
    print(f"\nPlot saved to: mutation_likelihood.png")
    print()


def example_hotspot_analysis():
    """Example: Analyze hotspot scores."""
    print("=" * 60)
    print("Example 2: Hotspot Score Analysis")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=150, context_dim=8)
    sequence = "ATGC" * 37  # ~148 bases
    context_data = np.random.randn(150, 8).astype(np.float32)
    gene.from_sequence(sequence[:150], context_data=context_data)
    
    # Analyze hotspots
    analyzer = OTRGeneAnalyzer()
    hotspot_data = analyzer.analyze_hotspot_scores(gene, top_k=10)
    
    print(f"\nHotspot Analysis Results:")
    print(f"  Mean score: {hotspot_data['mean_score']:.4f}")
    print(f"  Max score: {hotspot_data['max_score']:.4f}")
    print(f"\nTop 5 Hotspots:")
    for i, (pos, score) in enumerate(hotspot_data['top_hotspots'][:5], 1):
        print(f"  {i}. Position {pos}: score = {score:.4f}")
    
    # Generate plot
    plotter = OTRPlotGenerator()
    fig = plotter.plot_hotspot_scores(hotspot_data, save_path="hotspot_scores.png")
    print(f"\nPlot saved to: hotspot_scores.png")
    print()


def example_generational_evolution():
    """Example: Analyze generational evolution."""
    print("=" * 60)
    print("Example 3: Generational Evolution Analysis")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=80, context_dim=8)
    sequence = "ATGC" * 20
    context_data = np.random.randn(80, 8).astype(np.float32)
    gene.from_sequence(sequence[:80], context_data=context_data)
    
    # Analyze generational evolution
    analyzer = OTRGeneAnalyzer()
    generations = [0, 1, 2, 3, 4, 5, 10, 15, 20]
    gen_data = analyzer.analyze_generational_evolution(gene, generations)
    
    print(f"\nGenerational Evolution Results:")
    print(f"  Norm range: {gen_data['norms'].min():.4f} - {gen_data['norms'].max():.4f}")
    print(f"  Rotation angles: {gen_data['rotations'].min():.4f} - {gen_data['rotations'].max():.4f} rad")
    
    # Generate plot
    plotter = OTRPlotGenerator()
    fig = plotter.plot_generational_evolution(gen_data, save_path="generational_evolution.png")
    print(f"\nPlot saved to: generational_evolution.png")
    print()


def example_tensor_norms():
    """Example: Analyze tensor norm evolution."""
    print("=" * 60)
    print("Example 4: Tensor Norm Evolution")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=100, context_dim=8)
    sequence = "ATGC" * 25
    context_data = np.random.randn(100, 8).astype(np.float32)
    gene.from_sequence(sequence[:100], context_data=context_data)
    
    # Analyze tensor norms
    analyzer = OTRGeneAnalyzer()
    norm_data = analyzer.analyze_tensor_norms(gene)
    
    print(f"\nTensor Norm Evolution:")
    print(f"  Initial norm: {norm_data['initial_norm']:.4f}")
    for op_name, norm in zip(norm_data['operation_names'], norm_data['norms']):
        print(f"  {op_name}: {norm:.4f}")
    
    # Generate plot
    plotter = OTRPlotGenerator()
    fig = plotter.plot_tensor_norms(norm_data, save_path="tensor_norms.png")
    print(f"\nPlot saved to: tensor_norms.png")
    print()


def example_comprehensive_analysis():
    """Example: Comprehensive analysis dashboard."""
    print("=" * 60)
    print("Example 5: Comprehensive Analysis Dashboard")
    print("=" * 60)
    
    # Create gene tensor
    gene = GeneTensor(length=120, context_dim=8)
    sequence = "ATGCATGCATGC" * 10
    context_data = np.random.randn(120, 8).astype(np.float32)
    gene.from_sequence(sequence[:120], context_data=context_data)
    
    # Generate comprehensive analysis
    plotter = OTRPlotGenerator()
    fig = plotter.plot_comprehensive_analysis(gene, save_path="comprehensive_analysis.png")
    
    print(f"\nComprehensive analysis plot saved to: comprehensive_analysis.png")
    print("This plot includes:")
    print("  - Mutation likelihood")
    print("  - Hotspot scores")
    print("  - Generational evolution")
    print("  - Tensor norm evolution")
    print("  - Summary statistics")
    print()


def example_structure_comparison():
    """Example: Compare healthy, diseased, and restored structures."""
    print("=" * 60)
    print("Example 6: Structure Comparison")
    print("=" * 60)
    
    # Create healthy gene
    healthy = GeneTensor(length=100, context_dim=8)
    sequence = "ATGC" * 25
    context_data = np.random.randn(100, 8).astype(np.float32)
    healthy.from_sequence(sequence[:100], context_data=context_data)
    
    # Create diseased gene (with mutation)
    diseased = healthy.mutate(position=50, new_nucleotide=1, mutation_strength=1.5)
    
    # Create restored gene (partial restoration)
    restored = GeneTensor(length=100, context_dim=8)
    restored.tensor = (healthy.tensor + diseased.tensor) / 2.0
    
    # Compare structures
    analyzer = OTRGeneAnalyzer()
    comp_data = analyzer.compare_structures(healthy, diseased, restored)
    
    print(f"\nStructure Comparison Results:")
    print(f"  Healthy norm: {comp_data['healthy_norm']:.4f}")
    print(f"  Diseased norm: {comp_data['diseased_norm']:.4f}")
    print(f"  Restored norm: {comp_data['restored_norm']:.4f}")
    print(f"  Deviation: {comp_data['deviation']:.4f}")
    print(f"  Restoration error: {comp_data['restoration_error']:.4f}")
    
    # Generate plot
    plotter = OTRPlotGenerator()
    fig = plotter.plot_structure_comparison(comp_data, save_path="structure_comparison.png")
    print(f"\nPlot saved to: structure_comparison.png")
    print()


def main():
    """Run all examples."""
    print("\n" + "=" * 60)
    print("OTR Gene Analysis and Visualization Examples")
    print("=" * 60 + "\n")
    
    try:
        example_mutation_likelihood_analysis()
        example_hotspot_analysis()
        example_generational_evolution()
        example_tensor_norms()
        example_comprehensive_analysis()
        example_structure_comparison()
        
        print("=" * 60)
        print("All examples completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

