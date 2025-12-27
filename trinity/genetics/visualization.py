"""
OTR Gene Analysis Visualization Module.

Provides MATLAB-style plotting for comprehensive gene tensor analysis including:
- Mutation likelihood across positions
- Hotspot scores
- Generational evolution
- Tensor norm evolution
- Structure comparisons
"""

from typing import Optional, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for GUI integration
import numpy as np
import jax.numpy as jnp  # type: ignore
from jax import Array  # type: ignore
from matplotlib.figure import Figure

from trinity.genetics.gene_tensors import GeneTensor
from trinity.genetics.hotspot_identification import HotspotIdentifier
from trinity.genetics.mutation_projections import MutationLikelihood, HiggsProjection
from trinity.genetics.otr_rotations import GenerationalOTRRotation


class OTRGeneAnalyzer:
    """
    Main class for OTR gene analysis.
    
    Provides methods to analyze gene tensors and extract data for visualization.
    """
    
    def __init__(self):
        """Initialize OTR gene analyzer."""
        pass
    
    def analyze_mutation_likelihood(
        self,
        gene: GeneTensor,
        positions: Optional[List[int]] = None,
        generation: int = 1,
    ) -> Dict[str, Any]:
        """
        Analyze mutation likelihood across gene positions.
        
        Args:
            gene: Gene tensor to analyze
            positions: Optional list of positions to analyze (None = all positions)
            generation: Generation for rotation operator
            
        Returns:
            Dictionary with:
            - 'positions': List of position indices
            - 'likelihoods': Array of mutation likelihoods per position
            - 'mean_likelihood': Mean mutation likelihood
            - 'max_likelihood': Maximum mutation likelihood
            - 'max_position': Position with maximum likelihood
        """
        if positions is None:
            positions = list(range(gene.length))
        
        # Compute likelihood for each position
        likelihoods = []
        for pos in positions:
            # Extract position tensor
            if gene.tensor.ndim == 4:
                pos_tensor = gene.tensor[:, pos, :, :]  # (4, D, E)
            else:
                pos_tensor = gene.tensor[:, pos, :]  # (4, D)
            
            # Get the size of this position tensor
            pos_tensor_size = int(np.prod(pos_tensor.shape))
            
            # Create rotation operator for this position's size
            rot = GenerationalOTRRotation(
                dimension=pos_tensor_size,
                generation=generation,
            )
            
            # Create mutation likelihood calculator for this position's size
            higgs_proj = HiggsProjection(
                dimension=pos_tensor_size,
                num_attractors=3,
            )
            mut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)
            
            # Compute mutation likelihood for this position
            prob = mut_likelihood.compute(
                gene_tensor=pos_tensor,
                rotation_operator=rot.get_matrix(),
            )
            likelihoods.append(prob)
        
        likelihoods = np.array(likelihoods)
        
        # Find maximum
        max_idx = np.argmax(likelihoods)
        max_position = positions[max_idx] if max_idx < len(positions) else positions[0]
        
        return {
            'positions': positions,
            'likelihoods': likelihoods,
            'mean_likelihood': float(np.mean(likelihoods)),
            'max_likelihood': float(np.max(likelihoods)),
            'max_position': max_position,
            'generation': generation,
        }
    
    def analyze_hotspot_scores(
        self,
        gene: GeneTensor,
        hotspot_identifier: Optional[HotspotIdentifier] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        """
        Analyze hotspot scores across gene positions.
        
        Args:
            gene: Gene tensor to analyze
            hotspot_identifier: Optional HotspotIdentifier instance
            top_k: Number of top hotspots to identify
            
        Returns:
            Dictionary with:
            - 'positions': List of all position indices
            - 'scores': Array of hotspot scores for all positions
            - 'top_hotspots': List of (position, score) tuples for top-k hotspots
            - 'mean_score': Mean hotspot score
            - 'max_score': Maximum hotspot score
        """
        if hotspot_identifier is None:
            hotspot_identifier = HotspotIdentifier()
        
        # Identify hotspots
        result = hotspot_identifier.identify_hotspots(
            gene_tensor=gene,
            top_k=top_k,
        )
        
        scores = np.array(result['scores'])
        positions = list(range(gene.length))
        
        return {
            'positions': positions,
            'scores': scores,
            'top_hotspots': result['hotspots'],
            'mean_score': float(np.mean(scores)),
            'max_score': float(np.max(scores)),
            'top_k': top_k,
        }
    
    def analyze_generational_evolution(
        self,
        gene: GeneTensor,
        generations: List[int],
    ) -> Dict[str, Any]:
        """
        Analyze gene tensor evolution across generations.
        
        Args:
            gene: Gene tensor to analyze
            generations: List of generation indices to analyze
            
        Returns:
            Dictionary with:
            - 'generations': List of generation indices
            - 'norms': Array of tensor norms for each generation
            - 'rotations': List of rotation angles for each generation
            - 'evolution_trajectory': Evolution of tensor across generations
        """
        norms = []
        rotations = []
        evolution_trajectory = []
        
        for gen in generations:
            # Create rotation for this generation
            rot = GenerationalOTRRotation(
                dimension=gene.tensor.size,
                generation=gen,
            )
            
            # Apply rotation
            gene_flat = gene.flatten()
            rotated = rot.apply(gene_flat)
            
            # Compute norm
            norm = float(jnp.linalg.norm(rotated))
            norms.append(norm)
            
            # Get rotation angle
            angle = rot.get_rotation_angle()
            rotations.append(float(angle))
            
            # Store trajectory (first few dimensions for visualization)
            trajectory_sample = np.array(rotated[:min(10, len(rotated))])
            evolution_trajectory.append(trajectory_sample)
        
        return {
            'generations': generations,
            'norms': np.array(norms),
            'rotations': np.array(rotations),
            'evolution_trajectory': np.array(evolution_trajectory),
        }
    
    def analyze_tensor_norms(
        self,
        gene: GeneTensor,
        operations: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Analyze tensor norm evolution through operations.
        
        Args:
            gene: Gene tensor to analyze
            operations: Optional list of operation names to apply
            
        Returns:
            Dictionary with:
            - 'operation_names': List of operation names
            - 'norms': Array of norms after each operation
            - 'initial_norm': Initial tensor norm
        """
        if operations is None:
            operations = ['initial', 'flatten', 'rotate_gen1', 'rotate_gen5', 'project']
        
        norms = []
        current_tensor = gene.tensor
        
        for op_name in operations:
            if op_name == 'initial':
                norm = gene.norm()
            elif op_name == 'flatten':
                flat = gene.flatten()
                norm = float(jnp.linalg.norm(flat))
            elif op_name.startswith('rotate_gen'):
                gen = int(op_name.split('_')[-1])
                rot = GenerationalOTRRotation(
                    dimension=gene.tensor.size,
                    generation=gen,
                )
                rotated = rot.apply(gene.flatten())
                norm = float(jnp.linalg.norm(rotated))
            elif op_name == 'project':
                higgs_proj = HiggsProjection(
                    dimension=gene.tensor.size,
                    num_attractors=3,
                )
                projected = higgs_proj.project(gene.flatten())
                norm = float(jnp.linalg.norm(projected))
            else:
                norm = gene.norm()
            
            norms.append(norm)
        
        return {
            'operation_names': operations,
            'norms': np.array(norms),
            'initial_norm': float(gene.norm()),
        }
    
    def compare_structures(
        self,
        healthy: GeneTensor,
        diseased: GeneTensor,
        restored: Optional[GeneTensor] = None,
    ) -> Dict[str, Any]:
        """
        Compare healthy, diseased, and restored gene structures.
        
        Args:
            healthy: Healthy gene tensor
            diseased: Diseased gene tensor
            restored: Optional restored gene tensor
            
        Returns:
            Dictionary with:
            - 'healthy_norm': Norm of healthy tensor
            - 'diseased_norm': Norm of diseased tensor
            - 'restored_norm': Norm of restored tensor (if provided)
            - 'deviation': Deviation between healthy and diseased
            - 'restoration_error': Error between healthy and restored (if provided)
            - 'position_wise_deviation': Deviation per position
        """
        healthy_norm = healthy.norm()
        diseased_norm = diseased.norm()
        
        # Compute position-wise deviation
        if healthy.tensor.ndim == 4:
            healthy_pos = jnp.sum(jnp.abs(healthy.tensor), axis=(0, 2, 3))
            diseased_pos = jnp.sum(jnp.abs(diseased.tensor), axis=(0, 2, 3))
        else:
            healthy_pos = jnp.sum(jnp.abs(healthy.tensor), axis=(0, 2))
            diseased_pos = jnp.sum(jnp.abs(diseased.tensor), axis=(0, 2))
        
        position_wise_deviation = np.array(diseased_pos - healthy_pos)
        
        # Overall deviation
        deviation = float(jnp.linalg.norm(healthy.tensor - diseased.tensor))
        
        result = {
            'healthy_norm': float(healthy_norm),
            'diseased_norm': float(diseased_norm),
            'deviation': deviation,
            'position_wise_deviation': position_wise_deviation,
            'positions': list(range(healthy.length)),
        }
        
        if restored is not None:
            restored_norm = restored.norm()
            restoration_error = float(jnp.linalg.norm(healthy.tensor - restored.tensor))
            
            if restored.tensor.ndim == 4:
                restored_pos = jnp.sum(jnp.abs(restored.tensor), axis=(0, 2, 3))
            else:
                restored_pos = jnp.sum(jnp.abs(restored.tensor), axis=(0, 2))
            
            result['restored_norm'] = float(restored_norm)
            result['restoration_error'] = restoration_error
            result['position_wise_restoration'] = np.array(restored_pos - healthy_pos)
        
        return result


class OTRPlotGenerator:
    """
    MATLAB-style plot generator for OTR gene analysis.
    
    Provides methods to create publication-quality plots with MATLAB-style appearance.
    """
    
    def __init__(self, style: str = 'matlab'):
        """
        Initialize plot generator.
        
        Args:
            style: Plot style ('matlab' or 'default')
        """
        self.style = style
        if style == 'matlab':
            plt.style.use('seaborn-v0_8-whitegrid')  # MATLAB-like style
    
    def plot_mutation_likelihood(
        self,
        analysis_data: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6),
    ) -> Figure:
        """
        Plot mutation likelihood across gene positions.
        
        Args:
            analysis_data: Output from OTRGeneAnalyzer.analyze_mutation_likelihood
            save_path: Optional path to save figure
            figsize: Figure size (width, height)
            
        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        positions = analysis_data['positions']
        likelihoods = analysis_data['likelihoods']
        max_pos = analysis_data['max_position']
        max_likelihood = analysis_data['max_likelihood']
        generation = analysis_data.get('generation', 1)
        
        # Plot likelihood
        ax.plot(positions, likelihoods, 'b-', linewidth=2, label='Mutation Likelihood')
        ax.scatter([max_pos], [max_likelihood], color='red', s=100, zorder=5,
                  label=f'Max: {max_likelihood:.4f} at pos {max_pos}')
        
        # MATLAB-style formatting
        ax.set_xlabel('Gene Position', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mutation Likelihood', fontsize=12, fontweight='bold')
        ax.set_title(f'Mutation Likelihood Analysis (Generation {generation})', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', framealpha=0.9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_hotspot_scores(
        self,
        analysis_data: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 6),
    ) -> Figure:
        """
        Plot hotspot scores across gene positions.
        
        Args:
            analysis_data: Output from OTRGeneAnalyzer.analyze_hotspot_scores
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        positions = analysis_data['positions']
        scores = analysis_data['scores']
        top_hotspots = analysis_data['top_hotspots']
        top_k = analysis_data.get('top_k', 10)
        
        # Plot 1: All scores
        ax1.plot(positions, scores, 'b-', linewidth=1.5, alpha=0.7, label='Hotspot Scores')
        ax1.set_xlabel('Gene Position', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Hotspot Score', fontsize=12, fontweight='bold')
        ax1.set_title('Hotspot Scores Across Gene', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend()
        
        # Plot 2: Top-k hotspots
        if top_hotspots:
            top_positions = [pos for pos, score in top_hotspots]
            top_scores = [score for pos, score in top_hotspots]
            
            ax2.barh(range(len(top_positions)), top_scores, color='coral', alpha=0.7)
            ax2.set_yticks(range(len(top_positions)))
            ax2.set_yticklabels([f'Pos {pos}' for pos in top_positions])
            ax2.set_xlabel('Hotspot Score', fontsize=12, fontweight='bold')
            ax2.set_title(f'Top {top_k} Hotspots', fontsize=13, fontweight='bold')
            ax2.grid(True, alpha=0.3, linestyle='--', axis='x')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_generational_evolution(
        self,
        analysis_data: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
    ) -> Figure:
        """
        Plot generational evolution of gene tensor.
        
        Args:
            analysis_data: Output from OTRGeneAnalyzer.analyze_generational_evolution
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        
        generations = analysis_data['generations']
        norms = analysis_data['norms']
        rotations = analysis_data['rotations']
        trajectory = analysis_data['evolution_trajectory']
        
        # Plot 1: Norm evolution
        ax1.plot(generations, norms, 'b-o', linewidth=2, markersize=6)
        ax1.set_xlabel('Generation', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Tensor Norm', fontsize=12, fontweight='bold')
        ax1.set_title('Tensor Norm Evolution', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, linestyle='--')
        
        # Plot 2: Rotation angles
        ax2.plot(generations, rotations, 'g-s', linewidth=2, markersize=6)
        ax2.set_xlabel('Generation', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Rotation Angle (rad)', fontsize=12, fontweight='bold')
        ax2.set_title('Rotation Angle Evolution', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3, linestyle='--')
        
        # Plot 3: Trajectory (first few dimensions)
        n_dims = min(5, trajectory.shape[1])
        for i in range(n_dims):
            ax3.plot(generations, trajectory[:, i], label=f'Dim {i}', 
                    linewidth=1.5, alpha=0.7)
        ax3.set_xlabel('Generation', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Tensor Component', fontsize=12, fontweight='bold')
        ax3.set_title('Evolution Trajectory (First 5 Dims)', fontsize=13, fontweight='bold')
        ax3.legend(loc='best', fontsize=8)
        ax3.grid(True, alpha=0.3, linestyle='--')
        
        # Plot 4: Norm vs Rotation angle
        ax4.scatter(rotations, norms, c=generations, cmap='viridis', 
                   s=100, alpha=0.7, edgecolors='black')
        ax4.set_xlabel('Rotation Angle (rad)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Tensor Norm', fontsize=12, fontweight='bold')
        ax4.set_title('Norm vs Rotation Angle', fontsize=13, fontweight='bold')
        ax4.grid(True, alpha=0.3, linestyle='--')
        cbar = plt.colorbar(ax4.collections[0], ax=ax4)
        cbar.set_label('Generation', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_tensor_norms(
        self,
        analysis_data: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (10, 6),
    ) -> Figure:
        """
        Plot tensor norm evolution through operations.
        
        Args:
            analysis_data: Output from OTRGeneAnalyzer.analyze_tensor_norms
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        operations = analysis_data['operation_names']
        norms = analysis_data['norms']
        initial_norm = analysis_data['initial_norm']
        
        # Create bar plot
        x_pos = np.arange(len(operations))
        bars = ax.bar(x_pos, norms, color='steelblue', alpha=0.7, edgecolor='black')
        
        # Add value labels on bars
        for i, (bar, norm) in enumerate(zip(bars, norms)):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{norm:.2f}', ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Operation', fontsize=12, fontweight='bold')
        ax.set_ylabel('Tensor Norm', fontsize=12, fontweight='bold')
        ax.set_title('Tensor Norm Evolution Through Operations', fontsize=14, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(operations, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Add horizontal line for initial norm
        ax.axhline(y=initial_norm, color='r', linestyle='--', linewidth=1.5,
                  label=f'Initial Norm: {initial_norm:.2f}')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_structure_comparison(
        self,
        analysis_data: Dict[str, Any],
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (14, 6),
    ) -> Figure:
        """
        Plot comparison of healthy, diseased, and restored structures.
        
        Args:
            analysis_data: Output from OTRGeneAnalyzer.compare_structures
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        has_restored = 'restored_norm' in analysis_data
        
        if has_restored:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        else:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        positions = analysis_data['positions']
        healthy_norm = analysis_data['healthy_norm']
        diseased_norm = analysis_data['diseased_norm']
        deviation = analysis_data['deviation']
        pos_deviation = analysis_data['position_wise_deviation']
        
        # Plot 1: Norms comparison
        if has_restored:
            ax = ax1
        else:
            ax = ax1
        norms_data = [healthy_norm, diseased_norm]
        labels = ['Healthy', 'Diseased']
        colors = ['green', 'red']
        
        if has_restored:
            norms_data.append(analysis_data['restored_norm'])
            labels.append('Restored')
            colors.append('blue')
            ax = ax1
        
        bars = ax.bar(labels, norms_data, color=colors, alpha=0.7, edgecolor='black')
        for bar, norm in zip(bars, norms_data):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{norm:.2f}', ha='center', va='bottom', fontsize=10)
        ax.set_ylabel('Tensor Norm', fontsize=12, fontweight='bold')
        ax.set_title('Structure Norms Comparison', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', axis='y')
        
        # Plot 2: Position-wise deviation
        if has_restored:
            ax = ax2
        else:
            ax = ax2
        ax.plot(positions, pos_deviation, 'r-', linewidth=1.5, alpha=0.7, label='Deviation')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1)
        ax.set_xlabel('Gene Position', fontsize=12, fontweight='bold')
        ax.set_ylabel('Deviation from Healthy', fontsize=12, fontweight='bold')
        ax.set_title('Position-wise Deviation', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend()
        
        if has_restored:
            # Plot 3: Restoration error
            restoration_error = analysis_data['restoration_error']
            pos_restoration = analysis_data['position_wise_restoration']
            
            ax3.plot(positions, pos_restoration, 'b-', linewidth=1.5, alpha=0.7, 
                    label='Restoration Error')
            ax3.axhline(y=0, color='black', linestyle='--', linewidth=1)
            ax3.set_xlabel('Gene Position', fontsize=12, fontweight='bold')
            ax3.set_ylabel('Restoration Error', fontsize=12, fontweight='bold')
            ax3.set_title(f'Position-wise Restoration (Error: {restoration_error:.2f})', 
                         fontsize=13, fontweight='bold')
            ax3.grid(True, alpha=0.3, linestyle='--')
            ax3.legend()
            
            # Plot 4: Summary metrics
            ax4.axis('off')
            summary_text = f"""
            Summary Metrics:
            
            Healthy Norm: {healthy_norm:.4f}
            Diseased Norm: {diseased_norm:.4f}
            Restored Norm: {analysis_data['restored_norm']:.4f}
            
            Deviation: {deviation:.4f}
            Restoration Error: {restoration_error:.4f}
            Improvement: {deviation - restoration_error:.4f}
            """
            ax4.text(0.1, 0.5, summary_text, fontsize=11, 
                    verticalalignment='center', family='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_comprehensive_analysis(
        self,
        gene: GeneTensor,
        save_path: Optional[str] = None,
        figsize: Tuple[int, int] = (16, 12),
    ) -> Figure:
        """
        Create comprehensive analysis dashboard with all plots.
        
        Args:
            gene: Gene tensor to analyze
            save_path: Optional path to save figure
            figsize: Figure size
            
        Returns:
            matplotlib Figure
        """
        analyzer = OTRGeneAnalyzer()
        
        # Perform all analyses
        mut_data = analyzer.analyze_mutation_likelihood(gene)
        hotspot_data = analyzer.analyze_hotspot_scores(gene)
        gen_data = analyzer.analyze_generational_evolution(gene, generations=[0, 1, 2, 3, 4, 5])
        norm_data = analyzer.analyze_tensor_norms(gene)
        
        # Create comprehensive figure
        fig = plt.figure(figsize=figsize)
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Plot 1: Mutation likelihood
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(mut_data['positions'], mut_data['likelihoods'], 'b-', linewidth=2)
        ax1.set_xlabel('Position')
        ax1.set_ylabel('Mutation Likelihood')
        ax1.set_title('Mutation Likelihood')
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Hotspot scores
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(hotspot_data['positions'], hotspot_data['scores'], 'g-', linewidth=1.5)
        ax2.set_xlabel('Position')
        ax2.set_ylabel('Hotspot Score')
        ax2.set_title('Hotspot Scores')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Generational evolution (norms)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(gen_data['generations'], gen_data['norms'], 'r-o', linewidth=2)
        ax3.set_xlabel('Generation')
        ax3.set_ylabel('Tensor Norm')
        ax3.set_title('Generational Evolution')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Tensor norms through operations
        ax4 = fig.add_subplot(gs[1, :2])
        x_pos = np.arange(len(norm_data['operation_names']))
        ax4.bar(x_pos, norm_data['norms'], color='steelblue', alpha=0.7)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(norm_data['operation_names'], rotation=45, ha='right')
        ax4.set_ylabel('Tensor Norm')
        ax4.set_title('Norm Evolution Through Operations')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Plot 5: Top hotspots
        ax5 = fig.add_subplot(gs[1, 2])
        if hotspot_data['top_hotspots']:
            top_pos = [pos for pos, score in hotspot_data['top_hotspots'][:5]]
            top_scores = [score for pos, score in hotspot_data['top_hotspots'][:5]]
            ax5.barh(range(len(top_pos)), top_scores, color='coral', alpha=0.7)
            ax5.set_yticks(range(len(top_pos)))
            ax5.set_yticklabels([f'Pos {p}' for p in top_pos])
            ax5.set_xlabel('Score')
            ax5.set_title('Top 5 Hotspots')
            ax5.grid(True, alpha=0.3, axis='x')
        
        # Plot 6: Summary statistics
        ax6 = fig.add_subplot(gs[2, :])
        ax6.axis('off')
        summary = f"""
        Comprehensive Gene Analysis Summary
        {'='*60}
        Gene Length: {gene.length} bp
        Context Dimension: {gene.context_dim}
        Tensor Shape: {gene.tensor.shape}
        Tensor Norm: {gene.norm():.4f}
        
        Mutation Analysis:
          Mean Likelihood: {mut_data['mean_likelihood']:.6f}
          Max Likelihood: {mut_data['max_likelihood']:.6f} at position {mut_data['max_position']}
        
        Hotspot Analysis:
          Mean Score: {hotspot_data['mean_score']:.4f}
          Max Score: {hotspot_data['max_score']:.4f}
          Top {hotspot_data['top_k']} hotspots identified
        
        Generational Evolution:
          Norm range: {gen_data['norms'].min():.4f} - {gen_data['norms'].max():.4f}
          Rotation angles: {gen_data['rotations'].min():.4f} - {gen_data['rotations'].max():.4f} rad
        """
        ax6.text(0.05, 0.5, summary, fontsize=10, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.suptitle('Comprehensive OTR Gene Analysis Dashboard', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig

