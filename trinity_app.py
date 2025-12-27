#!/usr/bin/env python3
"""
Trinity Framework - Desktop Application

A graphical user interface for the Trinity OTR framework.
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import sys
import os
import threading
import argparse
import numpy as np
import jax.numpy as jnp  # type: ignore
from PIL import Image, ImageTk, ImageDraw, ImageFont
import io
import json
import time

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Check if running in correct conda environment
def check_environment():
    """Check if running in trinity-stout conda environment."""
    python_path = sys.executable
    expected_env = "trinity-stout"
    
    # Check if we're in the correct conda environment
    if expected_env not in python_path:
        import warnings
        error_msg = (
            f"\n{'='*80}\n"
            f"⚠️  严重警告: 您不在正确的 conda 环境中！\n"
            f"{'='*80}\n"
            f"当前 Python: {python_path}\n"
            f"期望环境: {expected_env}\n\n"
            f"❌ 应用程序将无法正常工作（STOUT 不可用）\n\n"
            f"💡 解决方案:\n"
            f"  1. 关闭此应用程序\n"
            f"  2. 在终端运行: cd \"/Users/amy/OTR DNA\" && ./run.sh\n"
            f"  3. 或者手动运行:\n"
            f"     conda activate trinity-stout\n"
            f"     export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home\n"
            f"     python trinity_app.py\n"
            f"{'='*80}\n"
        )
        warnings.warn(error_msg, UserWarning)
        print(error_msg)
        
        # Try to check if STOUT is available anyway
        try:
            import STOUT  # type: ignore[import-untyped]
            return True
        except (ImportError, Exception) as e:
            return False
    return True

# Run environment check
env_ok = check_environment()
if not env_ok:
    print("\n" + "="*80)
    print("❌ 环境检查失败！")
    print("应用程序可能无法正常工作。")
    print("强烈建议使用启动脚本运行: ./run.sh")
    print("="*80 + "\n")
    
    # Show a blocking GUI warning dialog and exit
    try:
        import tkinter as tk
        from tkinter import messagebox
        root_warning = tk.Tk()
        root_warning.withdraw()  # Hide the main window
        
        # Show error dialog
        messagebox.showerror(
            "❌ 环境错误 - 应用程序无法启动",
            "⚠️  您不在正确的 conda 环境中！\n\n"
            f"当前 Python: {sys.executable}\n"
            f"期望环境: trinity-stout\n\n"
            "STOUT 功能需要正确的环境才能工作。\n\n"
            "💡 请按照以下步骤操作：\n\n"
            "1. 关闭此对话框\n"
            "2. 在终端运行以下命令：\n"
            "   cd \"/Users/amy/OTR DNA\"\n"
            "   ./run.sh\n\n"
            "或者双击 launch_trinity.command 文件\n\n"
            "应用程序将退出。"
        )
        root_warning.destroy()
        
        # Exit the application
        print("\n应用程序已退出。请使用 ./run.sh 启动。\n")
        sys.exit(1)
    except Exception as e:
        # If GUI is not available, just print the warning and exit
        print(f"\n无法显示 GUI 警告: {e}")
        print("应用程序已退出。请使用 ./run.sh 启动。\n")
        sys.exit(1)

try:
    from trinity.core import SequenceSpace, StructureSpace
    from trinity.operators import OTRRotation, PathologyRotation, InterventionRotation, FoldingOperator
    from trinity.optimization import InverseDesignSolver
    try:
        from trinity.genetics import (
            GeneTensor,
            GenerationalOTRRotation,
            MutationLikelihood,
            HiggsProjection,
            SuperfieldRepresentation,
        )
    except Exception as genetics_error:
        raise  # Re-raise to be caught by outer except
    
    TRINITY_AVAILABLE = True
except ImportError as e:
    TRINITY_AVAILABLE = False
    IMPORT_ERROR = str(e)
except Exception as e:
    TRINITY_AVAILABLE = False
    IMPORT_ERROR = str(e)

try:
    from trinity.molecular import (
        MolecularDesignPipeline,
        MutationHotspotDetector,
        SkeletalMoleculeGenerator,
        CrossLinkerDesigner,
        IsotopeCarrierDesigner,
        MoleculeTensor,
    )
    MOLECULAR_DESIGN_AVAILABLE = True
except ImportError as e:
    MOLECULAR_DESIGN_AVAILABLE = False
    MOLECULAR_DESIGN_ERROR = str(e)
    MoleculeTensor = None  # Fallback for type hints

try:
    from trinity.ai import LindaAI, LindaChatInterface
    LINDA_AVAILABLE = True
except ImportError as e:
    LINDA_AVAILABLE = False
    LINDA_ERROR = str(e)

try:
    import requests
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class TrinityApp:
    """Main application window."""
    
    def _handle_stout_error(self, error: Exception, context: str = ""):
        """
        Handle STOUT-related errors with user-friendly messages.
        
        Args:
            error: The exception that occurred
            context: Additional context about where the error occurred
        """
        error_msg = str(error)
        
        # Check if it's a STOUT-related error
        if "STOUT" in error_msg or "No module named 'STOUT'" in error_msg:
            import sys
            python_path = sys.executable
            expected_env = "trinity-stout"
            
            if expected_env not in python_path:
                env_warning = (
                    f"\n⚠️  检测到环境问题！\n"
                    f"当前 Python: {python_path}\n"
                    f"期望环境: {expected_env}\n"
                    f"您可能没有在正确的 conda 环境中运行应用程序。\n"
                )
            else:
                env_warning = ""
            
            friendly_msg = (
                f"❌ 无法生成 IUPAC 名称：STOUT 不可用\n\n"
                f"{env_warning}"
                f"错误详情: {error_msg}\n\n"
                f"💡 解决方案:\n"
                f"  1. 关闭此应用程序\n"
                f"  2. 在终端运行以下命令:\n"
                f"     cd \"/Users/amy/OTR DNA\"\n"
                f"     ./run.sh\n"
                f"  3. 或者手动运行:\n"
                f"     conda activate trinity-stout\n"
                f"     export JAVA_HOME=$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home\n"
                f"     python trinity_app.py\n"
            )
            
            return friendly_msg
        
        return f"错误: {error_msg}"
    
    def _generate_iupac_safely(self, molecule, structure_dict, hotspot_positions=None, skeletal_type="scaffold"):
        """
        Safely generate IUPAC name with proper error handling.
        
        Returns:
            tuple: (success: bool, iupac_name: str or None, error_message: str or None)
        """
        try:
            from trinity.molecular.iupac_naming import IUPACNameGenerator
            generator = IUPACNameGenerator()
            iupac_name = generator.generate_iupac_name(
                molecule,
                structure_dict['atoms'],
                structure_dict['bonds'],
                hotspot_positions=hotspot_positions,
                skeletal_type=skeletal_type
            )
            return True, iupac_name, None
        except RuntimeError as e:
            # STOUT-related error
            friendly_msg = self._handle_stout_error(e)
            return False, None, friendly_msg
        except Exception as e:
            return False, None, f"生成 IUPAC 名称时出错: {str(e)}"
    
    def __init__(self, root):
        self.root = root
        self.root.title("Trinity Framework - OTR Computational Platform")
        self.root.geometry("1200x800")
        self.root.minsize(800, 600)
        
        # Set icon
        self.set_icon()
        
        # Create menu bar
        self.create_menu()
        
        # Initialize scripting environment (before creating tabs that use it)
        try:
            from trinity.utils.scripting import ScriptExecutor, InteractiveREPL, ThreadSafeExecutor
            self.script_executor = ThreadSafeExecutor()
            self.repl = InteractiveREPL()
        except ImportError as e:
            print(f"Warning: Could not initialize scripting environment: {e}")
            self.script_executor = None
            self.repl = None
        
        # Initialize molecular design components
        if MOLECULAR_DESIGN_AVAILABLE:
            try:
                self.molecular_pipeline = MolecularDesignPipeline()
                self.hotspot_detector = MutationHotspotDetector()
                self.skeletal_generator = SkeletalMoleculeGenerator()
            except Exception as e:
                print(f"Warning: Could not initialize molecular design components: {e}")
                self.molecular_pipeline = None
                self.hotspot_detector = None
                self.skeletal_generator = None
        else:
            self.molecular_pipeline = None
            self.hotspot_detector = None
            self.skeletal_generator = None
        
        # Store last generated molecule for structure viewing
        self.last_molecule = None
        self.last_molecule_type = None
        
        # Create notebook (tabs)
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create tabs
        self.create_home_tab()
        self.create_sequence_structure_tab()
        self.create_pathology_intervention_tab()
        self.create_genetic_otr_tab()
        self.create_molecular_design_tab()
        self.create_simulation_tab()
        self.create_scripting_tab()
        self.create_gene_analysis_tab()
        self.create_linda_tab()
        self.create_about_tab()
        
        # Status bar
        self.status_bar = tk.Label(
            root, text="Ready", relief=tk.SUNKEN, anchor=tk.W, padx=5
        )
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.update_status("Trinity Framework loaded successfully")
    
    def set_icon(self):
        """Create and set application icon."""
        # Create a unique Trinity icon (three interconnected circles/triangles)
        icon_size = 64
        img = Image.new('RGBA', (icon_size, icon_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        
        # Draw three interconnected elements (representing sequence, structure, intervention)
        center_x, center_y = icon_size // 2, icon_size // 2
        radius = icon_size // 3
        
        # Element 1: Sequence (blue)
        draw.ellipse(
            [center_x - radius, center_y - radius - 10,
             center_x + radius, center_y + radius - 10],
            fill=(52, 152, 219, 255), outline=(41, 128, 185, 255), width=2
        )
        
        # Element 2: Structure (green)
        draw.ellipse(
            [center_x - radius - 15, center_y - radius + 5,
             center_x + radius - 15, center_y + radius + 5],
            fill=(46, 204, 113, 255), outline=(39, 174, 96, 255), width=2
        )
        
        # Element 3: Intervention (red/orange)
        draw.ellipse(
            [center_x - radius + 15, center_y - radius + 5,
             center_x + radius + 15, center_y + radius + 5],
            fill=(231, 76, 60, 255), outline=(192, 57, 43, 255), width=2
        )
        
        # Draw connections
        draw.line([center_x, center_y - 10, center_x - 15, center_y + 5], 
                 fill=(149, 165, 166, 200), width=2)
        draw.line([center_x, center_y - 10, center_x + 15, center_y + 5], 
                 fill=(149, 165, 166, 200), width=2)
        draw.line([center_x - 15, center_y + 5, center_x + 15, center_y + 5], 
                 fill=(149, 165, 166, 200), width=2)
        
        # Save icon
        icon_path = os.path.join(os.path.dirname(__file__), "trinity_icon.png")
        img.save(icon_path)
        
        # Set window icon
        try:
            self.root.iconphoto(True, ImageTk.PhotoImage(img))
        except:
            pass  # Some systems don't support iconphoto
    
    def create_menu(self):
        """Create menu bar."""
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="New Project", command=self.new_project)
        file_menu.add_command(label="Open Project", command=self.open_project)
        file_menu.add_command(label="Save Results", command=self.save_results)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Tools menu
        tools_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        tools_menu.add_command(label="Run Example", command=self.run_example)
        tools_menu.add_command(label="Clear All", command=self.clear_all)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="Documentation", command=self.show_docs)
        help_menu.add_command(label="About", command=self.show_about)
    
    def create_home_tab(self):
        """Create home/welcome tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Home")
        
        # Header
        header = tk.Label(
            frame,
            text="Trinity Framework",
            font=("Arial", 24, "bold"),
            fg="#2c3e50"
        )
        header.pack(pady=20)
        
        subtitle = tk.Label(
            frame,
            text="OTR-based Computational Framework for Sequence-Structure-Intervention Modeling",
            font=("Arial", 12),
            fg="#7f8c8d"
        )
        subtitle.pack(pady=5)
        
        # Icon display
        try:
            icon_path = os.path.join(os.path.dirname(__file__), "trinity_icon.png")
            if os.path.exists(icon_path):
                icon_img = Image.open(icon_path)
                icon_img = icon_img.resize((128, 128), Image.Resampling.LANCZOS)
                icon_photo = ImageTk.PhotoImage(icon_img)
                icon_label = tk.Label(frame, image=icon_photo)
                icon_label.image = icon_photo  # Keep a reference
                icon_label.pack(pady=20)
        except:
            pass
        
        # Quick start buttons
        button_frame = ttk.Frame(frame)
        button_frame.pack(pady=20)
        
        ttk.Button(
            button_frame,
            text="Sequence-Structure Modeling",
            command=lambda: self.notebook.select(1),
            width=30
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame,
            text="Pathology & Intervention",
            command=lambda: self.notebook.select(2),
            width=30
        ).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(
            button_frame,
            text="Genetic OTR",
            command=lambda: self.notebook.select(3),
            width=30
        ).pack(side=tk.LEFT, padx=5)
        
        if LINDA_AVAILABLE:
            ttk.Button(
                button_frame,
                text="Linda AI Assistant",
                command=lambda: self.notebook.select(6),
                width=30
            ).pack(side=tk.LEFT, padx=5)
        
        # Status info
        info_text = scrolledtext.ScrolledText(frame, height=15, width=80)
        info_text.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)
        
        welcome_text = """
Trinity Framework - Welcome!

This application provides a graphical interface for the Trinity OTR 
(Orthogonal Tensor Rotation) computational framework.

Key Features:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Sequence-Structure Modeling
   • Model relationships between genetic sequences and protein structures
   • Project sequences to structural configurations
   • Analyze alignment and similarity

2. Pathology & Intervention
   • Simulate disease states as misaligned rotations
   • Solve inverse design problems to find corrective interventions
   • Optimize intervention operators

3. Genetic OTR Operations
   • High-dimensional gene tensor representations
   • Generational rotation operators (Ω_f = R(n · θ₀))
   • Mutation likelihood prediction
   • Superfield representations with epigenetic context

4. Simulation & Evolution
   • Time-ordered evolution: S(t) = T-exp(∫Ω(t)dt) S(0)
   • Healthy → Disease transitions
   • Intervention efficacy analysis

Getting Started:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Navigate to the desired tab using the tabs above
2. Configure parameters in the input fields
3. Click "Run" to execute computations
4. View results in the output area

For detailed documentation, see the README.md file or click Help > Documentation.
        """
        
        info_text.insert(tk.END, welcome_text)
        info_text.config(state=tk.DISABLED)
    
    def create_sequence_structure_tab(self):
        """Create sequence-structure modeling tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Sequence-Structure")
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Input Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Sequence Dimension:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.seq_dim_var = tk.StringVar(value="64")
        ttk.Entry(input_frame, textvariable=self.seq_dim_var, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Label(input_frame, text="Structure Dimension:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.struct_dim_var = tk.StringVar(value="32")
        ttk.Entry(input_frame, textvariable=self.struct_dim_var, width=10).grid(row=1, column=1, padx=5)
        
        ttk.Button(input_frame, text="Run", command=self.run_sequence_structure).grid(row=2, column=0, columnspan=2, pady=10)
        
        # Output panel
        output_frame = ttk.LabelFrame(frame, text="Results", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.seq_struct_output = scrolledtext.ScrolledText(output_frame, height=20)
        self.seq_struct_output.pack(fill=tk.BOTH, expand=True)
    
    def create_pathology_intervention_tab(self):
        """Create pathology-intervention tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Pathology & Intervention")
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Pathology Severity:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.pathology_severity_var = tk.StringVar(value="0.3")
        ttk.Entry(input_frame, textvariable=self.pathology_severity_var, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Label(input_frame, text="Max Iterations:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.max_iter_var = tk.StringVar(value="200")
        ttk.Entry(input_frame, textvariable=self.max_iter_var, width=10).grid(row=1, column=1, padx=5)
        
        ttk.Label(input_frame, text="Use Staged Optimization:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.use_staged_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(input_frame, variable=self.use_staged_var).grid(row=2, column=1, padx=5)
        
        ttk.Button(input_frame, text="Solve Inverse Design", command=self.run_inverse_design).grid(row=3, column=0, columnspan=2, pady=10)
        
        # Output panel
        output_frame = ttk.LabelFrame(frame, text="Results", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.pathology_output = scrolledtext.ScrolledText(output_frame, height=20)
        self.pathology_output.pack(fill=tk.BOTH, expand=True)
    
    def create_genetic_otr_tab(self):
        """Create genetic OTR tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Genetic OTR")
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Gene Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Gene Length:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.gene_length_var = tk.StringVar(value="100")
        ttk.Entry(input_frame, textvariable=self.gene_length_var, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Label(input_frame, text="Context Dimension:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.context_dim_var = tk.StringVar(value="8")
        ttk.Entry(input_frame, textvariable=self.context_dim_var, width=10).grid(row=1, column=1, padx=5)
        
        ttk.Label(input_frame, text="Generation:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.generation_var = tk.StringVar(value="1")
        ttk.Entry(input_frame, textvariable=self.generation_var, width=10).grid(row=2, column=1, padx=5)
        
        ttk.Label(input_frame, text="Sequence:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.sequence_var = tk.StringVar(value="ATGCATGCATGC")
        ttk.Entry(input_frame, textvariable=self.sequence_var, width=30).grid(row=3, column=1, padx=5)
        
        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=4, column=0, columnspan=2, pady=10)
        
        ttk.Button(button_frame, text="Compute Mutation Likelihood", 
                  command=self.run_mutation_likelihood).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Create Superfield", 
                  command=self.run_superfield).pack(side=tk.LEFT, padx=5)
        
        # Output panel
        output_frame = ttk.LabelFrame(frame, text="Results", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.genetic_output = scrolledtext.ScrolledText(output_frame, height=20)
        self.genetic_output.pack(fill=tk.BOTH, expand=True)
    
    def create_molecular_design_tab(self):
        """Create molecular design tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Molecular Design")
        
        if not MOLECULAR_DESIGN_AVAILABLE:
            error_label = tk.Label(
                frame,
                text=f"Molecular Design not available: {MOLECULAR_DESIGN_ERROR}\n\nPlease install required dependencies.",
                font=("Arial", 12),
                fg="red",
                justify=tk.LEFT
            )
            error_label.pack(expand=True, padx=20, pady=20)
            return
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Molecular Design Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Gene sequence input
        ttk.Label(input_frame, text="DNA Sequence:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.mol_sequence_var = tk.StringVar(value="ATGCATGCATGCATGCATGC")
        ttk.Entry(input_frame, textvariable=self.mol_sequence_var, width=40).grid(row=0, column=1, padx=5, sticky=tk.W+tk.E)
        
        # Gene length
        ttk.Label(input_frame, text="Gene Length:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.mol_length_var = tk.StringVar(value="100")
        ttk.Entry(input_frame, textvariable=self.mol_length_var, width=10).grid(row=1, column=1, padx=5, sticky=tk.W)
        
        # Strategy selection
        ttk.Label(input_frame, text="Strategy:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.mol_strategy_var = tk.StringVar(value="auto")
        strategy_combo = ttk.Combobox(input_frame, textvariable=self.mol_strategy_var, 
                                     values=["auto", "cross_linker", "isotope"], width=15, state="readonly")
        strategy_combo.grid(row=2, column=1, padx=5, sticky=tk.W)
        
        # Top-k hotspots
        ttk.Label(input_frame, text="Top-K Hotspots:").grid(row=3, column=0, sticky=tk.W, pady=5)
        self.mol_topk_var = tk.StringVar(value="10")
        ttk.Entry(input_frame, textvariable=self.mol_topk_var, width=10).grid(row=3, column=1, padx=5, sticky=tk.W)
        
        # Urgency level
        ttk.Label(input_frame, text="Urgency:").grid(row=4, column=0, sticky=tk.W, pady=5)
        self.mol_urgency_var = tk.StringVar(value="medium")
        urgency_combo = ttk.Combobox(input_frame, textvariable=self.mol_urgency_var,
                                     values=["low", "medium", "high"], width=15, state="readonly")
        urgency_combo.grid(row=4, column=1, padx=5, sticky=tk.W)
        
        # Button frame
        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=5, column=0, columnspan=2, pady=15)
        
        ttk.Button(button_frame, text="Detect Hotspots", 
                  command=self.run_hotspot_detection, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Design Therapeutic", 
                  command=self.run_molecular_design, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Generate Skeletal Molecule", 
                  command=self.run_skeletal_generation, width=25).pack(side=tk.LEFT, padx=5)
        
        # Secondary button frame
        button_frame2 = ttk.Frame(input_frame)
        button_frame2.grid(row=6, column=0, columnspan=2, pady=5)
        
        ttk.Button(button_frame2, text="Design Cross-Linker", 
                  command=self.run_cross_linker_design, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame2, text="Design Isotope Carrier", 
                  command=self.run_isotope_design, width=22).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame2, text="Run Complete Pipeline", 
                  command=self.run_complete_pipeline, width=22).pack(side=tk.LEFT, padx=5)
        
        # View Structure button
        ttk.Button(button_frame2, text="View Last Structure", 
                  command=self.view_last_structure, width=22).pack(side=tk.LEFT, padx=5)
        
        # Output panel
        output_frame = ttk.LabelFrame(frame, text="Results", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.molecular_output = scrolledtext.ScrolledText(output_frame, height=20, wrap=tk.WORD)
        self.molecular_output.pack(fill=tk.BOTH, expand=True)
    
    def create_simulation_tab(self):
        """Create simulation tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Simulation")
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Simulation Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Time Steps:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.time_steps_var = tk.StringVar(value="100")
        ttk.Entry(input_frame, textvariable=self.time_steps_var, width=10).grid(row=0, column=1, padx=5)
        
        ttk.Button(input_frame, text="Run Evolution Simulation", 
                  command=self.run_evolution).grid(row=1, column=0, columnspan=2, pady=10)
        
        # Output panel
        output_frame = ttk.LabelFrame(frame, text="Results", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.simulation_output = scrolledtext.ScrolledText(output_frame, height=20)
        self.simulation_output.pack(fill=tk.BOTH, expand=True)
    
    def create_scripting_tab(self):
        """Create scripting environment tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Scripting Environment")
        
        if self.script_executor is None or self.repl is None:
            error_label = tk.Label(
                frame,
                text="Scripting environment not available. Please check dependencies.",
                font=("Arial", 12),
                fg="red"
            )
            error_label.pack(expand=True, padx=20, pady=20)
            return
        
        # Create paned window for split view
        paned = ttk.PanedWindow(frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left pane: Script Editor
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=1)
        
        script_label = ttk.Label(left_frame, text="Script Editor", font=("Arial", 12, "bold"))
        script_label.pack(pady=5)
        
        self.script_editor = scrolledtext.ScrolledText(left_frame, height=25, wrap=tk.NONE)
        self.script_editor.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Insert default script template
        default_script = """# Trinity Framework Scripting Environment
# Access all Trinity modules here

from trinity.genetics import GeneTensor, MutationLikelihood, OTRGeneAnalyzer, OTRPlotGenerator
import numpy as np
import jax.numpy as jnp

# Example: Create and analyze a gene
gene = GeneTensor(length=100, context_dim=8)
gene.from_sequence("ATGC" * 25)

print(f"Gene tensor shape: {gene.tensor.shape}")
print(f"Gene norm: {gene.norm():.4f}")

# Example: Analyze mutation likelihood
analyzer = OTRGeneAnalyzer()
mut_data = analyzer.analyze_mutation_likelihood(gene)
print(f"Mean mutation likelihood: {mut_data['mean_likelihood']:.6f}")
"""
        self.script_editor.insert(1.0, default_script)
        
        # Script control buttons
        script_buttons = ttk.Frame(left_frame)
        script_buttons.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(script_buttons, text="Run Script", command=self.run_script).pack(side=tk.LEFT, padx=2)
        ttk.Button(script_buttons, text="Clear", command=lambda: self.script_editor.delete(1.0, tk.END)).pack(side=tk.LEFT, padx=2)
        ttk.Button(script_buttons, text="Save Script", command=self.save_script).pack(side=tk.LEFT, padx=2)
        ttk.Button(script_buttons, text="Load Script", command=self.load_script).pack(side=tk.LEFT, padx=2)
        
        # Right pane: REPL
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)
        
        repl_label = ttk.Label(right_frame, text="Interactive REPL", font=("Arial", 12, "bold"))
        repl_label.pack(pady=5)
        
        # REPL output area
        self.repl_output = scrolledtext.ScrolledText(right_frame, height=20, wrap=tk.WORD, state=tk.DISABLED)
        self.repl_output.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # REPL input area
        repl_input_frame = ttk.Frame(right_frame)
        repl_input_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(repl_input_frame, text=">>> ").pack(side=tk.LEFT)
        self.repl_input = ttk.Entry(repl_input_frame)
        self.repl_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        self.repl_input.bind('<Return>', lambda e: self.execute_repl())
        ttk.Button(repl_input_frame, text="Execute", command=self.execute_repl).pack(side=tk.LEFT, padx=2)
        
        # REPL control buttons
        repl_buttons = ttk.Frame(right_frame)
        repl_buttons.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(repl_buttons, text="Clear REPL", command=self.clear_repl).pack(side=tk.LEFT, padx=2)
        ttk.Button(repl_buttons, text="Show Variables", command=self.show_variables).pack(side=tk.LEFT, padx=2)
    
    def create_gene_analysis_tab(self):
        """Create gene analysis visualization tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Gene Analysis")
        
        if not TRINITY_AVAILABLE:
            error_label = tk.Label(
                frame,
                text=f"Trinity modules not available: {IMPORT_ERROR}",
                font=("Arial", 12),
                fg="red"
            )
            error_label.pack(expand=True, padx=20, pady=20)
            return
        
        # Input panel
        input_frame = ttk.LabelFrame(frame, text="Analysis Parameters", padding=10)
        input_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(input_frame, text="Gene Sequence:").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.analysis_sequence_var = tk.StringVar(value="ATGCATGCATGCATGCATGC")
        ttk.Entry(input_frame, textvariable=self.analysis_sequence_var, width=40).grid(row=0, column=1, padx=5, sticky=tk.W+tk.E)
        
        ttk.Label(input_frame, text="Gene Length:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.analysis_length_var = tk.StringVar(value="100")
        ttk.Entry(input_frame, textvariable=self.analysis_length_var, width=10).grid(row=1, column=1, padx=5, sticky=tk.W)
        
        ttk.Label(input_frame, text="Context Dimension:").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.analysis_context_var = tk.StringVar(value="8")
        ttk.Entry(input_frame, textvariable=self.analysis_context_var, width=10).grid(row=2, column=1, padx=5, sticky=tk.W)
        
        # Analysis type selection
        ttk.Label(input_frame, text="Analysis Type:").grid(row=3, column=0, sticky=tk.W, pady=5)
        analysis_frame = ttk.Frame(input_frame)
        analysis_frame.grid(row=3, column=1, padx=5, sticky=tk.W)
        
        self.analysis_mut_likelihood_var = tk.BooleanVar(value=True)
        self.analysis_hotspot_var = tk.BooleanVar(value=True)
        self.analysis_generational_var = tk.BooleanVar(value=False)
        self.analysis_norms_var = tk.BooleanVar(value=False)
        self.analysis_comprehensive_var = tk.BooleanVar(value=False)
        
        ttk.Checkbutton(analysis_frame, text="Mutation Likelihood", variable=self.analysis_mut_likelihood_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(analysis_frame, text="Hotspot Scores", variable=self.analysis_hotspot_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(analysis_frame, text="Generational Evolution", variable=self.analysis_generational_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(analysis_frame, text="Tensor Norms", variable=self.analysis_norms_var).pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(analysis_frame, text="Comprehensive", variable=self.analysis_comprehensive_var).pack(side=tk.LEFT, padx=5)
        
        # Button frame
        button_frame = ttk.Frame(input_frame)
        button_frame.grid(row=4, column=0, columnspan=2, pady=10)
        
        ttk.Button(button_frame, text="Generate Analysis", command=self.run_gene_analysis, width=20).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Export Plot", command=self.export_plot, width=15).pack(side=tk.LEFT, padx=5)
        
        # Plot display area
        plot_frame = ttk.LabelFrame(frame, text="Analysis Results", padding=10)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Canvas for matplotlib figure
        self.plot_canvas_frame = ttk.Frame(plot_frame)
        self.plot_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # Store current figure
        self.current_figure = None
    
    def create_linda_tab(self):
        """Create Linda AI Assistant tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Linda AI Assistant")
        
        if not LINDA_AVAILABLE:
            error_label = tk.Label(
                frame,
                text=f"Linda AI not available: {LINDA_ERROR}\n\nPlease install required dependencies:\npip install sentence-transformers duckduckgo-search",
                font=("Arial", 12),
                fg="red",
                justify=tk.LEFT
            )
            error_label.pack(expand=True, padx=20, pady=20)
            return
        
        # Initialize Linda AI
        try:
            # Initialize with Ollama
            ollama_model = "mistral"
            ollama_url = "http://localhost:11434"
            
            self.linda_ai = LindaAI(
                enable_web_search=True,
                enable_learning=True,
                ollama_model=ollama_model,
                ollama_url=ollama_url
            )
            
            # Create chat interface
            self.linda_chat = LindaChatInterface(frame, self.linda_ai)
            
            # Add control buttons
            control_frame = ttk.Frame(frame)
            control_frame.pack(fill=tk.X, padx=5, pady=5)
            
            ttk.Button(
                control_frame,
                text="Clear Chat",
                command=self.linda_chat.clear_chat
            ).pack(side=tk.LEFT, padx=5)
            
            ttk.Button(
                control_frame,
                text="Show Stats",
                command=self.show_linda_stats
            ).pack(side=tk.LEFT, padx=5)
            
            # Show Ollama status
            ollama_connected = hasattr(self.linda_ai, 'use_ollama') and self.linda_ai.use_ollama
            ollama_status = f"Ollama: {'Connected' if ollama_connected else 'Not connected'}"
            status_label = tk.Label(
                control_frame,
                text=ollama_status,
                font=("Arial", 8),
                fg="#2ecc71" if ollama_connected else "#e74c3c"
            )
            status_label.pack(side=tk.RIGHT, padx=5)
            
        except Exception as e:
            error_label = tk.Label(
                frame,
                text=f"Error initializing Linda AI: {str(e)}",
                font=("Arial", 12),
                fg="red"
            )
            error_label.pack(expand=True, padx=20, pady=20)
    
    def show_linda_stats(self):
        """Show Linda AI statistics."""
        if not LINDA_AVAILABLE or not hasattr(self, 'linda_ai'):
            return
        
        stats = self.linda_ai.get_stats()
        stats_text = f"""Linda AI Statistics
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Conversations: {stats.get('conversations', 0)}
Total Conversations (stored): {stats.get('total_conversations', 0)}
Learned Items: {stats.get('learned_items', 0)}

Linda is continuously learning from our conversations and web searches!
        """
        messagebox.showinfo("Linda AI Statistics", stats_text)
    
    def create_about_tab(self):
        """Create about tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="About")
        
        about_text = scrolledtext.ScrolledText(frame, wrap=tk.WORD)
        about_text.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        about_content = """
Trinity Framework v0.1.0
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

A production-ready computational framework for sequence-structure-intervention 
modeling based on Orthogonal Tensor Rotation (OTR) theory.

Mathematical Foundation:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

The framework models the relationship between:
• Genetic sequence information (sequence space H_S)
• Protein structural configurations (structure space H_P)
• Pathological perturbations (disease states as misaligned rotations)

Key Equations:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• Sequence Space: S ∈ H_S ⊂ R^n
• Structure Space: P ∈ H_P ⊂ R^{n×d}
• Folding Operator: Π_f : H_S → H_P
• Pathology: S_disease = Ω_d S_healthy
• Intervention: Ω_c ≈ Ω_d^{-1}

Inverse Design Problem:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

min_Ω_c L(Π_f(Ω_c Ω_d S_0), Π_f(S_0))

subject to operator norm bounds, sparsity constraints, and stability requirements.

Genetic OTR Features:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• Generational Rotations: Ω_f = R(n · θ₀) where θ₀ ≈ 42°
• Gene Tensors: G ∈ R^{4×L×D} (nucleotides × length × context)
• Mutation Likelihood: ||P_H · Ω_f · G||² / ||G||²
• Superfield: Ψ_f = Ω_f · (G + η H)

Technology Stack:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• Python 3.9+
• JAX for GPU acceleration and automatic differentiation
• NumPy, SciPy for numerical computations
• BioPython for biological data parsing
• Tkinter for GUI

License:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MIT License

For more information, see README.md
        """
        
        about_text.insert(tk.END, about_content)
        about_text.config(state=tk.DISABLED)
    
    # Action methods
    def run_sequence_structure(self):
        """Run sequence-structure modeling."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        self.update_status("Running sequence-structure modeling...")
        self.seq_struct_output.delete(1.0, tk.END)
        
        try:
            seq_dim = int(self.seq_dim_var.get())
            struct_dim = int(self.struct_dim_var.get())
            
            # Create spaces
            seq_space = SequenceSpace(dimension=seq_dim)
            struct_space = StructureSpace(dimension=struct_dim, geometric_dim=3)
            
            # Generate sequence
            np.random.seed(42)
            S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
            
            # Create folding operator
            folding_op = FoldingOperator(
                input_dim=seq_dim,
                output_dim=struct_dim,
                geometric_dim=3,
                linear=True
            )
            P_0 = folding_op.project(S_0)
            
            result = f"""Sequence-Structure Modeling Results
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Sequence Space: {seq_dim}D
Structure Space: {struct_dim}×3D

Sequence Statistics:
  Shape: {S_0.shape}
  Norm: {jnp.linalg.norm(S_0):.4f}
  Mean: {jnp.mean(S_0):.4f}
  Std: {jnp.std(S_0):.4f}

Structure Statistics:
  Shape: {P_0.shape}
  Norm: {jnp.linalg.norm(P_0):.4f}
  Mean: {jnp.mean(P_0):.4f}
  Std: {jnp.std(P_0):.4f}

Projection completed successfully!
            """
            
            self.seq_struct_output.insert(tk.END, result)
            self.update_status("Sequence-structure modeling completed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error running sequence-structure modeling: {str(e)}")
            self.update_status("Error occurred")
    
    def run_inverse_design(self):
        """Run inverse design optimization."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        self.update_status("Running inverse design optimization...")
        self.pathology_output.delete(1.0, tk.END)
        
        try:
            severity = float(self.pathology_severity_var.get())
            max_iter = int(self.max_iter_var.get())
            seq_dim = 64
            struct_dim = 32
            
            # Generate sequence
            np.random.seed(42)
            S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
            
            # Create folding operator
            folding_op = FoldingOperator(
                input_dim=seq_dim,
                output_dim=struct_dim,
                geometric_dim=3,
                linear=True
            )
            P_0 = folding_op.project(S_0)
            
            # Create pathology
            pathology = PathologyRotation(dimension=seq_dim, severity=severity)
            S_disease = pathology.apply(S_0)
            P_disease = folding_op.project(S_disease)
            
            deviation = jnp.linalg.norm(P_disease - P_0)
            
            # Import enhanced optimization components
            from trinity.evaluation.loss_functions import CombinedLoss, StructureNormRegularizationLoss
            from trinity.optimization.constraints import ConstraintManager, NormBoundConstraint
            
            # Create enhanced loss function with norm regularization to prevent norm explosion
            structure_norm_loss = StructureNormRegularizationLoss(lambda_norm=0.5)
            loss_function = CombinedLoss(
                alignment_weight=1.0,
                structure_weight=0.5,
                regularization_weight=0.1,
                structure_norm_weight=0.5,  # Enable norm regularization
                structure_norm_loss=structure_norm_loss,
            )
            
            # Create constraint manager with norm bounds
            constraint_manager = ConstraintManager()
            # Set norm bound based on healthy structure norm to prevent explosion
            healthy_norm_bound = float(jnp.linalg.norm(P_0)) * 2.5  # Allow up to 2.5x healthy norm
            constraint_manager.add_constraint(NormBoundConstraint(bound=healthy_norm_bound))
            
            # Use staged optimization based on user preference or severity
            use_staged = self.use_staged_var.get() if hasattr(self, 'use_staged_var') else (severity > 0.2)
            
            # Solve inverse design with enhanced configuration
            solver = InverseDesignSolver(
                loss_function=loss_function,
                constraint_manager=constraint_manager,
                max_iterations=max_iter,
                use_staged_optimization=use_staged,
                num_stages=5 if use_staged else 1,
                tolerance=1e-4,  # Slightly relaxed tolerance for better convergence
            )
            solution = solver.solve(
                sequence=S_0,
                pathology_rotation=pathology,
                folding_operator=folding_op,
                target_structure=P_0
            )
            
            P_restored = solution["intervened_structure"]
            restoration_error = jnp.linalg.norm(P_restored - P_0)
            improvement = deviation - restoration_error

            # Compute enhanced metrics
            healthy_norm = jnp.linalg.norm(P_0)
            diseased_norm = jnp.linalg.norm(P_disease)
            restored_norm = jnp.linalg.norm(P_restored)

            # Check for norm explosion
            norm_explosion = "YES" if restored_norm > diseased_norm else "NO"
            norm_change = ((restored_norm - healthy_norm) / healthy_norm) * 100

            # Determine success criteria
            norm_controlled = restored_norm <= healthy_norm_bound * 1.1
            deviation_improved = improvement > 0
            success = deviation_improved and norm_controlled
            
            # Generate recommendations
            if success:
                recommendation = "✅ Good: Norm controlled and deviation improved"
            elif not solution['converged']:
                recommendation = "⚠️  Consider: Increase iterations or use staged optimization"
            elif norm_explosion == 'YES':
                recommendation = "⚠️  Consider: Norm explosion - try stricter norm bound or staged optimization"
            else:
                recommendation = "⚠️  Consider: Adjust optimization parameters"
            
            # Generate analysis
            if success:
                analysis = "✅ SUCCESS: Deviation decreased and norm controlled"
            elif norm_explosion == 'YES':
                analysis = "❌ ISSUE: Norm explosion detected - structure norm exceeds healthy bounds"
            elif not solution['converged']:
                analysis = "❌ ISSUE: Optimization did not converge - try increasing iterations or using staged optimization"
            else:
                analysis = "⚠️  PARTIAL: Some improvement but optimization needs tuning"

            result = f"""Inverse Design Optimization Results
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Pathology Parameters:
  Severity: {severity}
  Dimension: {seq_dim}D

Structure Norms:
  Healthy: {healthy_norm:.4f}
  Diseased: {diseased_norm:.4f} (+{((diseased_norm-healthy_norm)/healthy_norm*100):.1f}%)
  Restored: {restored_norm:.4f} ({norm_change:+.1f}% vs healthy)
  Norm bound: {healthy_norm_bound:.4f} (2.5x healthy)
  Norm explosion: {norm_explosion}

Deviation Metrics:
  Initial deviation: {deviation:.4f}
  Final deviation: {restoration_error:.4f}
  Improvement: {improvement:.4f} ({improvement/deviation*100:.1f}% {'reduction' if improvement > 0 else 'increase'})

Optimization Results:
  Final loss: {solution['loss']:.6f}
  Iterations: {solution['iterations']} / {max_iter}
  Converged: {solution['converged']}
  Method: {'Staged (5 stages)' if use_staged else 'Direct'}
  Tolerance: 1e-4

Recommendations:
  {recommendation}

Analysis:
  {analysis}
            """
            
            self.pathology_output.insert(tk.END, result)
            self.update_status("Inverse design optimization completed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error running inverse design: {str(e)}")
            self.update_status("Error occurred")
    
    def run_mutation_likelihood(self):
        """Compute mutation likelihood."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        self.update_status("Computing mutation likelihood...")
        self.genetic_output.delete(1.0, tk.END)
        
        try:
            length = int(self.gene_length_var.get())
            context_dim = int(self.context_dim_var.get())
            generation = int(self.generation_var.get())
            sequence = self.sequence_var.get()
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=context_dim)
            context_data = np.random.randn(length, context_dim).astype(np.float32)
            gene.from_sequence(sequence * (length // len(sequence) + 1), context_data=context_data)
            
            # Create rotation
            rot = GenerationalOTRRotation(
                dimension=gene.tensor.size,
                generation=generation,
                theta_0=42.0 * np.pi / 180.0
            )
            
            # Compute mutation likelihood
            higgs_proj = HiggsProjection(dimension=gene.tensor.size, num_attractors=3)
            mut_likelihood = MutationLikelihood(higgs_projection=higgs_proj)
            mutation_prob = mut_likelihood.compute(
                gene_tensor=gene.tensor,
                rotation_operator=rot.get_matrix()
            )
            
            result = f"""Mutation Likelihood Analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Gene Parameters:
  Length: {length} bp
  Context dimension: {context_dim}
  Sequence: {sequence[:50]}...
  Generation: {generation}

Gene Tensor:
  Shape: {gene.tensor.shape}
  Norm: {gene.norm():.4f}

Rotation Operator:
  Generation: {generation}
  Rotation angle: {rot.get_rotation_angle():.4f} rad ({rot.get_rotation_angle() * 180 / np.pi:.1f}°)

Mutation Likelihood:
  Probability: {mutation_prob:.6f}
  Interpretation: {'High' if mutation_prob > 0.01 else 'Low'} mutation risk
            """
            
            self.genetic_output.insert(tk.END, result)
            self.update_status("Mutation likelihood computed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error computing mutation likelihood: {str(e)}")
            self.update_status("Error occurred")
    
    def run_superfield(self):
        """Create superfield representation."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        self.update_status("Creating superfield representation...")
        self.genetic_output.delete(1.0, tk.END)
        
        try:
            length = int(self.gene_length_var.get())
            context_dim = int(self.context_dim_var.get())
            sequence = self.sequence_var.get()
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=context_dim)
            context_data = np.random.randn(length, context_dim).astype(np.float32)
            gene.from_sequence(sequence * (length // len(sequence) + 1), context_data=context_data)
            
            # Create histone patterns
            histone_patterns = np.random.randn(*gene.tensor.shape).astype(np.float32) * 0.1
            
            # Create superfield
            superfield = SuperfieldRepresentation(
                gene_tensor=gene,
                histone_patterns=histone_patterns,
                eta=0.3
            )
            psi = superfield.compute_superfield()
            
            result = f"""Superfield Representation
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Gene Tensor:
  Shape: {gene.tensor.shape}
  Norm: {gene.norm():.4f}

Histone Patterns:
  Shape: {histone_patterns.shape}
  Norm: {jnp.linalg.norm(histone_patterns):.4f}
  Epigenetic scaling (η): 0.3

Superfield (Ψ_f = Ω_f · (G + η H)):
  Shape: {psi.shape}
  Norm: {jnp.linalg.norm(psi):.4f}
  Epigenetic contribution norm: {jnp.linalg.norm(superfield.get_epigenetic_contribution()):.4f}

Superfield successfully created!
            """
            
            self.genetic_output.insert(tk.END, result)
            self.update_status("Superfield representation created")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error creating superfield: {str(e)}")
            self.update_status("Error occurred")
    
    def run_hotspot_detection(self):
        """Run mutation hotspot detection."""
        if not MOLECULAR_DESIGN_AVAILABLE or self.hotspot_detector is None:
            self.molecular_output.insert(tk.END, "Error: Molecular design module not available\n")
            return
        
        try:
            self.update_status("Detecting mutation hotspots...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Mutation Hotspot Detection\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            
            # Detect hotspots
            delta_g = self.hotspot_detector.detect(gene, generation=1)
            scores = self.hotspot_detector.get_hotspot_scores(gene, generation=1)
            
            # Get top hotspots
            from trinity.molecular import TargetRegionSelector
            selector = TargetRegionSelector(self.hotspot_detector)
            targets = selector.select_targets(gene, top_k=int(self.mol_topk_var.get()))
            
            # Display results
            self.molecular_output.insert(tk.END, f"Gene Length: {length}\n")
            self.molecular_output.insert(tk.END, f"Sequence: {sequence[:50]}...\n\n")
            self.molecular_output.insert(tk.END, f"Mutation Tensor Shape: {delta_g.shape}\n")
            self.molecular_output.insert(tk.END, f"Hotspot Scores Shape: {scores.shape}\n\n")
            self.molecular_output.insert(tk.END, f"Top {len(targets)} Hotspots:\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            
            for i, target in enumerate(targets[:10], 1):
                self.molecular_output.insert(tk.END, 
                    f"{i}. Locus {target['locus_index']}: Score = {target['score']:.4f}\n")
            
            self.update_status("Hotspot detection completed")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in hotspot detection")
    
    def run_molecular_design(self):
        """Run molecular design pipeline."""
        if not MOLECULAR_DESIGN_AVAILABLE or self.molecular_pipeline is None:
            self.molecular_output.insert(tk.END, "Error: Molecular design pipeline not available\n")
            return
        
        try:
            self.update_status("Designing therapeutic molecule...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Molecular Design Pipeline\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            strategy = self.mol_strategy_var.get()
            top_k = int(self.mol_topk_var.get())
            urgency = self.mol_urgency_var.get()
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            
            # Run design pipeline
            result = self.molecular_pipeline.design_therapeutic(
                gene_tensor=gene,
                strategy=strategy,
                top_k_hotspots=top_k,
                urgency=urgency,
            )
            
            # Display results
            self.molecular_output.insert(tk.END, f"Strategy: {result['strategy']}\n")
            self.molecular_output.insert(tk.END, f"Targets Found: {len(result['targets'])}\n\n")
            
            self.molecular_output.insert(tk.END, "Effectiveness Metrics:\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            eff = result['effectiveness']
            self.molecular_output.insert(tk.END, f"  Effectiveness: {eff['effectiveness']:.6f}\n")
            self.molecular_output.insert(tk.END, f"  Weighted Binding Score: {eff['weighted_binding_score']:.4f}\n\n")
            
            self.molecular_output.insert(tk.END, "Safety Metrics:\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            safety = result['safety']
            self.molecular_output.insert(tk.END, f"  Safety Score: {safety['safety_score']:.4f}\n")
            self.molecular_output.insert(tk.END, f"  Selectivity: {safety['selectivity']:.4f}\n")
            self.molecular_output.insert(tk.END, f"  Target Binding: {safety['target_binding']:.4f}\n\n")
            
            self.molecular_output.insert(tk.END, "Timing Information:\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            timing = result['timing']
            self.molecular_output.insert(tk.END, f"  Optimal Timing: {timing['optimal_timing']:.2f} hours\n")
            if timing.get('decay_timing'):
                self.molecular_output.insert(tk.END, f"  Decay Timing: {timing['decay_timing']:.2f} hours\n")
            
            self.molecular_output.insert(tk.END, f"\nMolecule Shape: {result['molecule'].tensor.shape}\n")
            self.molecular_output.insert(tk.END, f"Molecule Norm: {result['molecule'].norm():.4f}\n")
            
            # Store molecule for structure viewing
            self.last_molecule = result['molecule']
            self.last_molecule_type = result['strategy'] if result['strategy'] != 'isotope_decay' else 'scaffold'
            
            # Generate and display IUPAC name with QM validation
            try:
                structure_dict = result['molecule'].get_structure_dict(skeletal_type=self.last_molecule_type or "scaffold")
                hotspot_positions = None
                if 'targets' in result and result['targets']:
                    hotspot_positions = [t.get('position') for t in result['targets'] if t.get('position') is not None]
                
                success, iupac_name, error_msg = self._generate_iupac_safely(
                    result['molecule'], structure_dict, hotspot_positions, self.last_molecule_type or "scaffold"
                )
                
                if success:
                    self.molecular_output.insert(tk.END, f"\n\nIUPAC Name: {iupac_name}\n")
                    self.molecular_output.insert(tk.END, f"SMILES: {result['molecule'].to_smiles()}\n")
                else:
                    self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                    messagebox.showerror("STOUT 不可用", "无法生成 IUPAC 名称。\n\n请使用启动脚本重新运行：./run.sh")
                
            except Exception as e:
                self.molecular_output.insert(tk.END, f"\nNote: Could not generate IUPAC name: {e}\n")
                import traceback
                self.molecular_output.insert(tk.END, traceback.format_exc())
            
            self.update_status("Molecular design completed")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in molecular design")
    
    def run_skeletal_generation(self):
        """Generate skeletal molecule."""
        if not MOLECULAR_DESIGN_AVAILABLE or self.skeletal_generator is None:
            self.molecular_output.insert(tk.END, "Error: Skeletal generator not available\n")
            return
        
        try:
            self.update_status("Generating skeletal molecule...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Skeletal Molecule Generation\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            
            # Generate skeletal molecule
            result = self.skeletal_generator.generate_counteraction_molecule(
                target_dna=gene,
                target_sequence=None,
                counteraction_type="neutralize",
            )
            
            # Display results
            self.molecular_output.insert(tk.END, f"Counteraction Type: {result['counteraction_type']}\n")
            self.molecular_output.insert(tk.END, f"Target Locus: {result['target_region']['locus_index']}\n")
            self.molecular_output.insert(tk.END, f"Binding Score: {result['binding_score']:.4f}\n")
            self.molecular_output.insert(tk.END, f"Effectiveness: {result['effectiveness']:.4f}\n\n")
            
            molecule = result['molecule']
            self.molecular_output.insert(tk.END, f"Molecule Properties:\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            self.molecular_output.insert(tk.END, f"  Atoms: {molecule.num_atoms}\n")
            self.molecular_output.insert(tk.END, f"  Features: {molecule.num_features}\n")
            self.molecular_output.insert(tk.END, f"  Conformations: {molecule.num_conformations}\n")
            self.molecular_output.insert(tk.END, f"  Norm: {molecule.norm():.4f}\n")
            
            # Store molecule for viewing
            self.last_molecule = molecule
            self.last_molecule_type = "minimal_binder"
            
            # Generate and display IUPAC name
            try:
                structure_dict = molecule.get_structure_dict(skeletal_type="minimal_binder")
                hotspot_positions = None
                if 'target_region' in result and result['target_region'].get('locus_index') is not None:
                    hotspot_positions = [result['target_region']['locus_index']]
                
                success, iupac_name, error_msg = self._generate_iupac_safely(
                    molecule, structure_dict, hotspot_positions, "minimal_binder"
                )
                
                if success:
                    self.molecular_output.insert(tk.END, f"\nIUPAC Name: {iupac_name}\n")
                    self.molecular_output.insert(tk.END, f"SMILES: {molecule.to_smiles()}\n")
                else:
                    self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                    messagebox.showerror("STOUT 不可用", "无法生成 IUPAC 名称。\n\n请使用启动脚本重新运行：./run.sh")
                
            except Exception as e:
                self.molecular_output.insert(tk.END, f"\nNote: Could not generate IUPAC name: {e}\n")
                import traceback
                self.molecular_output.insert(tk.END, traceback.format_exc())
            
            self.update_status("Skeletal molecule generation completed")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in skeletal generation")
    
    def run_cross_linker_design(self):
        """Design cross-linker molecule."""
        if not MOLECULAR_DESIGN_AVAILABLE or self.hotspot_detector is None:
            self.molecular_output.insert(tk.END, "Error: Molecular design module not available\n")
            return
        
        try:
            self.update_status("Designing cross-linker...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Cross-Linker Design\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            
            # Create gene tensor and detect hotspot
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            delta_g = self.hotspot_detector.detect(gene)
            
            # Design cross-linker
            designer = CrossLinkerDesigner()
            result = designer.design_cross_linker(delta_g, num_atoms=25)
            
            # Display results
            self.molecular_output.insert(tk.END, f"Cross-Linker Designed\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            self.molecular_output.insert(tk.END, f"Effectiveness: {result['effectiveness']['effectiveness']:.4f}\n")
            self.molecular_output.insert(tk.END, f"Reactivity: {result['reactivity'][:5]}...\n")
            self.molecular_output.insert(tk.END, f"Molecule Atoms: {result['molecule'].num_atoms}\n")
            
            # Store molecule for viewing
            self.last_molecule = result['molecule']
            self.last_molecule_type = "scaffold"
            
            # Generate and display IUPAC name
            try:
                structure_dict = result['molecule'].get_structure_dict(skeletal_type="scaffold")
                hotspot_positions = None
                
                success, iupac_name, error_msg = self._generate_iupac_safely(
                    result['molecule'], structure_dict, hotspot_positions, "scaffold"
                )
                
                if success:
                    self.molecular_output.insert(tk.END, f"\nIUPAC Name: {iupac_name}\n")
                    self.molecular_output.insert(tk.END, f"SMILES: {result['molecule'].to_smiles()}\n")
                else:
                    self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                    messagebox.showerror("STOUT 不可用", "无法生成 IUPAC 名称。\n\n请使用启动脚本重新运行：./run.sh")
                
            except Exception as e:
                self.molecular_output.insert(tk.END, f"\nNote: Could not generate IUPAC name: {e}\n")
                import traceback
                self.molecular_output.insert(tk.END, traceback.format_exc())
            
            self.update_status("Cross-linker design completed")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in cross-linker design")
    
    def run_isotope_design(self):
        """Design isotope carrier."""
        if not MOLECULAR_DESIGN_AVAILABLE or self.hotspot_detector is None:
            self.molecular_output.insert(tk.END, "Error: Molecular design module not available\n")
            return
        
        # Check if GeneTensor is available
        if not TRINITY_AVAILABLE:
            self.molecular_output.insert(tk.END, f"Error: Trinity modules not available: {IMPORT_ERROR}\n")
            self.molecular_output.insert(tk.END, "Please ensure all dependencies are installed, including scikit-learn.\n")
            return
        
        try:
            self.update_status("Designing isotope carrier...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Isotope Carrier Design\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            
            # Create gene tensor and detect hotspot
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            delta_g = self.hotspot_detector.detect(gene)
            
            # Design isotope carrier
            designer = IsotopeCarrierDesigner()
            result = designer.design_isotope_carrier(delta_g, isotope_type="I-131", num_atoms=18)
            
            # Display results
            self.molecular_output.insert(tk.END, f"Isotope Carrier Designed\n")
            self.molecular_output.insert(tk.END, "-" * 60 + "\n")
            self.molecular_output.insert(tk.END, f"Isotope Type: {result['isotope_type']}\n")
            self.molecular_output.insert(tk.END, f"Half-Life: {result['half_life']:.2f} hours\n")
            self.molecular_output.insert(tk.END, f"Optimal Timing: {result['optimal_timing']:.2f} hours\n")
            if result.get('decay_timing'):
                self.molecular_output.insert(tk.END, f"Decay Timing: {result['decay_timing']:.2f} hours\n")
            self.molecular_output.insert(tk.END, f"Effectiveness: {result['effectiveness']['effectiveness']:.4f}\n")
            
            # Store molecule for viewing
            self.last_molecule = result['molecule']
            self.last_molecule_type = "scaffold"
            
            # Generate and display IUPAC name
            try:
                success, iupac_name, error_msg = self._generate_iupac_safely(
                    result['molecule'],
                    result['molecule'].get_structure_dict(skeletal_type="scaffold"),
                    None,
                    "scaffold"
                )
                
                if success:
                    self.molecular_output.insert(tk.END, f"\nIUPAC Name: {iupac_name}\n")
                    self.molecular_output.insert(tk.END, f"SMILES: {result['molecule'].to_smiles()}\n")
                else:
                    self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                    messagebox.showerror("STOUT 不可用", "无法生成 IUPAC 名称。\n\n请使用启动脚本重新运行：./run.sh")
                
            except Exception as e:
                self.molecular_output.insert(tk.END, f"\nNote: Could not generate IUPAC name: {e}\n")
                import traceback
                self.molecular_output.insert(tk.END, traceback.format_exc())
            
            self.update_status("Isotope carrier design completed")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in isotope carrier design")
    
    def run_complete_pipeline(self):
        """Run complete molecular design pipeline."""
        # Try genetics module first, then fall back to molecular module
        try:
            from trinity.genetics import (
                GeneTensor as GeneticsGeneTensor,
                MolecularOptimizationPipeline,
                GeneticsMoleculeTensor,
            )
            use_genetics_module = True
        except ImportError:
            use_genetics_module = False
        
        if not use_genetics_module and (not MOLECULAR_DESIGN_AVAILABLE or self.molecular_pipeline is None):
            self.molecular_output.insert(tk.END, "Error: Molecular design pipeline not available\n")
            return
        
        try:
            self.update_status("Running complete pipeline...")
            self.molecular_output.delete(1.0, tk.END)
            self.molecular_output.insert(tk.END, "Complete Molecular Design Pipeline\n")
            self.molecular_output.insert(tk.END, "=" * 60 + "\n\n")
            
            # Get parameters
            sequence = self.mol_sequence_var.get()
            length = int(self.mol_length_var.get())
            strategy = self.mol_strategy_var.get()
            top_k = int(self.mol_topk_var.get())
            urgency = self.mol_urgency_var.get()
            
            # Use genetics module if available
            if use_genetics_module:
                self.molecular_output.insert(tk.END, "Using Genetics Module Pipeline\n")
                self.molecular_output.insert(tk.END, "-" * 60 + "\n\n")
                
                # Create gene tensor with rank-4 support
                gene = GeneticsGeneTensor(length=length, context_dim=8, environment_dim=4)
                gene.from_sequence(sequence)
                
                # Run optimization pipeline
                pipeline = MolecularOptimizationPipeline()
                
                # Map strategy names
                strategy_map = {
                    "auto": "binding",
                    "cross_linker": "crosslink",
                    "isotope": "isotope",
                }
                genetics_strategy = strategy_map.get(strategy, "binding")
                
                result = pipeline.optimize(
                    gene_tensor=gene,
                    initial_molecule=None,
                    top_k=top_k,
                    max_iterations=50,
                    strategy=genetics_strategy,
                )
                
                # Display results
                self.molecular_output.insert(tk.END, f"Optimization Results:\n")
                self.molecular_output.insert(tk.END, "-" * 60 + "\n")
                self.molecular_output.insert(tk.END, f"Strategy: {result['strategy']}\n")
                self.molecular_output.insert(tk.END, f"Effectiveness: {result['effectiveness']:.6f}\n")
                self.molecular_output.insert(tk.END, f"Number of Hotspots: {len(result['hotspots'])}\n")
                self.molecular_output.insert(tk.END, f"\nTop 5 Hotspots:\n")
                for i, (pos, score) in enumerate(result['hotspots'][:5]):
                    self.molecular_output.insert(tk.END, f"  {i+1}. Position {pos}: score = {score:.4f}\n")
                
                if result.get('decay_time'):
                    self.molecular_output.insert(tk.END, f"\nDecay Time: {result['decay_time']:.2f}\n")
                
                self.molecular_output.insert(tk.END, f"\nBinding Scores: {[f'{s:.4f}' for s in result['binding_scores'][:5]]}\n")
                
                # Store molecule
                self.last_molecule = result['optimized_molecule']
                self.last_molecule_type = "scaffold"
                
                # Generate and display IUPAC name
                try:
                    # For genetics module molecule, we need to convert to structure dict
                    # Since GeneticsMoleculeTensor might have different structure, try to get atoms/bonds
                    try:
                        structure_dict = result['optimized_molecule'].get_structure_dict(skeletal_type="scaffold")
                    except:
                        # Fallback: create minimal structure dict
                        structure_dict = {
                            'atoms': ['C'] * result['optimized_molecule'].num_atoms,
                            'bonds': [(i, i+1) for i in range(result['optimized_molecule'].num_atoms - 1)]
                        }
                    
                    # Get hotspot positions from result
                    hotspot_positions = [pos for pos, score in result['hotspots']]
                    
                    success, iupac_name, error_msg = self._generate_iupac_safely(
                        result['optimized_molecule'], structure_dict, hotspot_positions, "scaffold"
                    )
                    
                    if success:
                        self.molecular_output.insert(tk.END, f"\nIUPAC Name: {iupac_name}\n")
                    else:
                        self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                        messagebox.showerror("STOUT 不可用", "无法生成 IUPAC 名称。\n\n请使用启动脚本重新运行：./run.sh")
                    
                except Exception as e:
                    self.molecular_output.insert(tk.END, f"\nNote: Could not generate IUPAC name: {e}\n")
                    import traceback
                    self.molecular_output.insert(tk.END, traceback.format_exc())
                
                self.update_status("Genetics module pipeline completed")
                return
            
            # Fall back to molecular module
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=8)
            gene.from_sequence(sequence)
            
            # Run complete pipeline
            self.molecular_output.insert(tk.END, "Step 1: Mutation Prediction...\n")
            delta_g = self.molecular_pipeline.step1_mutation_prediction(gene)
            self.molecular_output.insert(tk.END, f"  ✓ Mutation tensor shape: {delta_g.shape}\n\n")
            
            self.molecular_output.insert(tk.END, "Step 2: Target Selection...\n")
            targets = self.molecular_pipeline.step2_target_selection(gene, delta_g, top_k)
            self.molecular_output.insert(tk.END, f"  ✓ Found {len(targets)} targets\n\n")
            
            self.molecular_output.insert(tk.END, "Step 3: Molecule Generation...\n")
            molecule = self.molecular_pipeline.step3_molecule_generation(strategy=strategy)
            self.molecular_output.insert(tk.END, f"  ✓ Molecule atoms: {molecule.num_atoms}\n\n")
            
            self.molecular_output.insert(tk.END, "Step 4: OTR Alignment...\n")
            delta_g_list = [t['delta_g'] for t in targets]
            alignment = self.molecular_pipeline.step4_otr_alignment(molecule, delta_g_list)
            self.molecular_output.insert(tk.END, f"  ✓ Binding score: {alignment['binding_score']:.4f}\n\n")
            
            self.molecular_output.insert(tk.END, "Step 5: Temporal Optimization...\n")
            timing = self.molecular_pipeline.step5_temporal_optimization(gene, delta_g_list[0], alignment['molecule'])
            self.molecular_output.insert(tk.END, f"  ✓ Optimal timing: {timing['optimal_timing']:.2f} hours\n\n")
            
            self.molecular_output.insert(tk.END, "Step 6: Effectiveness Evaluation...\n")
            effectiveness = self.molecular_pipeline.step6_effectiveness_evaluation(alignment['molecule'], delta_g_list)
            self.molecular_output.insert(tk.END, f"  ✓ Effectiveness: {effectiveness['effectiveness']:.6f}\n\n")
            
            self.molecular_output.insert(tk.END, "=" * 60 + "\n")
            self.molecular_output.insert(tk.END, "Pipeline Complete!\n")
            self.molecular_output.insert(tk.END, f"Final Effectiveness: {effectiveness['effectiveness']:.6f}\n")
            self.molecular_output.insert(tk.END, f"Weighted Binding Score: {effectiveness['weighted_binding_score']:.4f}\n")
            
            self.update_status("Complete pipeline finished")
            
        except Exception as e:
            self.molecular_output.insert(tk.END, f"\nError: {str(e)}\n")
            import traceback
            self.molecular_output.insert(tk.END, traceback.format_exc())
            self.update_status("Error in complete pipeline")
    
    def view_last_structure(self):
        """View the last generated molecular structure IUPAC name."""
        if self.last_molecule is None:
            self.molecular_output.insert(tk.END, "\nNo structure available. Please run a design first.\n")
            return
        
        try:
            structure_dict = self.last_molecule.get_structure_dict(skeletal_type=self.last_molecule_type or "scaffold")
            
            success, iupac_name, error_msg = self._generate_iupac_safely(
                self.last_molecule, structure_dict, None, self.last_molecule_type or "scaffold"
            )
            
            if success:
                self.molecular_output.insert(tk.END, f"\n{'='*60}\n")
                self.molecular_output.insert(tk.END, f"Last Generated Molecule:\n")
                self.molecular_output.insert(tk.END, f"IUPAC Name: {iupac_name}\n")
                self.molecular_output.insert(tk.END, f"SMILES: {self.last_molecule.to_smiles()}\n")
                self.molecular_output.insert(tk.END, f"{'='*60}\n")
            else:
                self.molecular_output.insert(tk.END, f"\n{error_msg}\n")
                messagebox.showerror("STOUT 不可用", f"无法生成 IUPAC 名称。\n\n{error_msg}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Could not generate IUPAC name: {e}")
    
    def run_evolution(self):
        """Run evolution simulation."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        self.update_status("Running evolution simulation...")
        self.simulation_output.delete(1.0, tk.END)
        
        try:
            num_steps = int(self.time_steps_var.get())
            seq_dim = 48
            struct_dim = 24
            
            np.random.seed(42)
            S_0 = jnp.array(np.random.randn(seq_dim).astype(np.float32))
            
            folding_op = FoldingOperator(
                input_dim=seq_dim,
                output_dim=struct_dim,
                geometric_dim=3,
                linear=True
            )
            
            pathology = PathologyRotation(dimension=seq_dim, severity=0.4)
            
            # Simulate evolution
            from trinity.simulation import HealthyToDiseaseScenario
            
            scenario = HealthyToDiseaseScenario(
                initial_sequence=S_0,
                pathology_rotation=pathology,
                folding_operator=folding_op
            )
            
            results = scenario.simulate(transition_time=0.5)
            
            initial_struct = results["initial_structure"]
            final_struct = results["final_structure"]
            deviation = jnp.linalg.norm(final_struct - initial_struct)
            
            result = f"""Evolution Simulation Results
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Simulation Parameters:
  Time steps: {num_steps}
  Sequence dimension: {seq_dim}D
  Structure dimension: {struct_dim}×3D

Initial State:
  Sequence norm: {jnp.linalg.norm(S_0):.4f}
  Structure norm: {jnp.linalg.norm(initial_struct):.4f}

Final State (after pathology):
  Structure norm: {jnp.linalg.norm(final_struct):.4f}
  Total deviation: {deviation:.4f}

Evolution trajectory computed successfully!
            """
            
            self.simulation_output.insert(tk.END, result)
            self.update_status("Evolution simulation completed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error running evolution simulation: {str(e)}")
            self.update_status("Error occurred")
    
    def update_status(self, message):
        """Update status bar."""
        self.status_bar.config(text=message)
        self.root.update_idletasks()
    
    def new_project(self):
        """Create new project."""
        messagebox.showinfo("New Project", "New project functionality coming soon!")
    
    def open_project(self):
        """Open project."""
        messagebox.showinfo("Open Project", "Open project functionality coming soon!")
    
    def save_results(self):
        """Save results."""
        messagebox.showinfo("Save Results", "Save results functionality coming soon!")
    
    def run_example(self):
        """Run example."""
        messagebox.showinfo("Run Example", "Check the examples/ directory for example scripts!")
    
    def clear_all(self):
        """Clear all outputs."""
        for i in range(self.notebook.index("end")):
            tab = self.notebook.nametowidget(self.notebook.tabs()[i])
            for widget in tab.winfo_children():
                if isinstance(widget, scrolledtext.ScrolledText):
                    widget.delete(1.0, tk.END)
        self.update_status("All outputs cleared")
    
    def show_docs(self):
        """Show documentation."""
        messagebox.showinfo("Documentation", "See README.md for full documentation!")
    
    def show_structure_window(self, structure_img: Image.Image, molecule: MoleculeTensor):
        """
        Show molecular structure IUPAC name in a separate window.
        
        Args:
            structure_img: PIL Image of structure (deprecated, kept for compatibility)
            molecule: Molecule tensor
        """
        try:
            from trinity.molecular.iupac_naming import IUPACNameGenerator
            
            # Create new window
            structure_window = tk.Toplevel(self.root)
            structure_window.title("Molecular Structure - IUPAC Name")
            structure_window.geometry("600x400")
            
            # Get structure info
            try:
                structure_dict = molecule.get_structure_dict(
                    self.last_molecule_type or "scaffold"
                )
            except Exception:
                try:
                    structure_dict = molecule.get_structure_dict()
                except Exception:
                    structure_dict = {
                        'smiles': molecule.to_smiles() if hasattr(molecule, 'to_smiles') else 'N/A',
                        'atoms': [],
                        'bonds': [],
                        'num_atoms': molecule.num_atoms,
                        'num_bonds': 0
                    }
            
            # Generate IUPAC name
            generator = IUPACNameGenerator()
            iupac_name = generator.generate_iupac_name(
                molecule,
                structure_dict.get('atoms', []),
                structure_dict.get('bonds', []),
                hotspot_positions=None,
                skeletal_type=self.last_molecule_type or "scaffold"
            )
            
            # Display structure information
            info_frame = ttk.Frame(structure_window)
            info_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            
            info_text = scrolledtext.ScrolledText(info_frame, height=15, wrap=tk.WORD)
            info_text.pack(fill=tk.BOTH, expand=True)
            
            info_text.insert(tk.END, "Molecular Structure Information\n")
            info_text.insert(tk.END, "=" * 50 + "\n\n")
            
            # Safely access dictionary keys with defaults
            smiles = structure_dict.get('smiles', molecule.to_smiles() if hasattr(molecule, 'to_smiles') else 'N/A')
            atoms = structure_dict.get('atoms', [])
            bonds = structure_dict.get('bonds', [])
            num_atoms = structure_dict.get('num_atoms', molecule.num_atoms)
            num_bonds = structure_dict.get('num_bonds', len(bonds))
            
            info_text.insert(tk.END, f"IUPAC Name: {iupac_name}\n\n")
            info_text.insert(tk.END, f"SMILES: {smiles}\n\n")
            info_text.insert(tk.END, f"Atoms: {atoms}\n")
            info_text.insert(tk.END, f"Number of Atoms: {num_atoms}\n")
            info_text.insert(tk.END, f"Number of Bonds: {num_bonds}\n\n")
            info_text.insert(tk.END, f"Bonds: {bonds}\n")
            
            info_text.config(state=tk.DISABLED)  # Make read-only
            
            # Close button
            ttk.Button(structure_window, text="Close", 
                      command=structure_window.destroy).pack(pady=10)
            
        except Exception as e:
            # Better error handling
            import traceback
            error_msg = f"Error displaying structure: {str(e)}\n\n{traceback.format_exc()}"
            print(error_msg)  # Print to console for debugging
            messagebox.showerror("Error", f"Could not display structure details.\n\nError: {str(e)}\n\nStructure image was generated successfully.")
    
    def run_script(self):
        """Execute script from script editor."""
        if self.script_executor is None:
            messagebox.showerror("Error", "Script executor not available")
            return
        
        script_code = self.script_editor.get(1.0, tk.END).strip()
        if not script_code:
            return
        
        self.update_status("Executing script...")
        
        def execute_callback(result):
            """Callback to display results."""
            if result['success']:
                output = result['output']
                if result['result'] is not None:
                    output += f"\nResult: {result['result']}"
                self.repl_output.config(state=tk.NORMAL)
                self.repl_output.insert(tk.END, f"Script Output:\n{output}\n{'='*60}\n")
                self.repl_output.config(state=tk.DISABLED)
                self.repl_output.see(tk.END)
                self.update_status("Script executed successfully")
            else:
                error_msg = f"Error: {result['error']}\n"
                if result['traceback']:
                    error_msg += f"Traceback:\n{result['traceback']}\n"
                self.repl_output.config(state=tk.NORMAL)
                self.repl_output.insert(tk.END, f"Script Error:\n{error_msg}\n{'='*60}\n")
                self.repl_output.config(state=tk.DISABLED)
                self.repl_output.see(tk.END)
                self.update_status("Script execution failed")
        
        # Execute in thread-safe manner
        threading.Thread(
            target=lambda: self.script_executor.execute(script_code, execute_callback),
            daemon=True
        ).start()
    
    def execute_repl(self):
        """Execute REPL command."""
        if self.repl is None:
            return
        
        command = self.repl_input.get().strip()
        if not command:
            return
        
        self.repl_input.delete(0, tk.END)
        
        # Execute command
        result = self.repl.execute_line(command)
        
        # Display result
        self.repl_output.config(state=tk.NORMAL)
        self.repl_output.insert(tk.END, f">>> {command}\n")
        
        if result['success']:
            if result['output']:
                self.repl_output.insert(tk.END, f"{result['output']}\n")
        else:
            error_msg = f"Error: {result['error']}\n"
            if result.get('traceback'):
                error_msg += f"{result['traceback']}\n"
            self.repl_output.insert(tk.END, error_msg)
        
        self.repl_output.config(state=tk.DISABLED)
        self.repl_output.see(tk.END)
    
    def clear_repl(self):
        """Clear REPL output."""
        self.repl_output.config(state=tk.NORMAL)
        self.repl_output.delete(1.0, tk.END)
        self.repl_output.config(state=tk.DISABLED)
    
    def show_variables(self):
        """Show variables in namespace."""
        if self.repl is None:
            return
        
        namespace = self.repl.get_namespace()
        # Filter out builtins and imports
        user_vars = {k: v for k, v in namespace.items() 
                    if not k.startswith('__') and k not in ['np', 'jnp', 'plt']}
        
        var_text = "Variables in namespace:\n" + "="*60 + "\n"
        for name, value in user_vars.items():
            var_type = type(value).__name__
            var_repr = str(value)[:100]  # Limit length
            if len(str(value)) > 100:
                var_repr += "..."
            var_text += f"{name}: {var_type} = {var_repr}\n"
        
        self.repl_output.config(state=tk.NORMAL)
        self.repl_output.insert(tk.END, var_text + "\n")
        self.repl_output.config(state=tk.DISABLED)
        self.repl_output.see(tk.END)
    
    def save_script(self):
        """Save script to file."""
        filename = filedialog.asksaveasfilename(
            defaultextension=".py",
            filetypes=[("Python files", "*.py"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, 'w') as f:
                    f.write(self.script_editor.get(1.0, tk.END))
                messagebox.showinfo("Success", f"Script saved to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save script: {e}")
    
    def load_script(self):
        """Load script from file."""
        filename = filedialog.askopenfilename(
            filetypes=[("Python files", "*.py"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, 'r') as f:
                    content = f.read()
                self.script_editor.delete(1.0, tk.END)
                self.script_editor.insert(1.0, content)
                messagebox.showinfo("Success", f"Script loaded from {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not load script: {e}")
    
    def run_gene_analysis(self):
        """Run gene analysis and generate plots."""
        if not TRINITY_AVAILABLE:
            messagebox.showerror("Error", f"Trinity modules not available: {IMPORT_ERROR}")
            return
        
        try:
            import matplotlib.pyplot as plt
            from trinity.genetics.visualization import OTRGeneAnalyzer, OTRPlotGenerator
            
            self.update_status("Running gene analysis...")
            
            # Get parameters
            sequence = self.analysis_sequence_var.get()
            length = int(self.analysis_length_var.get())
            context_dim = int(self.analysis_context_var.get())
            
            # Create gene tensor
            gene = GeneTensor(length=length, context_dim=context_dim)
            context_data = np.random.randn(length, context_dim).astype(np.float32)
            gene.from_sequence(sequence * (length // len(sequence) + 1), context_data=context_data)
            
            # Initialize analyzer and plotter
            analyzer = OTRGeneAnalyzer()
            plotter = OTRPlotGenerator()
            
            # Clear previous plot
            for widget in self.plot_canvas_frame.winfo_children():
                widget.destroy()
            
            # Generate plots based on selection
            if self.analysis_comprehensive_var.get():
                # Comprehensive analysis
                fig = plotter.plot_comprehensive_analysis(gene)
                self.current_figure = fig
            else:
                # Individual plots
                num_plots = sum([
                    self.analysis_mut_likelihood_var.get(),
                    self.analysis_hotspot_var.get(),
                    self.analysis_generational_var.get(),
                    self.analysis_norms_var.get(),
                ])
                
                if num_plots == 0:
                    messagebox.showwarning("Warning", "Please select at least one analysis type")
                    return
                
                # Create subplot grid
                rows = (num_plots + 1) // 2
                cols = 2 if num_plots > 1 else 1
                fig, axes = plt.subplots(rows, cols, figsize=(14, 6*rows))
                
                if num_plots == 1:
                    axes = [axes]
                else:
                    axes = axes.flatten()
                
                plot_idx = 0
                
                if self.analysis_mut_likelihood_var.get():
                    mut_data = analyzer.analyze_mutation_likelihood(gene)
                    fig_mut = plotter.plot_mutation_likelihood(mut_data)
                    # Copy to subplot
                    ax = axes[plot_idx]
                    ax.clear()
                    ax.plot(mut_data['positions'], mut_data['likelihoods'], 'b-', linewidth=2)
                    ax.set_xlabel('Gene Position', fontsize=10, fontweight='bold')
                    ax.set_ylabel('Mutation Likelihood', fontsize=10, fontweight='bold')
                    ax.set_title('Mutation Likelihood', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    plt.close(fig_mut)
                    plot_idx += 1
                
                if self.analysis_hotspot_var.get():
                    hotspot_data = analyzer.analyze_hotspot_scores(gene)
                    ax = axes[plot_idx]
                    ax.clear()
                    ax.plot(hotspot_data['positions'], hotspot_data['scores'], 'g-', linewidth=1.5)
                    ax.set_xlabel('Gene Position', fontsize=10, fontweight='bold')
                    ax.set_ylabel('Hotspot Score', fontsize=10, fontweight='bold')
                    ax.set_title('Hotspot Scores', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    plot_idx += 1
                
                if self.analysis_generational_var.get():
                    gen_data = analyzer.analyze_generational_evolution(gene, generations=[0, 1, 2, 3, 4, 5])
                    ax = axes[plot_idx]
                    ax.clear()
                    ax.plot(gen_data['generations'], gen_data['norms'], 'r-o', linewidth=2)
                    ax.set_xlabel('Generation', fontsize=10, fontweight='bold')
                    ax.set_ylabel('Tensor Norm', fontsize=10, fontweight='bold')
                    ax.set_title('Generational Evolution', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3)
                    plot_idx += 1
                
                if self.analysis_norms_var.get():
                    norm_data = analyzer.analyze_tensor_norms(gene)
                    ax = axes[plot_idx]
                    ax.clear()
                    x_pos = np.arange(len(norm_data['operation_names']))
                    ax.bar(x_pos, norm_data['norms'], color='steelblue', alpha=0.7)
                    ax.set_xticks(x_pos)
                    ax.set_xticklabels(norm_data['operation_names'], rotation=45, ha='right')
                    ax.set_ylabel('Tensor Norm', fontsize=10, fontweight='bold')
                    ax.set_title('Norm Evolution', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.3, axis='y')
                    plot_idx += 1
                
                # Hide unused subplots
                for idx in range(plot_idx, len(axes)):
                    axes[idx].axis('off')
                
                plt.tight_layout()
                self.current_figure = fig
            
            # Display figure in GUI
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
            
            canvas = FigureCanvasTkAgg(self.current_figure, self.plot_canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
            
            toolbar = NavigationToolbar2Tk(canvas, self.plot_canvas_frame)
            toolbar.update()
            
            self.update_status("Gene analysis completed")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error running gene analysis: {str(e)}")
            import traceback
            print(traceback.format_exc())
            self.update_status("Error occurred")
    
    def export_plot(self):
        """Export current plot to file."""
        if self.current_figure is None:
            messagebox.showwarning("Warning", "No plot to export")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[
                ("PNG files", "*.png"),
                ("PDF files", "*.pdf"),
                ("SVG files", "*.svg"),
                ("All files", "*.*")
            ]
        )
        if filename:
            try:
                self.current_figure.savefig(filename, dpi=150, bbox_inches='tight')
                messagebox.showinfo("Success", f"Plot saved to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Could not save plot: {e}")
    
    def show_about(self):
        """Show about dialog."""
        # Find About tab index
        for i in range(self.notebook.index("end")):
            if self.notebook.tab(i, "text") == "About":
                self.notebook.select(i)
                break


def main():
    """Main entry point."""
    root = tk.Tk()
    app = TrinityApp(root)
    root.mainloop()


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Trinity Framework Desktop Application")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode (no GUI)")
    parser.add_argument("--port", type=int, help="Port for API server")
    args = parser.parse_args()
    
    if args.headless:
        # Headless mode - run API server or background process
        print("Trinity Framework running in headless mode")
        print("Use the launcher API for programmatic access")
        # Keep running
        try:
            import time
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Shutting down...")
    else:
        # GUI mode
        main()

