"""
Example: OTR-based complex molecular structure generation.

Demonstrates generating Paclitaxel-like complex structures using OTR mathematics.
"""

import jax.numpy as jnp
from trinity.molecular import (
    OTRRingGenerator,
    OTRFunctionalGroupAttacher,
    OTRSideChainGenerator,
    ChemicalStructureDrawer,
    OTRStructureOptimizer,
    StructureRenderer,
    QMOTRFunctionalGroupAttacher,  # QM-enhanced functional groups
)


def generate_paclitaxel_like_structure():
    """
    Generate a Paclitaxel-like complex structure using OTR.
    
    Paclitaxel structure:
    - Fused ring system: 6-membered, 8-membered, and 4-membered oxetane
    - Multiple ester groups
    - Hydroxyl groups
    - Ketone group
    - Complex peptide side chain
    """
    print("Generating Paclitaxel-like structure using OTR...")
    print()
    
    # Phase 1: Generate fused ring system (core)
    print("Phase 1: Generating fused ring system...")
    ring_gen = OTRRingGenerator()
    
    # Generate core: 6-membered + 8-membered + 4-membered oxetane
    core = ring_gen.generate_fused_ring_system([6, 8, 4])
    print(f"  ✓ Generated fused ring system with {core.num_atoms} atoms")
    
    # Phase 2: Attach functional groups with QM enhancement
    print("\nPhase 2: Attaching functional groups (OTR + QM)...")
    func_attacher = QMOTRFunctionalGroupAttacher(use_qm_enhancement=True)
    
    # Attach multiple functional groups with QM validation
    core, val1 = func_attacher.attach_ester(core, position=2, validate_with_qm=True)
    print(f"  ✓ Attached ester group at position 2 (QM valid: {val1.get('is_valid', False)})")
    
    core, val2 = func_attacher.attach_hydroxyl(core, position=5, validate_with_qm=True)
    print(f"  ✓ Attached hydroxyl group at position 5 (QM valid: {val2.get('is_valid', False)})")
    
    core, val3 = func_attacher.attach_ketone(core, position=8, validate_with_qm=True)
    print(f"  ✓ Attached ketone group at position 8 (QM valid: {val3.get('is_valid', False)})")
    
    core, val4 = func_attacher.attach_ester(core, position=10, validate_with_qm=True)
    print(f"  ✓ Attached ester group at position 10 (QM valid: {val4.get('is_valid', False)})")
    
    # Phase 3: Generate and attach side chain
    print("\nPhase 3: Generating and attaching side chain...")
    sidechain_gen = OTRSideChainGenerator()
    
    # Generate peptide-like side chain
    peptide_sidechain = sidechain_gen.generate_peptide_sidechain(length=8)
    print(f"  ✓ Generated peptide side chain with {peptide_sidechain.num_atoms} atoms")
    
    # Attach via ester linkage
    complex_molecule = sidechain_gen.attach_via_ester(core, peptide_sidechain)
    print(f"  ✓ Attached side chain - total molecule: {complex_molecule.num_atoms} atoms")
    
    # Phase 4: Optimize structure
    print("\nPhase 4: Optimizing structure...")
    optimizer = OTRStructureOptimizer()
    
    optimized = optimizer.optimize_structure(complex_molecule, {
        'optimize_geometry': True,
        'minimize_strain': True,
        'ring_sizes': [6, 8, 4]
    })
    print("  ✓ Optimized geometry and minimized ring strain")
    
    # Phase 5: Visualize
    print("\nPhase 5: Generating visualization...")
    chem_drawer = ChemicalStructureDrawer()
    
    structure_img = chem_drawer.draw_complex_structure(
        optimized,
        size=(800, 600),
        show_stereochemistry=True
    )
    print(f"  ✓ Generated chemical structure visualization ({structure_img.size[0]}x{structure_img.size[1]} pixels)")
    
    # Save image
    structure_img.save("paclitaxel_like_structure.png")
    print("  ✓ Saved to paclitaxel_like_structure.png")
    
    # Generate SMILES
    print("\nPhase 6: Generating SMILES...")
    smiles = optimized.to_smiles("scaffold")
    print(f"  ✓ SMILES: {smiles}")
    
    structure_dict = optimized.get_structure_dict("scaffold")
    print(f"  ✓ Atoms: {len(structure_dict['atoms'])}")
    print(f"  ✓ Bonds: {len(structure_dict['bonds'])}")
    
    print("\n✅ Complex structure generation complete!")
    print(f"\nFinal molecule: {complex_molecule.num_atoms} atoms, {len(structure_dict['bonds'])} bonds")
    
    return optimized, structure_img


if __name__ == "__main__":
    molecule, image = generate_paclitaxel_like_structure()
    print("\nStructure generation successful!")
    print(f"Molecule tensor shape: {molecule.tensor.shape}")
    print(f"Image saved: paclitaxel_like_structure.png")

