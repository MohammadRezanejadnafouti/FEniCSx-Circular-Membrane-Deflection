# FEniCSx-Circular-Membrane-Deflection
Finite element analysis of a circular membrane under a localized Gaussian pressure using FEniCSx and Gmsh, including triangular mesh generation, deflection analysis, and PyVista and ParaView visualization.

# FEniCSx Circular Membrane Deflection

## Overview

Finite element analysis of a circular membrane subjected to a spatially varying Gaussian pressure using FEniCSx.

The implementation is adapted from the FEniCSx tutorial and includes mesh generation using Gmsh, customized visualization, and VTK output for ParaView.

## Problem Definition

- Circular membrane with a unit radius
- Homogeneous Dirichlet boundary conditions
- Localized Gaussian pressure distribution
- Load concentration parameter: beta = 12
- Load position parameter: R0 = 0.3
- Characteristic mesh size: 0.05

## Numerical Implementation

- Two-dimensional Poisson-type membrane equation
- Finite element method
- Gmsh triangular mesh generation
- First-order Lagrange elements for deflection
- Fifth-order Lagrange interpolation for pressure visualization
- UFL variational formulation
- PETSc linear solver with LU factorization

## Visualization and Post-Processing

- Three-dimensional membrane deflection
- Spatial pressure distribution
- Scaled deformation visualization using PyVista
- VTK/PVD export for ParaView

## Dependencies

- FEniCSx (DOLFINx)
- Gmsh
- UFL
- NumPy
- MPI4Py
- PETSc
- PyVista

## Usage

Run the Python script in a configured FEniCSx environment:

```bash
python fenicsx_circular_membrane_deflection.py
```

## Simulation Results

### Three-Dimensional Membrane Deflection

![Membrane Deflection](deflection.png)

### Gaussian Pressure Distribution

![Pressure Distribution](load.png)

### Three-Dimensional Pressure Profile

![Pressure Profile](load2.png)

## References

Dokken, J. S.
Deflection of a Membrane: Implementation.
The FEniCSx Tutorial.

https://jsdokken.com/dolfinx-tutorial/v0.10/chapter1/membrane_code.html

Original tutorial license: CC BY 4.0.

https://creativecommons.org/licenses/by/4.0/

## Adapted Implementation By

Mohammad Rezanejadnafouti  
Department of Civil Engineering  
Case Western Reserve University  
mxr861@case.edu
