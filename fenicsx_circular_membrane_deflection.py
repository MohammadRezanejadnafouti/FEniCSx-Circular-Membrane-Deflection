# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEniCSx: circular membrane deflection under a localized Gaussian load
# Gmsh triangular mesh, first-order elements, and zero Dirichlet BCs    #
# PyVista load and deflection visualization; VTK/PVD export             #
# Adapted from J. S. Dokken, The FEniCSx Tutorial: Deflection of a Membrane
# https://jsdokken.com/dolfinx-tutorial/v0.10/chapter1/membrane_code.html
# Source license: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
# Changes: off-screen screenshots, visualization settings, VTK exports,
# and omission of the tutorial's line-sampling post-processing.       #
# -------------------------------------------------------------------- #

# create the computational geometry
import gmsh 
gmsh.initialize()

# create the membrane
membrane = gmsh.model.occ.addDisk(0,0,0,1,1)
gmsh.model.occ.synchronize()

# make the membrane a physical surface
gdim=2
gmsh.model.addPhysicalGroup(gdim,[membrane],1)

#generate the two-dimensional mesh
gmsh.option.setNumber("Mesh.CharacteristicLengthMin", 0.05)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.05)
gmsh.model.mesh.generate(gdim)

# Interfacing with GMSH in DOLFINx
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI

gmsh_model_rank = 0
mesh_comm = MPI.COMM_WORLD
mesh_data = gmshio.model_to_mesh(gmsh.model,mesh_comm,gmsh_model_rank,gdim=gdim)
assert mesh_data.cell_tags is not None
cell_marks = mesh_data.cell_tags
domain = mesh_data.mesh

# define the function space 
from dolfinx import fem
V = fem.functionspace(domain, ('Lagrange',1)) 

# Defining a spatially varying load
import ufl
from dolfinx import default_scalar_type

x = ufl.SpatialCoordinate(domain)
beta = fem.Constant(domain,default_scalar_type(12))
R0 = fem.Constant(domain,default_scalar_type(0.3))
p = 4 * ufl.exp(-(beta**2) * (x[0] ** 2 + (x[1] - R0) ** 2))

# create the boundary condition #"An array of DOF indices on the boundary"
import numpy as np

def on_boundary(x):
    return np.isclose(np.sqrt(x[0] ** 2 + x[1] ** 2),1)
boundary_dofs = fem.locate_dofs_geometrical(V, on_boundary)    # An array of DOF indices on the boundary
# print("boundary_dofs are FYI:",boundary_dofs)
bc = fem.dirichletbc(default_scalar_type(0),boundary_dofs,V)

# Defining the variational problem
u = ufl.TrialFunction(V)
w = ufl.TestFunction(V)
a = ufl.dot(ufl.grad(u),ufl.grad(w))* ufl.dx
L = p * w * ufl.dx
problem = LinearProblem(
    a,
    L,
    bcs=[bc],
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    petsc_options_prefix="membrane_",
)
uh = problem.solve()

# Interpolation of a UFL-expression
Q = fem.functionspace(domain, ("Lagrange", 5))
expr = fem.Expression(p, Q.element.interpolation_points)
pressure = fem.Function(Q)
pressure.interpolate(expr)

# Plotting the solution over a line
from dolfinx.plot import vtk_mesh
import pyvista
pyvista.OFF_SCREEN = True

#:: plot the deflection
topology, cell_types, x = vtk_mesh(V)
grid = pyvista.UnstructuredGrid(topology, cell_types, x)
grid.point_data['u']=uh.x.array
warped = grid.warp_by_scalar('u',factor=25)
plotter = pyvista.Plotter()
plotter.add_mesh(warped,show_edges=True, show_scalar_bar=True,scalars="u")
if not pyvista.OFF_SCREEN:
    plotter.show()
else:
    plotter.screenshot("deflection.png")

#:: plot the load
load_plotter = pyvista.Plotter()
p_grid = pyvista.UnstructuredGrid(*vtk_mesh(Q))
p_grid.point_data["p"] = pressure.x.array.real
warped_p = p_grid.warp_by_scalar("p", factor=0.5)
warped_p.set_active_scalars("p")
load_plotter.add_mesh(warped_p, show_scalar_bar=True)
load_plotter.view_xy()

if not pyvista.OFF_SCREEN:
    load_plotter.show()
else:
    load_plotter.screenshot("load.png")
    
from dolfinx.io import VTKFile
with VTKFile(domain.comm, "uh.pvd", "w") as vtk:
    vtk.write_mesh(domain)
    vtk.write_function(uh)
    
with VTKFile(domain.comm, "pressure.pvd", "w") as vtk:
    vtk.write_mesh(domain)
    vtk.write_function(pressure)