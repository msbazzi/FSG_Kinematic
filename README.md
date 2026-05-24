# FSG kinematic-growth cylinder smoke test

This directory is a small svMultiPhysics mechanics case for testing the external
cell-wise kinematic-growth framework.

## Case

- Hollow cylinder, length `10`, inner radius `1.0`.
- Nominal outer radius `1.30`.
- The middle 25% of the cylinder is thinner, with a minimum wall thickness 50%
  of the nominal wall thickness.
- A uniform follower pressure is applied on the inner wall.
- `Growth_Fg` is stored as 9-component row-major CellData in
  `mesh/growth_properties.vtu`, matching the svMultiPhysics external-cell-data
  reader.

## Generate the mesh

```bash
python3 scripts/generate_case.py \
  --output mesh/growth_properties.vtu \
  --middle-thickness-scale 0.5
```

The script writes:

- `mesh/growth_properties.vtu`
- `mesh/mesh-complete.mesh.vtu`
- `mesh/mesh-surfaces/start.vtp`
- `mesh/mesh-surfaces/end.vtp`
- `mesh/mesh-surfaces/inner.vtp`
- `mesh/mesh-surfaces/outer.vtp`

The generator now uses a face-centered tetrahedralization with seed-controlled
face diagonals and a mild ring twist. This removes the repeated global diagonal
pattern that can bias the stress field to one side of the cylinder.

## Run svMultiPhysics

```bash
mpirun -np 1 /Users/marisabazzi/TEVG/svMultiPhysics/build/svMultiPhysics-build/bin/svmultiphysics solver.xml
```

The default solver settings write `1-procs/result_010.vtu`.

## Convert stress to a growth tensor

Use `python3` for this step. On this machine, `/opt/homebrew/bin/python3`
uses VTK 9.4.2 and can read svMultiPhysics' compressed appended VTU output.

```bash
python3 scripts/stress_to_growth.py \
  --result 1-procs/result_010.vtu \
  --growth-mesh mesh/growth_properties.vtu \
  --output mesh/growth_properties_updated.vtu
```

To import the updated growth field directly back into the next svMultiPhysics
run, overwrite the mesh file referenced by `solver.xml`:

```bash
python3 scripts/stress_to_growth.py \
  --result 1-procs/result_010.vtu \
  --growth-mesh mesh/growth_properties.vtu \
  --output mesh/growth_properties.vtu \
  --overwrite
```

The update law resolves `Cauchy_stress` into radial, circumferential, and axial
directions at each cell center. If no targets are provided, the script uses the
mesh median hoop and axial stresses as homeostatic targets. It then applies a
bounded logarithmic growth update to the hoop and axial growth stretches and
reconstructs a global `Growth_Fg = Q diag(g_r, g_theta, g_z) Q^T`.

Useful knobs:

```bash
python3 scripts/stress_to_growth.py \
  --result 1-procs/result_010.vtu \
  --target-hoop 8.0e4 \
  --target-axial 4.0e4 \
  --gain-hoop 0.03 \
  --gain-axial 0.02 \
  --radial-mode reciprocal
```
