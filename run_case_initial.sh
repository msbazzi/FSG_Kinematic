#!/usr/bin/env bash
set -euo pipefail

SOLVER="${SVMULTIPHYSICS_BIN:-/Users/marisabazzi/TEVG/svMultiPhysics/build/svMultiPhysics-build/bin/svmultiphysics}"

python3 scripts/generate_case.py \
  --output mesh/growth_properties.vtu \
  --middle-thickness-scale 0.5
mpirun -np 1 "$SOLVER" solver.xml
python3 scripts/stress_to_growth.py \
  --result 1-procs/result_010.vtu \
  --growth-mesh mesh/growth_properties.vtu \
  --output mesh/growth_properties_updated.vtu
