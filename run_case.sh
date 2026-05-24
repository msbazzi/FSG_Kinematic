#!/usr/bin/env bash
set -euo pipefail

SOLVER="${SVMULTIPHYSICS_BIN:-/Users/marisabazzi/TEVG/svMultiPhysics/build/svMultiPhysics-build/bin/svmultiphysics}"

mpirun -np 10 "$SOLVER" solver.xml
python3 scripts/stress_to_growth.py \
  --result 10-procs/result_200.vtu \
  --growth-mesh mesh/growth_properties.vtu \
  --output mesh/growth_properties_updated.vtu
