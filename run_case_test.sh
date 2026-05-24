#!/usr/bin/env bash
set -euo pipefail

SOLVER="${SVMULTIPHYSICS_BIN:-/Users/marisabazzi/svMultiPhysics/build/svMultiPhysics-build/bin/svmultiphysics}"

mpirun -np 7 "$SOLVER" solver_struct.xml