#!/usr/bin/env bash
set -euo pipefail

SOLVER="${SVMULTIPHYSICS_BIN:-/Users/marisabazzi/TEVG/svMultiPhysics/build/svMultiPhysics-build/bin/svmultiphysics}"
SOLVER_XML="${SOLVER_XML:-solver.xml}"
NPROC="${NPROC:-10}"
N_ITER="${N_ITER:-20}"
RESULT_STEP="${RESULT_STEP:-100}"
SOLVER_POLL_SEC="${SOLVER_POLL_SEC:-5}"
SNAP_DIR="snapshots"
printf -v RESULT "%s-procs/result_%03d.vtu" "$NPROC" "$RESULT_STEP"

mkdir -p "$SNAP_DIR"
rm -f STOP_SIM

run_solver_checked() {
  local tag="$1"
  local log="$SNAP_DIR/solver_$tag.log"
  local solver_pid
  local last_line=""

  rm -f STOP_SIM
  rm -f "$RESULT"
  : > "$log"

  echo "Running svMultiPhysics -> $log"
  mpirun -np "$NPROC" "$SOLVER" "$SOLVER_XML" > "$log" 2>&1 &
  solver_pid=$!

  while kill -0 "$solver_pid" 2>/dev/null; do
    if [[ -s "$log" ]]; then
      local line
      line="$(tail -n 1 "$log" || true)"
      if [[ "$line" != "$last_line" && "$line" == " ST "* ]]; then
        echo "  $line"
        last_line="$line"
      fi

      if grep -qi "nan" "$log"; then
        echo "FATAL: solver produced NaN in $log; requesting STOP_SIM." >&2
        touch STOP_SIM
        set +e
        wait "$solver_pid"
        set -e
        return 2
      fi
    fi

    sleep "$SOLVER_POLL_SEC"
  done

  set +e
  wait "$solver_pid"
  local status=$?
  set -e
  if (( status != 0 )); then
    echo "FATAL: svMultiPhysics exited with status $status; see $log" >&2
    return "$status"
  fi

  if grep -qi "nan" "$log"; then
    echo "FATAL: solver produced NaN in $log" >&2
    return 2
  fi

  if grep -q "WARNING: The linear system solution has not converged" "$log"; then
    echo "WARNING: linear solver warnings were written to $log" >&2
  fi
}

# ----- Step 0: baseline solve with current Growth_Fg (expected Fg=I) -----
echo "=============================="
echo " Baseline solve to fix targets"
echo "=============================="
run_solver_checked "00"

if [[ ! -s "$RESULT" ]]; then
  echo "FATAL: baseline $RESULT missing" >&2
  exit 1
fi
cp "$RESULT" "$SNAP_DIR/result_iter_00.vtu"
cp mesh/growth_properties.vtu "$SNAP_DIR/growth_iter_00.vtu"

read TARGET_HOOP TARGET_AXIAL < <(python3 - "$RESULT" "$SNAP_DIR" <<'PY'
import sys, meshio, numpy as np
# Compute homeostatic targets from cells well outside the thin band
# (axial ends of the cylinder, where wall thickness is nominal).
m = meshio.read(sys.argv[1])
snap = sys.argv[2]
cs = m.point_data["Cauchy_stress"]
conn = m.cells_dict["tetra"]
cs_cell = cs[conn].mean(axis=1)
xx,yy,zz,xy,yz,xz = cs_cell.T
pts = m.points + m.point_data["Displacement"]
cen = pts[conn].mean(axis=1)
r = np.hypot(cen[:,0], cen[:,1])
cx, sx = np.where(r>1e-12, cen[:,0]/r, 1.0), np.where(r>1e-12, cen[:,1]/r, 0.0)
sigma_tt = sx*sx*xx - 2*sx*cx*xy + cx*cx*yy
sigma_zz = zz

# Length of cylinder along z (taken from reference points to be safe).
zr = m.points[:,2]
L = float(zr.max() - zr.min())
zc = cen[:,2] - zr.min()
# "Thick" cells: outer 15% of the cylinder on each end, well clear of the
# tapered thin region (which lives in the middle 50%).
mask = (zc < 0.15*L) | (zc > 0.85*L)

# Homeostatic lumen-radius profile r_hat_i(z) for the Eq. 3 wall-shear term:
# deformed radius of the inner-surface nodes (within 5% of min ref radius),
# averaged into axial bins. tau_w/tau_hat = (r_hat_i/r_i)^3 with constant Q,mu.
u = m.point_data["Displacement"]
r0 = np.hypot(m.points[:,0], m.points[:,1])
inner = r0 <= r0.min() + 0.05*(r0.max()-r0.min())
z_in = m.points[inner,2]
r_def = np.hypot(m.points[inner,0]+u[inner,0], m.points[inner,1]+u[inner,1])
nb = 24
edges = np.linspace(zr.min(), zr.max(), nb+1)
centers = 0.5*(edges[:-1]+edges[1:])
idx = np.clip(np.digitize(z_in, edges)-1, 0, nb-1)
prof = np.array([r_def[idx==b].mean() if np.any(idx==b) else np.nan for b in range(nb)])
gd = ~np.isnan(prof); prof = np.interp(centers, centers[gd], prof[gd])
np.savetxt(f"{snap}/lumen_hom.dat", np.column_stack([centers, prof]), header="z r_hat_i")

print(f"{np.median(sigma_tt[mask]):.6f} {np.median(sigma_zz[mask]):.6f}")
PY
)
echo "Fixed targets (from thick ends only):  hoop=$TARGET_HOOP   axial=$TARGET_AXIAL"

# ----- Iterations -----
for i in $(seq 1 "$N_ITER"); do
  printf -v tag "%02d" "$i"
  echo "=============================="
  echo " Growth iteration $tag / $N_ITER"
  echo "=============================="

  python3 scripts/stress_to_growth.py \
    --result "$RESULT" \
    --growth-mesh mesh/growth_properties.vtu \
    --output mesh/growth_properties.vtu \
    --target-hoop "$TARGET_HOOP" \
    --target-axial "$TARGET_AXIAL" \
    --growth-law eq3 \
    --gain-radial 0.04 \
    --gain-circ 0.02 \
    --gain-shear 0.04 \
    --gain-axial 0.0 \
    --homeostatic-lumen "$SNAP_DIR/lumen_hom.dat" \
    --pseudo-dt 1.0 \
    --max-log-step 0.03 \
    --max-growth 1.8 \
    --overwrite > "$SNAP_DIR/stress_$tag.log" 2>&1 || {
      echo "stress_to_growth failed at iter $tag — see $SNAP_DIR/stress_$tag.log" >&2
      exit 1
    }
  cp mesh/growth_properties.vtu "$SNAP_DIR/growth_iter_$tag.vtu"

  run_solver_checked "$tag"
  if [[ ! -s "$RESULT" ]]; then
    echo "FATAL: $RESULT missing after iter $tag" >&2
    exit 1
  fi
  cp "$RESULT" "$SNAP_DIR/result_iter_$tag.vtu"

  python3 - "$SNAP_DIR/result_iter_$tag.vtu" "$TARGET_HOOP" "$TARGET_AXIAL" <<'PY'
import sys, meshio, numpy as np
m = meshio.read(sys.argv[1])
th, tz = float(sys.argv[2]), float(sys.argv[3])
u = m.point_data["Displacement"]
mag = np.linalg.norm(u, axis=1)
pts = m.points + u
r0 = np.hypot(m.points[:,0], m.points[:,1])
r1 = np.hypot(pts[:,0],     pts[:,1])
cs = m.point_data["Cauchy_stress"]
conn = m.cells_dict["tetra"]
cs_cell = cs[conn].mean(axis=1)
xx,yy,zz,xy,yz,xz = cs_cell.T
cen = pts[conn].mean(axis=1)
r = np.hypot(cen[:,0], cen[:,1])
cx, sx = np.where(r>1e-12, cen[:,0]/r, 1.0), np.where(r>1e-12, cen[:,1]/r, 0.0)
sigma_tt = sx*sx*xx - 2*sx*cx*xy + cx*cx*yy
sigma_zz = zz
fin = np.all(np.isfinite(u)) and np.all(np.isfinite(cs))
print(f"  finite={fin}  |u| mean {mag.mean():.4e}  max {mag.max():.4e}")
print(f"  radius mean {r1.mean():.4e}  max {r1.max():.4e}  (ref {r0.mean():.4e})")
print(f"  hoop  med {np.median(sigma_tt):+.3e} (target {th:+.3e})   axial med {np.median(sigma_zz):+.3e} (target {tz:+.3e})")
PY
done

echo
echo "Loop complete. Snapshots in $SNAP_DIR/."
