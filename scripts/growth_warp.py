#!/usr/bin/env python3
"""Add a continuous "growth-only" displacement field to an svMultiPhysics result.

The solved ``Displacement`` is the total map (reference -> current) and bundles
both the elastic and growth parts via F = Fe * Fg. The growth field Fg is in
general incompatible, so there is no exact nodal displacement whose gradient is
Fg - I. This script computes the closest *compatible* growth displacement u_g by
an L2 (least-squares) projection:

    minimize  integral | grad(u_g) - (Fg - I) |^2 dV

whose Euler-Lagrange equation is a vector Poisson problem  K u_g = b  with the
standard FE Laplacian K. The result is a smooth, continuous field you can warp by
in ParaView ("Warp By Vector" -> Growth_Displacement).

It also writes Elastic_Displacement = Displacement - Growth_Displacement so you can
warp by the elastic part alone. (Both single-part fields are approximations; only
the total Displacement is exact, because Fe and Fg are each incompatible.)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import meshio
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", default="snapshots/result_iter_20.vtu", help="Input result VTU (with Fg cell/point data).")
    p.add_argument("--output", default="snapshots/result_iter_20_growth_warp.vtu", help="Output VTU with Growth_Displacement added.")
    p.add_argument("--fg-array", default="E_Growth_Fg",
                   help="Cell-data Fg array (9 comp, row-major). Falls back to point-data Growth_Fg.")
    p.add_argument("--disp-array", default="Displacement",
                   help="Total displacement point array used to derive Elastic_Displacement.")
    return p.parse_args()


def cell_fg(mesh: meshio.Mesh, tets: np.ndarray, fg_array: str) -> np.ndarray:
    """Return per-cell Fg as (M, 3, 3), row-major."""
    if fg_array in mesh.cell_data:
        flat = np.concatenate([np.asarray(b) for b in mesh.cell_data[fg_array]], axis=0)
        return flat.reshape(-1, 3, 3)
    if "Growth_Fg" in mesh.point_data:
        pt = np.asarray(mesh.point_data["Growth_Fg"]).reshape(-1, 3, 3)
        return pt[tets].mean(axis=1)  # average nodal Fg to cells
    raise SystemExit(f"Could not find {fg_array!r} cell data or 'Growth_Fg' point data in result.")


def project_growth_displacement(points: np.ndarray, tets: np.ndarray, Fg: np.ndarray) -> np.ndarray:
    n_pts = points.shape[0]
    P = points[tets]                              # (M, 4, 3)
    edges = P[:, 1:, :] - P[:, 0:1, :]            # (M, 3, 3): rows are edge vectors
    T = edges.transpose(0, 2, 1)                  # columns are e1, e2, e3
    detT = np.linalg.det(T)
    vol = np.abs(detT) / 6.0

    Tinv = np.linalg.inv(T)                        # rows of Tinv are grad N1, N2, N3
    gradN = np.zeros((tets.shape[0], 4, 3))
    gradN[:, 1:, :] = Tinv
    gradN[:, 0, :] = -Tinv.sum(axis=1)

    # Element stiffness Ke[a,b] = V * gradN_a . gradN_b
    Ke = vol[:, None, None] * np.einsum("mai,mbi->mab", gradN, gradN)

    # Element load be[a,k] = V * gradN_a . (Fg - I)[k, :]   (target gradient of component k)
    G = Fg - np.eye(3)[None, :, :]
    be = vol[:, None, None] * np.einsum("mai,mki->mak", gradN, G)

    # Assemble global K (sparse) and b.
    rows = np.repeat(tets, 4, axis=1).reshape(-1)            # a index
    cols = np.tile(tets, (1, 4)).reshape(-1)                 # b index
    K = coo_matrix((Ke.reshape(-1), (rows, cols)), shape=(n_pts, n_pts)).tocsr()

    b = np.zeros((n_pts, 3))
    for a in range(4):
        np.add.at(b, tets[:, a], be[:, a, :])

    # Pin node 0 (removes the translational null space of the pure-Neumann Laplacian).
    K = K.tolil()
    K[0, :] = 0.0
    K[:, 0] = 0.0
    K[0, 0] = 1.0
    b[0, :] = 0.0
    K = K.tocsc()

    u = np.zeros((n_pts, 3))
    for k in range(3):
        u[:, k] = spsolve(K, b[:, k])
    u -= u.mean(axis=0)   # zero-mean gauge (translation is irrelevant for warping)
    return u


def main() -> None:
    args = parse_args()
    mesh = meshio.read(args.result)

    if "tetra" not in mesh.cells_dict:
        raise SystemExit("This tool currently supports tetrahedral meshes only.")
    tets = mesh.cells_dict["tetra"]
    points = mesh.points

    Fg = cell_fg(mesh, tets, args.fg_array)
    if Fg.shape[0] != tets.shape[0]:
        raise SystemExit(f"Fg has {Fg.shape[0]} cells but mesh has {tets.shape[0]} tets.")

    u_g = project_growth_displacement(points, tets, Fg)
    mesh.point_data["Growth_Displacement"] = u_g

    if args.disp_array in mesh.point_data:
        total = np.asarray(mesh.point_data[args.disp_array])
        mesh.point_data["Elastic_Displacement"] = total - u_g

    # Report how compatible the growth field actually was (residual of the fit).
    resid = _gradient_residual(points, tets, Fg, u_g)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    mesh.write(args.output)
    print(f"Wrote {args.output}")
    print(f"Growth_Displacement magnitude: mean {np.linalg.norm(u_g, axis=1).mean():.4e}  "
          f"max {np.linalg.norm(u_g, axis=1).max():.4e}")
    print(f"Projection residual |grad(u_g) - (Fg-I)| (vol-weighted RMS): {resid:.4e}  "
          f"(0 = growth field was exactly compatible)")


def _gradient_residual(points, tets, Fg, u_g) -> float:
    P = points[tets]
    edges = P[:, 1:, :] - P[:, 0:1, :]
    T = edges.transpose(0, 2, 1)
    vol = np.abs(np.linalg.det(T)) / 6.0
    Tinv = np.linalg.inv(T)
    gradN = np.zeros((tets.shape[0], 4, 3))
    gradN[:, 1:, :] = Tinv
    gradN[:, 0, :] = -Tinv.sum(axis=1)
    Ug = u_g[tets]                                   # (M, 4, 3)
    grad_u = np.einsum("mak,mai->mki", Ug, gradN)    # (M, 3, 3): d u_k / d x_i
    diff = grad_u - (Fg - np.eye(3)[None, :, :])
    num = np.sum(vol * np.sum(diff**2, axis=(1, 2)))
    return float(np.sqrt(num / vol.sum()))


if __name__ == "__main__":
    main()
