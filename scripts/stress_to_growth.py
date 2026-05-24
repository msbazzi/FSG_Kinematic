#!/usr/bin/env python3
"""Update svMultiPhysics external Growth_Fg from cell stresses.

This is a deliberately compact kinematic-growth law for framework testing. It
reads a solved VTU, resolves Cauchy stress into cylindrical directions at each
cell center, and writes a new cell-wise Growth_Fg tensor back to the mesh VTU
referenced by svMultiPhysics.
"""

from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import numpy as np
import vtk


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, help="svMultiPhysics result VTU, e.g. 10-procs/result_1000.vtu.")
    parser.add_argument("--growth-mesh", default=str(ROOT / "mesh" / "growth_properties.vtu"))
    parser.add_argument("--output", default=str(ROOT / "mesh" / "growth_properties_updated.vtu"))
    parser.add_argument("--stress-array", default="Cauchy_stress")
    parser.add_argument("--growth-array", default="Growth_Fg")
    parser.add_argument(
        "--stress-location",
        choices=("auto", "cell", "point"),
        default="auto",
        help="Use CellData stresses, or average PointData stresses to cells.",
    )
    parser.add_argument("--target-hoop", type=float, default=None)
    parser.add_argument("--target-axial", type=float, default=None)
    parser.add_argument("--target-radial", type=float, default=0.0)
    parser.add_argument("--gain-hoop", type=float, default=0.02)
    parser.add_argument("--gain-axial", type=float, default=0.02)
    parser.add_argument("--gain-radial", type=float, default=0.0)
    parser.add_argument("--pseudo-dt", type=float, default=1.0)
    parser.add_argument("--max-log-step", type=float, default=0.03)
    parser.add_argument("--min-growth", type=float, default=0.70)
    parser.add_argument("--max-growth", type=float, default=1.30)
    parser.add_argument(
        "--radial-mode",
        choices=("reciprocal", "unity", "stress"),
        default="reciprocal",
        help="(tangential law) Set radial growth from incompressibility, leave it at 1, or update it from radial stress.",
    )
    parser.add_argument(
        "--growth-law",
        choices=("tangential", "radial", "eq3"),
        default="tangential",
        help=(
            "tangential: grow circumferentially/axially (g_tt, g_zz) from hoop/axial over-stress. "
            "radial: thicken the wall (g_rr) in response to hoop over-stress, holding g_tt=g_zz=1. "
            "eq3: Alford & Taber (2008) Eq. 3 - radial growth from hoop stress, circumferential "
            "growth from hoop stress + wall-shear excess, axial growth from axial stress."
        ),
    )
    # Eq. 3 (Alford & Taber 2008) gains. Each gain is 1/T for that term; the
    # per-iteration log step is gain * pseudo_dt * (stress or shear excess).
    parser.add_argument("--gain-circ", type=float, default=0.0,
                        help="(eq3) 1/T_theta: circumferential growth from hoop over-stress.")
    parser.add_argument("--gain-shear", type=float, default=0.0,
                        help="(eq3) 1/T_tau: circumferential growth from wall-shear excess (radius-restoring).")
    parser.add_argument("--homeostatic-lumen", default=None,
                        help="(eq3) Two-column file 'z r_hat_i' giving the homeostatic lumen radius "
                             "vs axial position (from the baseline solve). Sets tau_w/tau_hat = (r_hat_i/r_i)^3.")
    parser.add_argument("--lumen-bins", type=int, default=24,
                        help="(eq3) Number of axial bins for the current lumen-radius profile.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow --output to overwrite --growth-mesh. A .bak copy is created first.",
    )
    return parser.parse_args()


_MESHIO_TO_VTK_CELL = {
    "vertex": vtk.VTK_VERTEX,
    "line": vtk.VTK_LINE,
    "triangle": vtk.VTK_TRIANGLE,
    "quad": vtk.VTK_QUAD,
    "tetra": vtk.VTK_TETRA,
    "hexahedron": vtk.VTK_HEXAHEDRON,
    "wedge": vtk.VTK_WEDGE,
    "pyramid": vtk.VTK_PYRAMID,
}


def _meshio_to_vtk_grid(path: Path) -> vtk.vtkUnstructuredGrid:
    import meshio

    mesh = meshio.read(str(path))
    grid = vtk.vtkUnstructuredGrid()

    points = vtk.vtkPoints()
    points.SetNumberOfPoints(len(mesh.points))
    for i, p in enumerate(mesh.points):
        points.SetPoint(i, float(p[0]), float(p[1]), float(p[2]))
    grid.SetPoints(points)

    total_cells = sum(len(b.data) for b in mesh.cells)
    grid.Allocate(total_cells)
    for block in mesh.cells:
        vtk_type = _MESHIO_TO_VTK_CELL.get(block.type)
        if vtk_type is None:
            raise RuntimeError(f"Unsupported meshio cell type: {block.type}")
        for conn in block.data:
            ids = vtk.vtkIdList()
            ids.SetNumberOfIds(len(conn))
            for k, node in enumerate(conn):
                ids.SetId(k, int(node))
            grid.InsertNextCell(vtk_type, ids)

    def _add_array(container, name: str, values: np.ndarray) -> None:
        values = np.asarray(values)
        if values.ndim == 1:
            ncomp = 1
            flat = values.astype(float, copy=False)
        else:
            ncomp = int(np.prod(values.shape[1:]))
            flat = values.reshape(values.shape[0], ncomp).astype(float, copy=False)
        arr = vtk.vtkDoubleArray()
        arr.SetName(name)
        arr.SetNumberOfComponents(ncomp)
        arr.SetNumberOfTuples(values.shape[0])
        for i in range(values.shape[0]):
            if ncomp == 1:
                arr.SetValue(i, float(flat[i]))
            else:
                arr.SetTuple(i, tuple(float(x) for x in flat[i]))
        container.AddArray(arr)

    for name, data in mesh.point_data.items():
        _add_array(grid.GetPointData(), name, data)

    for name, data in mesh.cell_data.items():
        stacked = np.concatenate([np.asarray(b) for b in data], axis=0)
        _add_array(grid.GetCellData(), name, stacked)

    return grid


def read_grid(path: Path) -> vtk.vtkUnstructuredGrid:
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    grid = reader.GetOutput()
    if grid is not None and grid.GetNumberOfCells() > 0:
        return grid
    try:
        grid = _meshio_to_vtk_grid(path)
    except ImportError as exc:
        raise RuntimeError(
            f"Could not read non-empty VTU: {path}. VTK failed and meshio is not installed."
        ) from exc
    if grid.GetNumberOfCells() == 0:
        raise RuntimeError(f"Could not read non-empty VTU: {path}")
    return grid


def write_grid(path: Path, grid: vtk.vtkUnstructuredGrid) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetDataModeToAscii()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write {path}")


def cell_ids(grid: vtk.vtkUnstructuredGrid) -> list[int]:
    ids = grid.GetCellData().GetArray("GlobalElementID")
    if ids is None:
        return list(range(1, grid.GetNumberOfCells() + 1))
    return [int(ids.GetTuple1(i)) for i in range(grid.GetNumberOfCells())]


def tuple_to_stress(values: tuple[float, ...]) -> np.ndarray:
    if len(values) == 9:
        return np.array(values, dtype=float).reshape(3, 3)
    if len(values) == 6:
        xx, yy, zz, xy, yz, xz = values
        return np.array(
            [
                [xx, xy, xz],
                [xy, yy, yz],
                [xz, yz, zz],
            ],
            dtype=float,
        )
    if len(values) == 3:
        return np.diag(values)
    raise ValueError(f"Stress array must have 3, 6, or 9 components, got {len(values)}.")


def read_cell_stresses(grid: vtk.vtkUnstructuredGrid, array_name: str, location: str) -> dict[int, np.ndarray]:
    cell_data = grid.GetCellData()
    point_data = grid.GetPointData()
    ids = cell_ids(grid)

    use_cell = location in ("auto", "cell") and cell_data.GetArray(array_name) is not None
    use_point = location in ("auto", "point") and point_data.GetArray(array_name) is not None

    if use_cell:
        arr = cell_data.GetArray(array_name)
        return {ids[i]: tuple_to_stress(arr.GetTuple(i)) for i in range(grid.GetNumberOfCells())}

    if not use_point:
        raise RuntimeError(f"Could not find {array_name!r} in CellData or PointData of result VTU.")

    arr = point_data.GetArray(array_name)
    stresses: dict[int, np.ndarray] = {}
    for cell_id in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(cell_id)
        point_ids = cell.GetPointIds()
        sigma = np.zeros((3, 3), dtype=float)
        for local_id in range(point_ids.GetNumberOfIds()):
            sigma += tuple_to_stress(arr.GetTuple(point_ids.GetId(local_id)))
        stresses[ids[cell_id]] = sigma / point_ids.GetNumberOfIds()
    return stresses


def cell_centroid(grid: vtk.vtkUnstructuredGrid, cell_id: int) -> np.ndarray:
    cell = grid.GetCell(cell_id)
    ids = cell.GetPointIds()
    centroid = np.zeros(3, dtype=float)
    for i in range(ids.GetNumberOfIds()):
        centroid += np.array(grid.GetPoint(ids.GetId(i)), dtype=float)
    return centroid / ids.GetNumberOfIds()


def cylindrical_basis(point: np.ndarray) -> np.ndarray:
    r = math.hypot(point[0], point[1])
    if r < 1.0e-12:
        er = np.array([1.0, 0.0, 0.0])
        et = np.array([0.0, 1.0, 0.0])
    else:
        er = np.array([point[0] / r, point[1] / r, 0.0])
        et = np.array([-point[1] / r, point[0] / r, 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    return np.column_stack((er, et, ez))


def get_growth_tuple(grid: vtk.vtkUnstructuredGrid, cell_id: int, array_name: str) -> tuple[float, ...]:
    arr = grid.GetCellData().GetArray(array_name)
    if arr is None:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    if arr.GetNumberOfComponents() != 9:
        raise RuntimeError(f"{array_name!r} must have 9 components.")
    return arr.GetTuple(cell_id)


def project_local_diagonal(tensor: np.ndarray, basis: np.ndarray) -> np.ndarray:
    local = basis.T @ tensor @ basis
    return np.maximum(np.diag(local), 1.0e-8)


def log_update(old_value: float, drive: float, gain: float, args: argparse.Namespace) -> float:
    dlog = np.clip(gain * args.pseudo_dt * drive, -args.max_log_step, args.max_log_step)
    return float(np.clip(old_value * math.exp(dlog), args.min_growth, args.max_growth))


def log_update_rate(old_value: float, rate: float, args: argparse.Namespace) -> float:
    """Multiplicative growth update from a pre-summed rate (sum of gain*drive terms)."""
    dlog = np.clip(rate * args.pseudo_dt, -args.max_log_step, args.max_log_step)
    return float(np.clip(old_value * math.exp(dlog), args.min_growth, args.max_growth))


def grid_points_displacement(grid: vtk.vtkUnstructuredGrid) -> tuple[np.ndarray, np.ndarray]:
    from vtk.util.numpy_support import vtk_to_numpy

    pts = vtk_to_numpy(grid.GetPoints().GetData()).astype(float)
    arr = grid.GetPointData().GetArray("Displacement")
    disp = vtk_to_numpy(arr).astype(float) if arr is not None else np.zeros_like(pts)
    return pts, disp


def lumen_profile(pts: np.ndarray, disp: np.ndarray, n_bins: int, inner_frac: float = 0.05
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Deformed inner-lumen radius as a function of reference axial position z.

    Inner-surface nodes are identified as those within ``inner_frac`` of the minimum
    reference radius; their deformed radius is averaged into axial bins.
    """
    r0 = np.hypot(pts[:, 0], pts[:, 1])
    rmin, rmax = r0.min(), r0.max()
    inner = r0 <= rmin + inner_frac * (rmax - rmin)

    z_in = pts[inner, 2]
    r_def = np.hypot(pts[inner, 0] + disp[inner, 0], pts[inner, 1] + disp[inner, 1])

    z_all = pts[:, 2]
    edges = np.linspace(z_all.min(), z_all.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(z_in, edges) - 1, 0, n_bins - 1)
    prof = np.array([r_def[idx == b].mean() if np.any(idx == b) else np.nan for b in range(n_bins)])
    good = ~np.isnan(prof)
    prof = np.interp(centers, centers[good], prof[good])
    return centers, prof


def make_array(name: str, ncomp: int = 1) -> vtk.vtkDoubleArray:
    arr = vtk.vtkDoubleArray()
    arr.SetName(name)
    arr.SetNumberOfComponents(ncomp)
    return arr


def remove_array(cell_data: vtk.vtkCellData, name: str) -> None:
    if cell_data.GetArray(name) is not None:
        cell_data.RemoveArray(name)


def main() -> None:
    args = parse_args()
    result_path = Path(args.result)
    growth_path = Path(args.growth_mesh)
    output_path = Path(args.output)

    if output_path.resolve() == growth_path.resolve() and not args.overwrite:
        raise RuntimeError("Use --overwrite when --output is the same as --growth-mesh.")
    if output_path.resolve() == growth_path.resolve():
        shutil.copy2(growth_path, growth_path.with_suffix(growth_path.suffix + ".bak"))

    result = read_grid(result_path)
    growth = read_grid(growth_path)
    stresses = read_cell_stresses(result, args.stress_array, args.stress_location)
    growth_ids = cell_ids(growth)

    missing = sorted(set(growth_ids) - set(stresses))
    if missing:
        raise RuntimeError(f"Result VTU is missing stresses for {len(missing)} growth mesh cells.")

    resolved = []
    for cell_id, global_id in enumerate(growth_ids):
        basis = cylindrical_basis(cell_centroid(growth, cell_id))
        sigma = stresses[global_id]
        resolved.append(
            (
                float(basis[:, 0] @ sigma @ basis[:, 0]),
                float(basis[:, 1] @ sigma @ basis[:, 1]),
                float(basis[:, 2] @ sigma @ basis[:, 2]),
            )
        )

    sigma_rr_values = np.array([s[0] for s in resolved])
    sigma_tt_values = np.array([s[1] for s in resolved])
    sigma_zz_values = np.array([s[2] for s in resolved])
    target_hoop = float(np.median(sigma_tt_values)) if args.target_hoop is None else args.target_hoop
    target_axial = float(np.median(sigma_zz_values)) if args.target_axial is None else args.target_axial

    hoop_scale = max(abs(target_hoop), 1.0)
    axial_scale = max(abs(target_axial), 1.0)
    radial_scale = max(abs(args.target_radial), 1.0)

    # Eq. 3 wall-shear term: current and homeostatic lumen-radius profiles r_i(z).
    cur_centers = cur_prof = hom_centers = hom_prof = None
    if args.growth_law == "eq3":
        pts, disp = grid_points_displacement(result)
        cur_centers, cur_prof = lumen_profile(pts, disp, args.lumen_bins)
        if args.homeostatic_lumen is None:
            # First pass / no reference: treat the current lumen as homeostatic
            # (shear term is then inactive this iteration).
            hom_centers, hom_prof = cur_centers, cur_prof.copy()
        else:
            data = np.loadtxt(args.homeostatic_lumen)
            hom_centers, hom_prof = data[:, 0], data[:, 1]

    fg_arr = make_array(args.growth_array, 9)
    sigma_arr = make_array("Resolved_sigma_rr_tt_zz", 3)
    drive_arr = make_array("Growth_drive_rr_tt_zz", 3)
    stretch_arr = make_array("Growth_stretch_rr_tt_zz", 3)
    det_arr = make_array("Growth_det")

    for cell_id, (sigma_rr, sigma_tt, sigma_zz) in enumerate(resolved):
        basis = cylindrical_basis(cell_centroid(growth, cell_id))
        fg_old = np.array(get_growth_tuple(growth, cell_id, args.growth_array), dtype=float).reshape(3, 3)
        g_rr, g_tt, g_zz = project_local_diagonal(fg_old, basis)

        drive_rr = (sigma_rr - args.target_radial) / radial_scale
        drive_tt = (sigma_tt - target_hoop) / hoop_scale
        drive_zz = (sigma_zz - target_axial) / axial_scale

        if args.growth_law == "eq3":
            # Alford & Taber (2008), Eq. 3. drive_tt and drive_zz are already the
            # normalized stress excesses (sigma/sigma_hat - 1). The wall-shear excess
            # tau_w/tau_hat - 1 = (r_hat_i/r_i)^3 - 1 at the cell's axial station
            # (Poiseuille shear with constant Q,mu; effect on deformation ignored).
            z_c = cell_centroid(growth, cell_id)[2]
            r_i = float(np.interp(z_c, cur_centers, cur_prof))
            r_hat = float(np.interp(z_c, hom_centers, hom_prof))
            drive_shear = (r_hat / max(r_i, 1.0e-9)) ** 3 - 1.0

            rate_r = args.gain_radial * drive_tt
            rate_theta = args.gain_circ * drive_tt + args.gain_shear * drive_shear
            rate_s = args.gain_axial * drive_zz

            g_rr = log_update_rate(g_rr, rate_r, args)
            g_tt = log_update_rate(g_tt, rate_theta, args)
            g_zz = log_update_rate(g_zz, rate_s, args)
            drive_rr = drive_shear  # store shear excess in the radial diagnostic slot
        elif args.growth_law == "radial":
            # Wall-thickening law: relieve hoop over-stress by growing radially.
            # More wall thickness lowers sigma_hoop ~ p*r/t, i.e. negative feedback.
            # g_tt = g_zz = 1, so there is no circumferential dilation to amplify stress.
            gain_r = args.gain_radial if args.gain_radial > 0.0 else args.gain_hoop
            g_rr = log_update(g_rr, drive_tt, gain_r, args)
            g_tt = 1.0
            g_zz = 1.0
        else:
            # Tangential law (original): grow circumferentially/axially from over-stress.
            g_tt = log_update(g_tt, drive_tt, args.gain_hoop, args)
            g_zz = log_update(g_zz, drive_zz, args.gain_axial, args)

            if args.radial_mode == "reciprocal":
                g_rr = float(np.clip(1.0 / (g_tt * g_zz), args.min_growth, args.max_growth))
            elif args.radial_mode == "unity":
                g_rr = 1.0
            else:
                g_rr = log_update(g_rr, drive_rr, args.gain_radial, args)

        fg_new = basis @ np.diag([g_rr, g_tt, g_zz]) @ basis.T
        det_fg = float(np.linalg.det(fg_new))
        if det_fg <= 0.0:
            raise RuntimeError(f"Updated Growth_Fg has non-positive determinant at cell {cell_id}.")

        fg_arr.InsertNextTuple(tuple(fg_new.reshape(-1)))
        sigma_arr.InsertNextTuple((sigma_rr, sigma_tt, sigma_zz))
        drive_arr.InsertNextTuple((drive_rr, drive_tt, drive_zz))
        stretch_arr.InsertNextTuple((g_rr, g_tt, g_zz))
        det_arr.InsertNextValue(det_fg)

    cell_data = growth.GetCellData()
    for name in (
        args.growth_array,
        "Resolved_sigma_rr_tt_zz",
        "Growth_drive_rr_tt_zz",
        "Growth_stretch_rr_tt_zz",
        "Growth_det",
    ):
        remove_array(cell_data, name)

    cell_data.AddArray(fg_arr)
    cell_data.AddArray(sigma_arr)
    cell_data.AddArray(drive_arr)
    cell_data.AddArray(stretch_arr)
    cell_data.AddArray(det_arr)
    write_grid(output_path, growth)

    print(f"Wrote {output_path}")
    print(f"Targets: hoop={target_hoop:.6g}, axial={target_axial:.6g}, radial={args.target_radial:.6g}")
    print(f"Hoop stress range: {sigma_tt_values.min():.6g} to {sigma_tt_values.max():.6g}")
    print(f"Axial stress range: {sigma_zz_values.min():.6g} to {sigma_zz_values.max():.6g}")


if __name__ == "__main__":
    main()
