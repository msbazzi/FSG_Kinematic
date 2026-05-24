#!/usr/bin/env python3
"""Generate a hollow cylinder with a thinner middle section for svMultiPhysics.

The generated volume VTU also carries the external cell data currently used by
the kinematic-growth implementation:

* Growth_Fg: 9-component row-major growth tensor, initialized to identity.
* Material_C10: cell-wise Neo-Hookean C10.
* Material_Kpen: cell-wise volumetric penalty.
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import vtk


ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / "mesh_cylinder"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=float, default=10.0)
    parser.add_argument("--inner-radius", type=float, default=1.0)
    parser.add_argument("--outer-radius", type=float, default=1.30)
    parser.add_argument(
        "--middle-fraction",
        type=float,
        default=0.25,
        help="Axial fraction occupied by the thinner middle region.",
    )
    parser.add_argument(
        "--middle-thickness-scale",
        type=float,
        default=0.5,
        help="Middle wall thickness divided by nominal wall thickness.",
    )
    parser.add_argument("--n-theta", type=int, default=24)
    parser.add_argument("--n-axial", type=int, default=24)
    parser.add_argument("--n-radial", type=int, default=3)
    parser.add_argument("--c10", type=float, default=5.0e4)
    parser.add_argument("--kpen", type=float, default=5.0e5)
    parser.add_argument(
        "--diag-seed",
        type=int,
        default=17,
        help="Seed for the deterministic face-diagonal pattern.",
    )
    parser.add_argument(
        "--ring-twist",
        type=float,
        default=0.35,
        help="Mesh-only twist in turns over the cylinder length; the circular geometry is unchanged.",
    )
    parser.add_argument(
        "--output",
        default=str(MESH_DIR / "growth_properties.vtu"),
        help="Volume VTU path referenced by solver.xml.",
    )
    return parser.parse_args()


def thin_window(z: float, length: float, middle_fraction: float) -> float:
    """Raised-cosine thinning window equal to 1 at the cylinder center."""
    half_width = 0.5 * length * middle_fraction
    if half_width <= 0.0:
        return 0.0

    distance = abs(z - 0.5 * length)
    if distance >= half_width:
        return 0.0

    return 0.5 * (1.0 + math.cos(math.pi * distance / half_width))


def outer_radius_at_z(z: float, args: argparse.Namespace) -> float:
    nominal_thickness = args.outer_radius - args.inner_radius
    if nominal_thickness <= 0.0:
        raise ValueError("--outer-radius must be greater than --inner-radius.")
    if not 0.0 < args.middle_thickness_scale <= 1.0:
        raise ValueError("--middle-thickness-scale must be in (0, 1].")
    if not 0.0 < args.middle_fraction < 1.0:
        raise ValueError("--middle-fraction must be in (0, 1).")

    thinning = 1.0 - args.middle_thickness_scale
    thickness = nominal_thickness * (1.0 - thinning * thin_window(z, args.length, args.middle_fraction))
    return args.inner_radius + thickness


def point_id(k: int, j: int, i: int, n_radial: int, n_theta: int) -> int:
    return (k * (n_radial + 1) + j) * n_theta + (i % n_theta)


def add_node_ids(data_set: vtk.vtkDataSet) -> None:
    node_ids = vtk.vtkIntArray()
    node_ids.SetName("GlobalNodeID")
    for i in range(data_set.GetNumberOfPoints()):
        node_ids.InsertNextValue(i + 1)
    data_set.GetPointData().AddArray(node_ids)


def add_element_ids(data_set: vtk.vtkDataSet) -> None:
    elem_ids = vtk.vtkIntArray()
    elem_ids.SetName("GlobalElementID")
    for i in range(data_set.GetNumberOfCells()):
        elem_ids.InsertNextValue(i + 1)
    data_set.GetCellData().AddArray(elem_ids)


def signed_tet_volume(points: vtk.vtkPoints, ids: list[int]) -> float:
    p0 = points.GetPoint(ids[0])
    p1 = points.GetPoint(ids[1])
    p2 = points.GetPoint(ids[2])
    p3 = points.GetPoint(ids[3])
    a = [p1[d] - p0[d] for d in range(3)]
    b = [p2[d] - p0[d] for d in range(3)]
    c = [p3[d] - p0[d] for d in range(3)]
    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    ) / 6.0


def add_tet(grid: vtk.vtkUnstructuredGrid, ids: list[int]) -> None:
    if signed_tet_volume(grid.GetPoints(), ids) < 0.0:
        ids = [ids[0], ids[2], ids[1], ids[3]]

    tet = vtk.vtkTetra()
    for local_id, global_id in enumerate(ids):
        tet.GetPointIds().SetId(local_id, global_id)
    grid.InsertNextCell(tet.GetCellType(), tet.GetPointIds())


def add_tri(poly: vtk.vtkPolyData, ids: list[int]) -> None:
    tri = vtk.vtkTriangle()
    for local_id, point_id_value in enumerate(ids):
        tri.GetPointIds().SetId(local_id, point_id_value)
    poly.InsertNextCell(tri.GetCellType(), tri.GetPointIds())


def make_points(args: argparse.Namespace) -> vtk.vtkPoints:
    points = vtk.vtkPoints()
    for k in range(args.n_axial + 1):
        z = args.length * k / args.n_axial
        outer_radius = outer_radius_at_z(z, args)
        phase = 2.0 * math.pi * args.ring_twist * k / args.n_axial
        for j in range(args.n_radial + 1):
            s = j / args.n_radial
            r = args.inner_radius + s * (outer_radius - args.inner_radius)
            for i in range(args.n_theta):
                theta = 2.0 * math.pi * i / args.n_theta + phase
                points.InsertNextPoint(r * math.cos(theta), r * math.sin(theta), z)
    return points


def face_diagonal(quad_ids: list[int], seed: int) -> int:
    key = ",".join(str(i) for i in sorted(quad_ids)) + f":{seed}"
    digest = hashlib.blake2b(key.encode("ascii"), digest_size=1).digest()
    return digest[0] & 1


def triangulate_quad(quad_ids: list[int], seed: int) -> list[list[int]]:
    a, b, c, d = quad_ids
    if face_diagonal(quad_ids, seed) == 0:
        return [[a, b, c], [a, c, d]]
    return [[a, b, d], [b, c, d]]


def add_face_center_tets(grid: vtk.vtkUnstructuredGrid, hex_ids: list[int], seed: int) -> None:
    points = grid.GetPoints()
    center = [0.0, 0.0, 0.0]
    for point_id_value in hex_ids:
        point = points.GetPoint(point_id_value)
        center[0] += point[0]
        center[1] += point[1]
        center[2] += point[2]
    center_id = points.InsertNextPoint(center[0] / 8.0, center[1] / 8.0, center[2] / 8.0)

    v000, v001, v010, v011, v100, v101, v110, v111 = hex_ids
    faces = [
        [v000, v001, v011, v010],
        [v100, v110, v111, v101],
        [v000, v100, v101, v001],
        [v010, v011, v111, v110],
        [v000, v010, v110, v100],
        [v001, v101, v111, v011],
    ]

    for face in faces:
        for tri in triangulate_quad(face, seed):
            add_tet(grid, [center_id, *tri])


def make_volume_mesh(args: argparse.Namespace) -> vtk.vtkUnstructuredGrid:
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(make_points(args))

    for k in range(args.n_axial):
        for j in range(args.n_radial):
            for i in range(args.n_theta):
                v000 = point_id(k, j, i, args.n_radial, args.n_theta)
                v001 = point_id(k, j, i + 1, args.n_radial, args.n_theta)
                v010 = point_id(k, j + 1, i, args.n_radial, args.n_theta)
                v011 = point_id(k, j + 1, i + 1, args.n_radial, args.n_theta)
                v100 = point_id(k + 1, j, i, args.n_radial, args.n_theta)
                v101 = point_id(k + 1, j, i + 1, args.n_radial, args.n_theta)
                v110 = point_id(k + 1, j + 1, i, args.n_radial, args.n_theta)
                v111 = point_id(k + 1, j + 1, i + 1, args.n_radial, args.n_theta)

                add_face_center_tets(
                    grid,
                    [v000, v001, v010, v011, v100, v101, v110, v111],
                    args.diag_seed,
                )

    add_node_ids(grid)
    add_element_ids(grid)
    add_cell_data(grid, args)
    return grid


def cell_centroid(grid: vtk.vtkUnstructuredGrid, cell_id: int) -> tuple[float, float, float]:
    cell = grid.GetCell(cell_id)
    ids = cell.GetPointIds()
    centroid = [0.0, 0.0, 0.0]
    for i in range(ids.GetNumberOfIds()):
        point = grid.GetPoint(ids.GetId(i))
        centroid[0] += point[0]
        centroid[1] += point[1]
        centroid[2] += point[2]
    npts = ids.GetNumberOfIds()
    return (centroid[0] / npts, centroid[1] / npts, centroid[2] / npts)


def add_cell_data(grid: vtk.vtkUnstructuredGrid, args: argparse.Namespace) -> None:
    fg = vtk.vtkDoubleArray()
    fg.SetName("Growth_Fg")
    fg.SetNumberOfComponents(9)

    c10 = vtk.vtkDoubleArray()
    c10.SetName("Material_C10")

    kpen = vtk.vtkDoubleArray()
    kpen.SetName("Material_Kpen")

    region = vtk.vtkIntArray()
    region.SetName("ThinRegion")

    local_thickness = vtk.vtkDoubleArray()
    local_thickness.SetName("WallThickness")

    middle_start = 0.5 * args.length * (1.0 - args.middle_fraction)
    middle_end = 0.5 * args.length * (1.0 + args.middle_fraction)
    identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    for cell_id in range(grid.GetNumberOfCells()):
        _, _, z = cell_centroid(grid, cell_id)
        thickness = outer_radius_at_z(z, args) - args.inner_radius

        fg.InsertNextTuple(identity)
        c10.InsertNextValue(args.c10)
        kpen.InsertNextValue(args.kpen)
        region.InsertNextValue(1 if middle_start <= z <= middle_end else 0)
        local_thickness.InsertNextValue(thickness)

    cell_data = grid.GetCellData()
    cell_data.AddArray(fg)
    cell_data.AddArray(c10)
    cell_data.AddArray(kpen)
    cell_data.AddArray(region)
    cell_data.AddArray(local_thickness)


def localize_surface(points: vtk.vtkPoints, global_tris: list[list[int]]) -> vtk.vtkPolyData:
    poly = vtk.vtkPolyData()
    surface_points = vtk.vtkPoints()
    global_to_local: dict[int, int] = {}
    local_to_global: list[int] = []

    poly.Allocate(len(global_tris))
    for tri in global_tris:
        local_tri = []
        for global_id in tri:
            if global_id not in global_to_local:
                global_to_local[global_id] = surface_points.InsertNextPoint(points.GetPoint(global_id))
                local_to_global.append(global_id)
            local_tri.append(global_to_local[global_id])
        add_tri(poly, local_tri)

    poly.SetPoints(surface_points)

    node_ids = vtk.vtkIntArray()
    node_ids.SetName("GlobalNodeID")
    for global_id in local_to_global:
        node_ids.InsertNextValue(global_id + 1)
    poly.GetPointData().AddArray(node_ids)
    add_element_ids(poly)
    return poly


def make_surfaces(args: argparse.Namespace, volume_points: vtk.vtkPoints) -> dict[str, vtk.vtkPolyData]:
    start_tris: list[list[int]] = []
    end_tris: list[list[int]] = []
    inner_tris: list[list[int]] = []
    outer_tris: list[list[int]] = []

    for j in range(args.n_radial):
        for i in range(args.n_theta):
            a = point_id(0, j, i, args.n_radial, args.n_theta)
            b = point_id(0, j, i + 1, args.n_radial, args.n_theta)
            c = point_id(0, j + 1, i, args.n_radial, args.n_theta)
            d = point_id(0, j + 1, i + 1, args.n_radial, args.n_theta)
            start_tris.extend(triangulate_quad([a, b, d, c], args.diag_seed))

            a = point_id(args.n_axial, j, i, args.n_radial, args.n_theta)
            b = point_id(args.n_axial, j, i + 1, args.n_radial, args.n_theta)
            c = point_id(args.n_axial, j + 1, i, args.n_radial, args.n_theta)
            d = point_id(args.n_axial, j + 1, i + 1, args.n_radial, args.n_theta)
            end_tris.extend(triangulate_quad([a, c, d, b], args.diag_seed))

    for k in range(args.n_axial):
        for i in range(args.n_theta):
            a = point_id(k, 0, i, args.n_radial, args.n_theta)
            b = point_id(k, 0, i + 1, args.n_radial, args.n_theta)
            c = point_id(k + 1, 0, i, args.n_radial, args.n_theta)
            d = point_id(k + 1, 0, i + 1, args.n_radial, args.n_theta)
            inner_tris.extend(triangulate_quad([a, c, d, b], args.diag_seed))

            a = point_id(k, args.n_radial, i, args.n_radial, args.n_theta)
            b = point_id(k, args.n_radial, i + 1, args.n_radial, args.n_theta)
            c = point_id(k + 1, args.n_radial, i, args.n_radial, args.n_theta)
            d = point_id(k + 1, args.n_radial, i + 1, args.n_radial, args.n_theta)
            outer_tris.extend(triangulate_quad([a, b, d, c], args.diag_seed))

    return {
        "start": localize_surface(volume_points, start_tris),
        "end": localize_surface(volume_points, end_tris),
        "inner": localize_surface(volume_points, inner_tris),
        "outer": localize_surface(volume_points, outer_tris),
    }


def write_vtu(path: Path, grid: vtk.vtkUnstructuredGrid) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetDataModeToAscii()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write {path}")


def write_vtp(path: Path, poly: vtk.vtkPolyData) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(poly)
    writer.SetDataModeToAscii()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write {path}")


def main() -> None:
    args = parse_args()
    if args.n_theta < 8:
        raise ValueError("--n-theta must be at least 8.")
    if args.n_axial < 4:
        raise ValueError("--n-axial must be at least 4.")
    if args.n_radial < 1:
        raise ValueError("--n-radial must be at least 1.")

    output_path = Path(args.output)
    mesh_dir = output_path.parent
    surface_dir = mesh_dir / "mesh-surfaces"

    grid = make_volume_mesh(args)
    surfaces = make_surfaces(args, grid.GetPoints())

    write_vtu(output_path, grid)
    write_vtu(mesh_dir / "mesh-complete.mesh.vtu", grid)
    for name, surface in surfaces.items():
        write_vtp(surface_dir / f"{name}.vtp", surface)

    nominal_t = args.outer_radius - args.inner_radius
    middle_t = nominal_t * args.middle_thickness_scale
    print(f"Wrote {output_path}")
    print(f"Cells: {grid.GetNumberOfCells()}, points: {grid.GetNumberOfPoints()}")
    print(f"Nominal thickness: {nominal_t:.6g}; thinnest middle thickness: {middle_t:.6g}")
    print(f"Middle region: {100.0 * args.middle_fraction:.1f}% of length")


if __name__ == "__main__":
    main()
