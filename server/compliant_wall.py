"""Quasi-static thin-wall motion for a straight tube.

The fluid mesh stays the lumen only. Each wall node moves radially by the
linear thin-tube law (axial strain prevented):

    u_r = (1 - nu^2) * R^2 / (E * h) * (P - P_ext)

Displacement is measured from the unloaded radius and multiplied by
sin(pi x / L), so the inlet and outlet rings stay fixed. This is a soft
wall: the lumen volume changes with pressure. It is not a 3D solid with
inertia, bending or a separate structural mesh.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Same landmarks as server/cca_waveform.py. Linear interpolation, so the SU2
# Python (3.14) does not need scipy. Peak and trough are then scaled to the
# requested PSV/EDV, as the spline version does.
_LANDMARKS = np.array([
    (0.000, 0.75), (0.050, 1.00), (0.100, 2.05), (0.152, 2.79), (0.200, 1.85),
    (0.280, 0.95), (0.340, 0.60), (0.398, 0.50), (0.450, 0.68), (0.600, 0.78),
    (0.800, 0.80), (1.000, 0.75),
], dtype=float)
_T = _LANDMARKS[:, 0]
_Q = _LANDMARKS[:, 1]
_QMIN = float(_Q.min())
_QMAX = float(_Q.max())

MMHG_TO_PA = 133.322


@dataclass(frozen=True)
class TubeWall:
    radius_m: float = 0.003
    length_m: float = 0.030
    thickness_m: float = 0.0006
    young_pa: float = 700_000.0
    poisson: float = 0.45
    p_diastolic_mmhg: float = 80.0
    p_systolic_mmhg: float = 120.0
    cycle_s: float = 0.8
    psv_cms: float = 90.0
    edv_cms: float = 20.0

    @property
    def compliance_m_per_pa(self) -> float:
        return (1.0 - self.poisson ** 2) * self.radius_m ** 2 / (self.young_pa * self.thickness_m)

    def radial_displacement_m(self, pressure_pa: float, p_ext_pa: float = 0.0) -> float:
        return self.compliance_m_per_pa * (pressure_pa - p_ext_pa)


def cardiac_fraction(time_s: float, cycle_s: float) -> float:
    """0 at the waveform trough, 1 at the peak."""
    x = np.mod(time_s / cycle_s, 1.0)
    q = float(np.interp(x, _T, _Q))
    return (q - _QMIN) / (_QMAX - _QMIN)


def inlet_velocity_ms(time_s: float, wall: TubeWall) -> float:
    frac = cardiac_fraction(time_s, wall.cycle_s)
    return (wall.edv_cms + (wall.psv_cms - wall.edv_cms) * frac) / 100.0


def pressure_pa(time_s: float, wall: TubeWall) -> float:
    """In-phase with the inlet velocity: diastole at the trough, systole at the peak."""
    frac = cardiac_fraction(time_s, wall.cycle_s)
    mmhg = wall.p_diastolic_mmhg + (wall.p_systolic_mmhg - wall.p_diastolic_mmhg) * frac
    return mmhg * MMHG_TO_PA


def axial_window(x_m: float, length_m: float) -> float:
    if x_m <= 0.0 or x_m >= length_m:
        return 0.0
    return float(np.sin(np.pi * x_m / length_m))


def _signed_volume(points, tet) -> float:
    a, b, c, d = (points[i] for i in tet)
    return float(np.linalg.det(np.stack((b - a, c - a, d - a), axis=1))) / 6.0


def _prism_tets(points, bottom, top):
    b0, b1, b2 = bottom
    t0, t1, t2 = top
    tets = []
    for tet in ((b0, b1, b2, t2), (b0, b1, t2, t1), (b0, t1, t2, t0)):
        if _signed_volume(points, tet) < 0:
            tet = (tet[0], tet[2], tet[1], tet[3])
        tets.append(tet)
    return tets


def build_tube_mesh(wall: TubeWall | None = None, n_theta: int = 12, n_axial: int = 16, n_radial: int = 2):
    """Structured tet mesh of a straight tube. Returns (su2_text, points, tets, markers)."""
    wall = wall or TubeWall()
    if n_theta < 6 or n_axial < 2 or not 1 <= n_radial <= 4:
        raise ValueError("tube mesh needs n_theta>=6, n_axial>=2 and 1 to 4 radial layers")
    stride = 1 + n_radial * n_theta
    n_k = n_axial + 1
    points = np.zeros((n_k * stride, 3))
    for k in range(n_k):
        x = wall.length_m * k / n_axial
        base = k * stride
        points[base] = (x, 0.0, 0.0)
        for ring in range(1, n_radial + 1):
            radius = wall.radius_m * ring / n_radial
            for j in range(n_theta):
                ang = 2.0 * np.pi * j / n_theta
                points[base + 1 + (ring - 1) * n_theta + j] = (
                    x, radius * np.cos(ang), radius * np.sin(ang))

    def pid(k, ring, j=0):
        base = k * stride
        if ring == 0:
            return base
        return base + 1 + (ring - 1) * n_theta + (j % n_theta)

    # Outer layer is a hex (inner ring, outer ring) split into 6 tets. The
    # diagonal choice matches the center prism, so the interface is not a crack.
    hex_pattern = (
        (0, 1, 2, 6), (0, 1, 6, 5), (0, 4, 5, 6),
        (0, 4, 6, 7), (0, 2, 3, 6), (0, 3, 6, 7),
    )
    tets = []
    for k in range(n_axial):
        for j in range(n_theta):
            tets.extend(_prism_tets(
                points,
                (pid(k, 0), pid(k, 1, j), pid(k, 1, j + 1)),
                (pid(k + 1, 0), pid(k + 1, 1, j), pid(k + 1, 1, j + 1)),
            ))
            for layer in range(1, n_radial):
                # 0 inner j, 1 outer j, 2 outer j+1, 3 inner j+1, then the same at k+1.
                ids = (
                    pid(k, layer, j), pid(k, layer + 1, j), pid(k, layer + 1, j + 1), pid(k, layer, j + 1),
                    pid(k + 1, layer, j), pid(k + 1, layer + 1, j),
                    pid(k + 1, layer + 1, j + 1), pid(k + 1, layer, j + 1),
                )
                for pattern in hex_pattern:
                    tet = tuple(ids[i] for i in pattern)
                    if _signed_volume(points, tet) < 0:
                        tet = (tet[0], tet[2], tet[1], tet[3])
                    tets.append(tet)

    faces: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for tet in tets:
        for tri in ((tet[0], tet[1], tet[2]), (tet[0], tet[1], tet[3]),
                    (tet[0], tet[2], tet[3]), (tet[1], tet[2], tet[3])):
            key = tuple(sorted(tri))
            faces.setdefault(key, []).append(tri)
    boundary = [tris[0] for tris in faces.values() if len(tris) == 1]
    center = points.mean(axis=0)

    def outward(tri):
        a, b, c = points[list(tri)]
        normal = np.cross(b - a, c - a)
        if np.dot(normal, (a + b + c) / 3.0 - center) < 0:
            return (tri[0], tri[2], tri[1])
        return tri

    markers = {"inlet": [], "outlet": [], "wall": []}
    x_tol = 1e-8 * wall.length_m
    for tri in boundary:
        tri = outward(tri)
        xs = points[list(tri), 0]
        if np.all(np.abs(xs) <= x_tol):
            markers["inlet"].append(tri)
        elif np.all(np.abs(xs - wall.length_m) <= x_tol):
            markers["outlet"].append(tri)
        else:
            markers["wall"].append(tri)

    lines = ["NDIME= 3", f"NELEM= {len(tets)}"]
    lines += ["10 " + " ".join(str(i) for i in tet) for tet in tets]
    lines += [f"NPOIN= {len(points)}"]
    lines += [f"{x:.12g} {y:.12g} {z:.12g} {i}" for i, (x, y, z) in enumerate(points)]
    lines += [f"NMARK= {len(markers)}"]
    for name in ("wall", "inlet", "outlet"):
        triangles = markers[name]
        lines += [f"MARKER_TAG= {name}", f"MARKER_ELEMS= {len(triangles)}"]
        lines += ["5 " + " ".join(str(i) for i in tri) for tri in triangles]
    return "\n".join(lines) + "\n", points, tets, markers


def polygon_tube_volume_m3(wall: TubeWall, n_theta: int) -> float:
    """Exact volume of a regular polygonal prism with vertices on the tube radius."""
    area = 0.5 * n_theta * wall.radius_m ** 2 * np.sin(2.0 * np.pi / n_theta)
    return float(area * wall.length_m)
