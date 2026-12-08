import numpy as np
import pytest

from server.compliant_wall import (
    TubeWall, axial_window, build_tube_mesh, cardiac_fraction,
    polygon_tube_volume_m3, pressure_pa,
)


def test_thin_wall_pulse_is_a_few_percent_of_radius():
    wall = TubeWall()
    dia = wall.radial_displacement_m(wall.p_diastolic_mmhg * 133.322)
    sys = wall.radial_displacement_m(wall.p_systolic_mmhg * 133.322)
    assert 0.10e-3 < dia < 0.30e-3
    assert 0.05e-3 < sys - dia < 0.15e-3
    assert (sys - dia) / wall.radius_m < 0.08


def test_waveform_hits_diastole_and_systole():
    wall = TubeWall()
    assert cardiac_fraction(0.398 * wall.cycle_s, wall.cycle_s) == 0.0
    assert cardiac_fraction(0.152 * wall.cycle_s, wall.cycle_s) == 1.0
    assert pressure_pa(0.398 * wall.cycle_s, wall) == pytest.approx(wall.p_diastolic_mmhg * 133.322)
    assert pressure_pa(0.152 * wall.cycle_s, wall) == pytest.approx(wall.p_systolic_mmhg * 133.322)


def test_ends_of_the_tube_do_not_move():
    assert axial_window(0.0, 0.03) == 0.0
    assert axial_window(0.03, 0.03) == 0.0
    assert axial_window(0.015, 0.03) == 1.0


def test_tube_mesh_is_closed_and_fills_the_polygon():
    wall = TubeWall()
    text, points, tets, markers = build_tube_mesh(wall, n_theta=12, n_axial=4, n_radial=3)
    assert text.startswith("NDIME= 3")
    volumes = []
    for tet in tets:
        a, b, c, d = points[list(tet)]
        volumes.append(np.linalg.det(np.stack((b - a, c - a, d - a), axis=1)) / 6.0)
    volumes = np.asarray(volumes)
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(polygon_tube_volume_m3(wall, 12), rel=1e-9)
    assert markers["inlet"] and markers["outlet"] and markers["wall"]
    assert np.allclose(points[np.unique(markers["inlet"]), 0], 0.0)
    assert np.allclose(points[np.unique(markers["outlet"]), 0], wall.length_m)
    wall_radius = np.linalg.norm(points[np.unique(markers["wall"])][:, 1:], axis=1)
    assert np.allclose(wall_radius, wall.radius_m)
