#!/usr/bin/env python3
"""Two cardiac cycles in a straight tube with a pressure-driven soft wall.

Run with the Python that has pysu2 (this machine: python3.14) and
PYTHONPATH pointing at the SU2 bin directory:

    PYTHONPATH="$HOME/su2-project/install/bin" python3.14 scripts/run_compliant_tube.py \\
        --output outputs/compliant_wall_tube

The wall displacement is the thin-tube law in server/compliant_wall.py,
applied to the SU2 mesh through SetMarkerCustomDisplacement. Inlet velocity
and outlet pressure follow one carotid-shaped wave. Outlet pressure is
passed to SU2 relative to diastole; the wall law adds diastole back, so the
lumen sees 80–120 mmHg while the incompressible solver does not start from
a large absolute pressure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.compliant_wall import (  # noqa: E402
    MMHG_TO_PA, TubeWall, axial_window, build_tube_mesh, inlet_velocity_ms, pressure_pa,
)


def config_text(time_iter: int, time_step: float, wall: TubeWall) -> str:
    max_time = time_iter * time_step
    return f"""% Straight tube, incompressible blood, deforming thin wall.
SOLVER= INC_NAVIER_STOKES
KIND_TURB_MODEL= NONE
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

INC_DENSITY_MODEL= CONSTANT
INC_ENERGY_EQUATION= NO
INC_NONDIM= DIMENSIONAL
INC_DENSITY_INIT= 1050.0
INC_VELOCITY_INIT= (0.0, 0.0, 0.0)
FLUID_MODEL= CONSTANT_DENSITY
VISCOSITY_MODEL= CONSTANT_VISCOSITY
MU_CONSTANT= 0.0035

MARKER_HEATFLUX= ( wall, 0.0 )
MARKER_INLET= ( inlet, 293.0, 0.20, 1.0, 0.0, 0.0 )
MARKER_OUTLET= ( outlet, 0.0 )
INC_INLET_TYPE= VELOCITY_INLET
INC_OUTLET_TYPE= PRESSURE_OUTLET
MARKER_PLOTTING= ( wall )
MARKER_MONITORING= ( wall )

TIME_DOMAIN= YES
TIME_STEP= {time_step}
MAX_TIME= {max_time}
TIME_MARCHING= DUAL_TIME_STEPPING-2ND_ORDER
TIME_ITER= {time_iter}
INNER_ITER= 20

NUM_METHOD_GRAD= GREEN_GAUSS
CFL_NUMBER= 100.0
CONV_NUM_METHOD_FLOW= FDS
MUSCL_FLOW= NO
TIME_DISCRE_FLOW= EULER_IMPLICIT
LINEAR_SOLVER= FGMRES
LINEAR_SOLVER_PREC= ILU
LINEAR_SOLVER_ERROR= 1E-4
LINEAR_SOLVER_ITER= 10
CONV_RESIDUAL_MINVAL= -12
CONV_STARTITER= 100000

DEFORM_MESH= YES
MARKER_DEFORM_MESH= ( wall )
DEFORM_NONLINEAR_ITER= 1
DEFORM_LINEAR_SOLVER= FGMRES
DEFORM_LINEAR_SOLVER_PREC= ILU
DEFORM_LINEAR_SOLVER_ERROR= 1E-8
DEFORM_LINEAR_SOLVER_ITER= 300
DEFORM_STIFFNESS_TYPE= INVERSE_VOLUME

MESH_FILENAME= tube.su2
MESH_FORMAT= SU2
TABULAR_FORMAT= CSV
OUTPUT_WRT_FREQ= 100000
SCREEN_WRT_FREQ_INNER= 100
SCREEN_OUTPUT= (TIME_ITER, INNER_ITER, RMS_PRESSURE)
OUTPUT_FILES= (RESTART)
VOLUME_OUTPUT= (COORDINATES, SOLUTION, PRIMITIVE)
CONV_FILENAME= history
RESTART_FILENAME= restart
SOLUTION_FILENAME= solution
VOLUME_FILENAME= flow
"""


def _vertex_normal(driver, marker, vertex):
    normal = -np.asarray(driver.GetMarkerVertexNormals(marker, vertex, False), dtype=float)
    return normal, float(np.linalg.norm(normal))


def _area_pressure(driver, marker, pressure_index):
    prims = driver.MarkerPrimitives(marker)
    n = driver.GetNumberMarkerNodes(marker)
    area = 0.0
    weighted = 0.0
    pressures = np.zeros(n)
    for vertex in range(n):
        normal, a = _vertex_normal(driver, marker, vertex)
        pressures[vertex] = float(prims(vertex, pressure_index))
        area += a
        weighted += pressures[vertex] * a
    return pressures, (weighted / area if area else 0.0)


def _flow(driver, marker, velocity_index):
    prims = driver.MarkerPrimitives(marker)
    flow = 0.0
    n = driver.GetNumberMarkerNodes(marker) if marker >= 0 else 0
    for vertex in range(n):
        point = driver.GetMarkerNode(marker, vertex)
        if not driver.GetNodeDomain(point):
            continue
        normal, _ = _vertex_normal(driver, marker, vertex)
        vel = [float(prims(vertex, velocity_index[d])) for d in range(3)]
        flow += sum(v * n for v, n in zip(vel, normal))
    return flow


def _fluid_volume(driver):
    coords = driver.Coordinates()
    volume = 0.0
    for element in range(driver.GetNumberElements()):
        nodes = list(driver.GetElementNodes(element))
        if len(nodes) != 4:
            continue
        pts = np.array([[float(coords(node, dim)) for dim in range(3)] for node in nodes])
        volume += abs(float(np.linalg.det(pts[1:] - pts[0]))) / 6.0
    return volume


def _wall_radii(driver, marker, wall: TubeWall) -> tuple[float, float, float]:
    """Mid-tube radius, and the min/max radius of the whole wall."""
    coords = driver.MarkerCoordinates(marker)
    mid = []
    all_r = []
    band = wall.length_m / 16.0
    for vertex in range(driver.GetNumberMarkerNodes(marker)):
        x, y, z = (float(v) for v in coords.Get(vertex))
        radius = float(np.hypot(y, z))
        all_r.append(radius)
        if abs(x - 0.5 * wall.length_m) <= band:
            mid.append(radius)
    if not mid:
        raise RuntimeError("no wall nodes at mid-tube")
    return float(np.mean(mid)), float(min(all_r)), float(max(all_r))


def _apply_wall(driver, marker, wall, pressure_pa_nodes, initial):
    n = driver.GetNumberMarkerNodes(marker)
    radii = []
    max_u = 0.0
    for vertex in range(n):
        x, y, z = (float(v) for v in initial.Get(vertex))
        radius = float(np.hypot(y, z))
        if radius < 1e-9:
            driver.SetMarkerCustomDisplacement(marker, vertex, (0.0, 0.0, 0.0))
            continue
        # SU2 pressure is relative to diastole. The wall sees transmural pressure.
        # The mesh is the diastolic lumen (as a CTA would show it). Only the
        # pulse above diastole moves the wall.
        transmural = float(pressure_pa_nodes[vertex]) + wall.p_diastolic_mmhg * MMHG_TO_PA
        ur = wall.radial_displacement_m(transmural - wall.p_diastolic_mmhg * MMHG_TO_PA)
        ur *= axial_window(x, wall.length_m)
        ur = min(max(ur, -0.2 * wall.radius_m), 0.30 * wall.radius_m)
        scale = ur / radius
        driver.SetMarkerCustomDisplacement(marker, vertex, (0.0, y * scale, z * scale))
        max_u = max(max_u, abs(ur))
        if abs(x - 0.5 * wall.length_m) <= 0.51 * wall.length_m / 16:
            radii.append(radius + ur)
    return (float(np.mean(radii)) if radii else wall.radius_m), max_u


def run(output: Path, cycles: float, time_step: float, steps: int | None) -> dict:
    wall = TubeWall()
    n_steps = steps if steps is not None else int(round(cycles * wall.cycle_s / time_step))
    output.mkdir(parents=True, exist_ok=True)
    mesh, _, _, _ = build_tube_mesh(wall, n_theta=12, n_axial=16, n_radial=3)
    (output / "tube.su2").write_text(mesh)
    (output / "tube.cfg").write_text(config_text(n_steps, time_step, wall))
    os.chdir(output)

    from mpi4py import MPI
    import pysu2

    comm = MPI.COMM_WORLD
    driver = pysu2.CSinglezoneDriver("tube.cfg", 1, comm)
    markers = driver.GetMarkerIndices()
    id_wall = markers["wall"]
    id_in = markers["inlet"]
    id_out = markers["outlet"]
    primitive = driver.GetPrimitiveIndices()
    pressure_index = primitive["PRESSURE"]
    velocity_index = [primitive["VELOCITY_X"], primitive["VELOCITY_Y"], primitive["VELOCITY_Z"]]
    initial = driver.MarkerInitialCoordinates(id_wall)
    n_in = driver.GetNumberMarkerNodes(id_in)

    rows = []
    volume_prev = _fluid_volume(driver)
    t0 = time.time()
    with (output / "boundary_flows.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "step", "time_s", "cycle", "v_in_cms", "p_outlet_mmhg", "p_wall_mmhg",
            "radius_mid_mm", "dr_mid_mm", "volume_ml", "q_in_ml_s", "q_out_ml_s",
            "q_stored_ml_s", "elapsed_s",
        ])
        writer.writeheader()
        for step in range(n_steps):
            t = step * time_step
            speed = inlet_velocity_ms(t, wall)
            p_out = pressure_pa(t, wall)
            for vertex in range(n_in):
                driver.SetMarkerCustomInletFlowVar1(id_in, vertex, speed)
                driver.SetMarkerCustomInletFlowDirection(id_in, vertex, [1.0, 0.0, 0.0])
            driver.SetMarkerCustomOutletPressure(id_out, p_out - wall.p_diastolic_mmhg * MMHG_TO_PA)
            nodal_p, p_mean = _area_pressure(driver, id_wall, pressure_index)
            radius, _ = _apply_wall(driver, id_wall, wall, nodal_p, initial)
            driver.CommunicateMeshDisplacements()
            driver.BoundaryConditionsUpdate()
            driver.Preprocess(step)
            driver.Run()
            driver.Postprocess()
            driver.Update()
            stop = driver.Monitor(step)
            driver.Output(step)

            volume = _fluid_volume(driver)
            radius, rmin, rmax = _wall_radii(driver, id_wall, wall)
            q_in = -_flow(driver, id_in, velocity_index)
            q_out = _flow(driver, id_out, velocity_index)
            q_stored = (volume - volume_prev) / time_step
            volume_prev = volume
            row = {
                "step": step + 1,
                "time_s": t,
                "cycle": int(t / wall.cycle_s) + 1,
                "v_in_cms": speed * 100.0,
                "p_outlet_mmhg": p_out / MMHG_TO_PA,
                "p_wall_mmhg": (p_mean + wall.p_diastolic_mmhg * MMHG_TO_PA) / MMHG_TO_PA,
                "radius_mid_mm": radius * 1e3,
                "dr_mid_mm": (radius - wall.radius_m) * 1e3,
                "volume_ml": volume * 1e6,
                "q_in_ml_s": q_in * 1e6,
                "q_out_ml_s": q_out * 1e6,
                "q_stored_ml_s": q_stored * 1e6,
                "elapsed_s": time.time() - t0,
            }
            writer.writerow(row)
            handle.flush()
            rows.append(row)
            if step == 0:
                prims = driver.MarkerPrimitives(id_in)
                area = 0.0
                vx = []
                for vertex in range(n_in):
                    _, a = _vertex_normal(driver, id_in, vertex)
                    area += a
                    vx.append(float(prims(vertex, velocity_index[0])))
                print(f"inlet area {area * 1e6:.3f} mm2, vx mean {np.mean(vx):.4f} m/s, "
                      f"prescribed {speed:.4f} m/s", flush=True)
            print(
                f"step {step + 1}/{n_steps} t={t:.3f}s "
                f"Rmid={row['radius_mid_mm']:.3f} mm Rwall={rmin * 1e3:.3f}-{rmax * 1e3:.3f} "
                f"Pin={row['q_in_ml_s']:.2f} Pout={row['q_out_ml_s']:.2f} ml/s "
                f"dV/dt={row['q_stored_ml_s']:.2f} ml/s",
                flush=True,
            )
            if stop and step + 1 < n_steps:
                print(f"solver asked to stop at step {step + 1}", flush=True)
                break
    driver.Finalize()

    cycle2 = [row for row in rows if row["cycle"] == 2] or rows
    radii = [row["radius_mid_mm"] for row in cycle2]
    summary = {
        "model": "quasi-static thin tube wall, linear, axially restrained, sin window at the ends",
        "not_included": "wall inertia, bending, 3D solid mesh, patient geometry",
        "diastolic_radius_mm": wall.radius_m * 1e3,
        "thickness_mm": wall.thickness_m * 1e3,
        "young_modulus_kpa": wall.young_pa / 1e3,
        "poisson": wall.poisson,
        "pressure_mmhg": [wall.p_diastolic_mmhg, wall.p_systolic_mmhg],
        "cycle_s": wall.cycle_s,
        "time_step_s": time_step,
        "steps_completed": len(rows),
        "steps_requested": n_steps,
        "mesh": "three radial layers, diastolic lumen; pulse motion only",
        "expected_dr_diastole_mm": 0.0,
        "expected_pulse_dr_mm": wall.radial_displacement_m(
            (wall.p_systolic_mmhg - wall.p_diastolic_mmhg) * MMHG_TO_PA) * 1e3,
        "cycle2_radius_min_mm": min(radii),
        "cycle2_radius_max_mm": max(radii),
        "cycle2_pulse_dr_mm": max(radii) - min(radii),
        "elapsed_s": time.time() - t0,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cycles", type=float, default=2.0)
    parser.add_argument("--time-step", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=None,
                        help="override the step count; default is cycles / time-step")
    args = parser.parse_args(argv)
    run(args.output.resolve(), args.cycles, args.time_step, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
