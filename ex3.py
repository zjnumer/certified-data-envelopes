from fractions import Fraction as F
from statistics import median
import time

import numpy as np
import common as m


def interval(mesh, sol):
    v = [F.from_float(float(x)) for x in sol["v"]]
    d0 = m.dual_value_d0(mesh, sol["phi"])
    upper = [F.from_float(m.rho_interval_q(*z)[1]) for z in mesh.nodes_q]
    nodal_values = set(v)
    candidates = [F(1, 2) + F(j, 25) for j in range(-10, 11)]
    energies = [
        (m.graph_upper(mesh, v, upper, t), t)
        for t in candidates
        if t not in nodal_values
    ]
    energy, threshold = min(energies)
    assert energy + d0 >= 0
    return dict(
        energy_lower=m._float_down_q(-d0),
        energy_upper=m._float_up_q(energy),
        interval_width=m._float_up_q(energy + d0),
        threshold=str(threshold),
    )


def refine_axis(axis, scores):
    ids = np.argsort(scores)[-max(1, len(scores) // 2) :]
    return sorted(set(axis + [(axis[int(i)] + axis[int(i) + 1]) / 2 for i in ids]))


def comparison(repetition=0):
    rows = []
    x = m.uniform_axis_q(F(0), F(1), 8)
    s = m.buffered_s_axis_q(16)
    for level in range(3):
        for name, xx, ss in [
            (
                "uniform",
                m.uniform_axis_q(F(0), F(1), len(x) - 1),
                m.buffered_s_axis_q(len(s) - 1),
            ),
            ("data-driven", x, s),
        ]:
            tic = time.perf_counter()
            mesh = m.build_mesh(xx, ss)
            sol = m.solve_pair(mesh)
            brackets = interval(mesh, sol)
            elapsed = time.perf_counter() - tic
            assert sol["certified_pair"] and sol["gap_identity_error"] == 0
            row = dict(
                repetition=repetition,
                level=level,
                mesh=name,
                cells=len(mesh.triangles),
                nodes=len(mesh.nodes),
                gap=sol["eta_gap_hat2"],
                data=sol["eta_data_hat2"],
                total=sol["eta_total_hat2"],
                **brackets,
                total_s=elapsed,
                solver_s=sol["primal_solve_time_seconds"]
                + sol["dual_solve_time_seconds"],
            )
            rows.append(row)
            print(
                f"Run {repetition + 1}, level {level}, {name}, {row['cells']} cells, "
                f"certificate {row['total']:.4e}, {elapsed:.3f} s.",
                flush=True,
            )
            if name == "data-driven":
                xs = np.bincount(
                    mesh.cell_ix,
                    weights=sol["eta_data_hat_local"],
                    minlength=len(x) - 1,
                )
                sscores = np.bincount(
                    mesh.cell_is,
                    weights=sol["eta_data_hat_local"],
                    minlength=len(s) - 1,
                )
        x = refine_axis(x, xs)
        s = refine_axis(s, sscores)
    return rows


def archived_results():
    rows = []
    for item in m.load_input("guided_fields"):
        mesh = m.build_mesh([F(q) for q in item["x"]], [F(q) for q in item["s"]])
        v, phi = np.asarray(item["v"]), np.asarray(item["phi"])
        assert m._primal_audit(mesh, v)["exact_feasible"]
        assert m._dual_audit(mesh, phi)["exact_feasible"]
        comp = m._certified_components(mesh, v, phi)
        bounds = interval(mesh, {"v": v, "phi": phi})
        saved = item["reported"]
        assert comp["eta_total_hat2"] == saved["total"]
        assert all(bounds[key] == saved[key] for key in bounds)
        rows.append(saved)
    return rows


def run(output, archived):
    history = m.read_csv(m.DATA / "timings.csv")
    if archived:
        rows = archived_results()
    else:
        rows = []
        for rep in range(3):
            rows.extend(comparison(rep))
        m.write_csv(output / "new_timings.csv", rows)
    table = []
    for level in range(3):
        for mesh in ("uniform", "data-driven"):
            group = [r for r in rows if r["level"] == level and r["mesh"] == mesh]
            times = [
                float(r["total_s"])
                for r in history
                if int(r["level"]) == level and r["mesh"] == mesh
            ]
            assert (
                len(group) == len(times) == 3 and len({r["cells"] for r in group}) == 1
            )
            table.append(
                {
                    "level": level,
                    "mesh": "guided" if mesh == "data-driven" else mesh,
                    "cells": group[0]["cells"],
                    "certificate": m.decimal_bound(
                        max(row["total"] for row in group), 4, m.ROUND_CEILING
                    ),
                    "interval_width": m.decimal_bound(
                        max(row["interval_width"] for row in group), 4, m.ROUND_CEILING
                    ),
                    "elapsed_time_s": m.decimal_bound(median(times), 3),
                }
            )
    m.write_csv(output / "table5.csv", table)


if __name__ == "__main__":
    from reproduce import main

    main(3, run)
