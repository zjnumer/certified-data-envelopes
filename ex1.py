from fractions import Fraction as Q
from decimal import ROUND_CEILING, ROUND_FLOOR

import numpy as np

import common as m


def quartic_rows():
    rows = []
    for n in (8, 16, 32):
        h = Q(1, n)
        delta = Q(141, 8) * h * h
        excess = (h / 8 - h * h / 16) ** 2
        assert (
            min(
                ((Q(k, n) + a * h) ** 2 - Q(1, 16)) ** 2
                for k in range(-n, n)
                for a in (Q(1, 4), Q(1, 2), Q(3, 4))
            )
            == excess
        )
        assert h / 16 + h * h / 64 < h / 8 - h * h / 16
        rows.append(
            {
                "N": n,
                "tetrahedra": 12 * n**3,
                "lower": m.decimal_bound(1 - delta, 6, ROUND_FLOOR),
                "upper": 1,
                "width": m.decimal_bound(delta, 6, ROUND_CEILING),
            }
        )
    return rows


def run(output, archived):
    from plot_figures import plot_line_figures

    output.mkdir(parents=True, exist_ok=True)
    m.write_csv(output / "table1.csv", quartic_rows())
    uniform = []
    for n in (8, 12, 14, 16, 24, 32, 40, 48, 64):
        mesh = m.build_mesh(m.uniform_axis_q(Q(0), Q(1), n), m.buffered_s_axis_q(n))
        uniform.append(
            {
                "n": n,
                "cells": len(mesh.triangles),
                "h_max": max(
                    float(np.linalg.norm(mesh.nodes[a] - mesh.nodes[b]))
                    for tri in mesh.triangles
                    for a, b in zip(tri, np.roll(tri, 1))
                ),
                "midpoint_max_violation": float(mesh.midpoint_violation.max()),
                "midpoint_violating_fraction": float(
                    np.mean(mesh.midpoint_violation > 1e-14)
                ),
                "max_hat_envelope_width": 2 * float(mesh.delta_hat.max()),
            }
        )
    adaptive = m.adaptive_envelope_sequence(levels=48, theta=0.70, min_cells=8192)
    assert len(adaptive) == 20
    assert (
        adaptive[0]["cells"] == 48
        and adaptive[-2]["cells"] < 8192 <= adaptive[-1]["cells"]
    )
    assert all(
        a["eta_data_hat2_probe"] > b["eta_data_hat2_probe"]
        for a, b in zip(adaptive, adaptive[1:])
    )
    m.write_csv(output / "figure1_data.csv", uniform)
    m.write_csv(output / "figure2_data.csv", adaptive)
    plot_line_figures(uniform, adaptive, output)


if __name__ == "__main__":
    from reproduce import main

    main(1, run)
