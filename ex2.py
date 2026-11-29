from collections import defaultdict
from fractions import Fraction as F
from math import isqrt

import numpy as np

import common as model

HALF = F(1, 2)
SUBDIVISIONS = 32


def lin_edge(a, b):
    return [
        (a[k] - a[2] * (b[k] - a[k]) / (b[2] - a[2]), (b[k] - a[k]) / (b[2] - a[2]))
        for k in [0, 1, 3]
    ]


def poly_segment(a, b, c, mid, alpha):
    p = lin_edge(a, b)
    q = lin_edge(a, c)
    dx = tuple(p[0][k] - q[0][k] for k in range(2))
    ds = tuple(p[1][k] - q[1][k] for k in range(2))

    def absolute(l):
        val = l[0] + mid * l[1]
        if val == 0:
            assert l == (0, 0)
            return l
        sign = 1 if val > 0 else -1
        return tuple(sign * x for x in l)

    dx = absolute(dx)
    ds = absolute(ds)
    rho = tuple((p[2][k] + q[2][k]) / 2 for k in range(2))
    return (
        dx[0] * rho[0] + alpha * ds[0],
        dx[0] * rho[1] + dx[1] * rho[0] + alpha * ds[1],
        dx[1] * rho[1],
    )


def evaluate(q, t):
    return q[0] + t * (q[1] + t * q[2])


def clipped_coarea(mesh, v, upper, left, right):
    def clip(poly, level, above):
        result = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            ina = a[2] >= level if above else a[2] <= level
            inb = b[2] >= level if above else b[2] <= level
            if ina:
                result.append(a)
            if ina != inb:
                ratio = (level - a[2]) / (b[2] - a[2])
                result.append(tuple(a[k] + ratio * (b[k] - a[k]) for k in range(4)))
        return result

    total = F(0)
    for cell, tri in enumerate(mesh.triangles):
        p = [
            (
                *mesh.nodes_q[int(k)],
                v[int(k)],
                upper[int(k)] + F.from_float(float(mesh.delta_theory[cell])),
            )
            for k in tri
        ]
        a, b, c = p
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        gx = ((b[2] - a[2]) * (c[1] - a[1]) - (c[2] - a[2]) * (b[1] - a[1])) / det
        gs = ((b[0] - a[0]) * (c[2] - a[2]) - (c[0] - a[0]) * (b[2] - a[2])) / det
        poly = clip(clip(p, left, True), right, False)
        for i in range(1, len(poly) - 1):
            a, b, c = poly[0], poly[i], poly[i + 1]
            area = (
                abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2
            )
            total += area * ((-gs) * (a[3] + b[3] + c[3]) / 3 + model.ALPHA_Q * abs(gx))
    return total


def select_window(mesh, v, upper, eps, sigma):
    left = F(1, 2) - eps
    right = F(1, 2) + eps
    events = defaultdict(lambda: [F(0), F(0), F(0)])
    events[left]
    events[right]
    for value in v:
        if left < value < right:
            events[value]
    branches = 0
    for cell, tri in enumerate(mesh.triangles):
        pts = sorted(
            [
                (
                    *mesh.nodes_q[int(k)],
                    v[int(k)],
                    upper[int(k)] + F.from_float(float(mesh.delta_theory[cell])),
                )
                for k in tri
            ],
            key=lambda p: p[2],
        )
        for a, b, c, lo, hi in [
            (pts[0], pts[1], pts[2], pts[0][2], pts[1][2]),
            (pts[2], pts[0], pts[1], pts[1][2], pts[2][2]),
        ]:
            start = max(lo, left)
            end = min(hi, right)
            if start >= end:
                continue
            coeff = poly_segment(a, b, c, (start + end) / 2, model.ALPHA_Q)
            for k in range(3):
                events[start][k] += coeff[k]
                events[end][k] -= coeff[k]
            branches += 1
    knots = sorted(events)
    active = [F(0), F(0), F(0)]
    pieces = []
    for i, a in enumerate(knots[:-1]):
        for k in range(3):
            active[k] += events[a][k]
        b = knots[i + 1]
        q = tuple(active)
        candidates = [a, b]
        if q[2] > 0:
            vertex = -q[1] / (2 * q[2])
            if a < vertex < b:
                candidates.append(vertex)
        val, t = min((evaluate(q, t), t) for t in candidates)
        pieces.append((val, t, a, b, q))
    infimum, t, a, b, q = min(pieces, key=lambda p: p[0])
    if not a < t < b:
        endpoint = t
        other = b if t == a else a
        j = 1
        while True:
            t = endpoint + (other - endpoint) / 2**j
            if evaluate(q, t) <= infimum + sigma:
                break
            j += 1
    assert left < t < right and t not in set(v)
    proxy = evaluate(q, t)
    assert proxy - infimum <= sigma

    assert model.graph_upper(mesh, v, upper, t) == proxy

    for item in [pieces[0], pieces[len(pieces) // 2], pieces[-1]]:
        _, _, a, b, q = item
        probe = (a + b) / 2
        assert model.graph_upper(mesh, v, upper, probe) == evaluate(q, probe)

    integral = sum(
        (
            q[0] * (b - a) + q[1] * (b * b - a * a) / 2 + q[2] * (b**3 - a**3) / 3
            for _, _, a, b, q in pieces
        ),
        F(0),
    )
    assert integral == clipped_coarea(mesh, v, upper, left, right)
    return {
        "threshold_q": t,
        "proxy_q": proxy,
        "infimum_q": infimum,
        "selection_slack_q": proxy - infimum,
        "pieces": len(pieces),
        "local_branches": branches,
    }


HALF = F(1, 2)


SUBDIVISIONS = 32


def graph_energy_interval(mesh, values, threshold):
    assert threshold not in set(values)
    lower = upper = F(0)
    for cell, triangle in enumerate(mesh.triangles):
        points = [mesh.nodes_q[i] for i in triangle]
        heights = [values[i] for i in triangle]
        intersections = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (heights[i] < threshold) == (heights[j] < threshold):
                continue
            ratio = (threshold - heights[i]) / (heights[j] - heights[i])
            intersections.append(
                tuple(a + ratio * (b - a) for a, b in zip(points[i], points[j]))
            )
        if not intersections:
            continue
        a, b = intersections
        dx, ds = (y - x for x, y in zip(a, b))
        lower += model.ALPHA_Q * abs(ds)
        upper += model.ALPHA_Q * abs(ds)
        if not dx:
            continue
        hessian = F.from_float(float(mesh.hessian_upper[cell]))
        error = hessian * (dx * dx + ds * ds) / (24 * SUBDIVISIONS**2)
        midpoint_l = midpoint_u = F(0)
        for j in range(SUBDIVISIONS):
            r = F(2 * j + 1, 2 * SUBDIVISIONS)
            rho_l, rho_u = model.rho_interval_q(a[0] + r * dx, a[1] + r * ds)
            midpoint_l += F.from_float(rho_l)
            midpoint_u += F.from_float(rho_u)
        lower += abs(dx) * (midpoint_l / SUBDIVISIONS - error)
        upper += abs(dx) * (midpoint_u / SUBDIVISIONS + error)
    return lower, upper


def audit_level(n, fields, witness, *, verify_selection=False):
    mesh = model.build_mesh(
        model.uniform_axis_q(F(0), F(1), n), model.buffered_s_axis_q(n)
    )
    if fields is None:
        components = model.solve_pair(mesh)
        v, phi = components["v"], components["phi"]
        assert components["certified_pair"], n
    else:
        assert np.array_equal(mesh.delta_hat, fields["delta_hat"])
        v = np.asarray(fields.get("v_feasible", fields.get("v")))
        phi = np.asarray(fields.get("phi_feasible", fields.get("phi")))
        v_repaired, _ = model._postprocess_primal(mesh, np.asarray(fields["raw_v"]))
        phi_repaired, _, _, _ = model._postprocess_dual(
            mesh, np.asarray(fields["raw_phi"])
        )
        assert np.array_equal(v, v_repaired) and np.array_equal(phi, phi_repaired), n
        primal = model._primal_audit(mesh, v)
        dual = model._dual_audit(mesh, phi)
        assert primal["exact_feasible"] and dual["exact_feasible"]
        components = model._certified_components(mesh, v, phi)
    assert components["gap_identity_error"] == 0 and components["vertical_mass"] == 1

    values = [F.from_float(float(q)) for q in v]
    upper = [F.from_float(model.rho_interval_q(*point)[1]) for point in mesh.nodes_q]
    gamma = F.from_float(components["eta_total_hat2"])
    if witness is None:
        epsilon = F(49, 100)
        if n > 40:
            physical_width = model.S_VAL_MAX_Q - model.S_VAL_MIN_Q
            assert 0 < gamma < model.MU_Q * physical_width / 2
            width_squared = gamma / (2 * model.MU_Q * physical_width)
            units_squared = width_squared * 10**8
            epsilon = F(
                isqrt(units_squared.numerator // units_squared.denominator), 10**4
            )
            assert width_squared / 4 <= epsilon**2 <= width_squared
        witness = select_window(mesh, values, upper, epsilon, F(1, 10**8))
    else:
        epsilon = F(witness.get("epsilon", "49/100"))
        if verify_selection:
            selection = select_window(mesh, values, upper, epsilon, F(1, 10**8))
            for key in ("threshold_q", "proxy_q", "infimum_q", "selection_slack_q"):
                assert selection[key] == F(witness[key]), (n, key)
            for key in ("pieces", "local_branches"):
                assert selection[key] == witness[key], (n, key)
            print(
                f"{n}: verified the exact threshold window and its selection slack",
                flush=True,
            )
    t_h = F(witness["threshold_q"])
    b_hat = (
        gamma / (2 * epsilon)
        + model.MU_Q * model.correction(mesh, values, epsilon) / epsilon
    )
    if "B_window" in witness:
        assert b_hat == F(witness["B_window"])

    l_minus = -model.dual_value_d0(mesh, phi)
    u_h_selected = model.graph_upper(mesh, values, upper, t_h)
    u_h_half = model.graph_upper(mesh, values, upper, HALF)
    assert u_h_selected == F(witness["proxy_q"])
    assert u_h_selected <= u_h_half + F(1, 10**8)
    assert l_minus <= min(u_h_selected, u_h_half)

    energy_selected_lo, energy_selected_hi = graph_energy_interval(mesh, values, t_h)
    energy_half_lo, energy_half_hi = graph_energy_interval(mesh, values, HALF)
    assert energy_selected_lo <= u_h_selected and energy_half_lo <= u_h_half
    energy_selected_lo = max(l_minus, energy_selected_lo)
    energy_selected_hi = min(u_h_selected, energy_selected_hi)
    energy_half_lo = max(l_minus, energy_half_lo)
    energy_half_hi = min(u_h_half, energy_half_hi)
    assert energy_selected_lo <= energy_selected_hi and energy_half_lo <= energy_half_hi
    return {
        "n": n,
        "cells": len(mesh.triangles),
        "eta_gap_hat2": components["eta_gap_hat2"],
        "eta_data_hat2": components["eta_data_hat2"],
        "eta_total_hat2": components["eta_total_hat2"],
        "threshold": float(t_h),
        "epsilon": float(epsilon),
        "lower_minimum": model._float_down_q(l_minus),
        "median_energy_lo": model._float_down_q(energy_half_lo),
        "median_energy_hi": model._float_up_q(energy_half_hi),
        "selected_energy_lo": model._float_down_q(energy_selected_lo),
        "selected_energy_hi": model._float_up_q(energy_selected_hi),
        "median_envelope_upper": model._float_up_q(u_h_half),
        "selected_envelope_upper": model._float_up_q(u_h_selected),
        "median_interval_width": model._float_up_q(u_h_half - l_minus),
        "selected_interval_width": model._float_up_q(u_h_selected - l_minus),
        "window_bound": model._float_up_q(b_hat),
        "median_minus_selected_lo": model._float_down_q(
            energy_half_lo - energy_selected_hi
        ),
        "median_minus_selected_hi": model._float_up_q(
            energy_half_hi - energy_selected_lo
        ),
    }


def run(output, archived):
    output.mkdir(parents=True, exist_ok=True)
    fields = model.load_input("uniform_fields") if archived else {}
    witnesses = model.load_input("threshold_witnesses") if archived else {}
    rows = []
    for n in (8, 12, 16, 24, 32, 40, 64, 80, 96):
        key = str(n)
        rows.append(
            audit_level(
                n, fields.get(key), witnesses.get(key), verify_selection=archived
            )
        )
        print(f"Checked uniform primal-dual pair, n={n}.", flush=True)
    model.write_csv(output / "threshold_checks.csv", rows)
    table2, table3, table4 = [], [], []
    for row in rows:
        n = row["n"]
        table2.append(
            {
                "n": n,
                "cells": row["cells"],
                **{
                    key: model.upper_sig4(row[key])
                    for key in ("eta_gap_hat2", "eta_data_hat2", "eta_total_hat2")
                },
            }
        )
        table3.append(
            {
                "n": n,
                "epsilon": model.decimal_bound(row["epsilon"], 4),
                "threshold": model.decimal_bound(row["threshold"], 8),
                "window_bound": model.decimal_bound(
                    row["window_bound"], 5, model.ROUND_CEILING
                ),
                "width_half": model.decimal_bound(
                    row["median_interval_width"], 5, model.ROUND_CEILING
                ),
                "width_selected": model.decimal_bound(
                    row["selected_interval_width"], 5, model.ROUND_CEILING
                ),
            }
        )
        table4.append(
            {
                "n": n,
                "energy_half_lo": model.decimal_bound(
                    row["median_energy_lo"], 6, model.ROUND_FLOOR
                ),
                "energy_half_hi": model.decimal_bound(
                    row["median_energy_hi"], 6, model.ROUND_CEILING
                ),
                "energy_selected_lo": model.decimal_bound(
                    row["selected_energy_lo"], 6, model.ROUND_FLOOR
                ),
                "energy_selected_hi": model.decimal_bound(
                    row["selected_energy_hi"], 6, model.ROUND_CEILING
                ),
                "U_half": model.decimal_bound(
                    row["median_envelope_upper"], 5, model.ROUND_CEILING
                ),
                "U_selected": model.decimal_bound(
                    row["selected_envelope_upper"], 5, model.ROUND_CEILING
                ),
            }
        )
    for number, table in [(2, table2), (3, table3), (4, table4)]:
        model.write_csv(output / f"table{number}.csv", table)


if __name__ == "__main__":
    from reproduce import main

    main(2, run)
