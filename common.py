from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from decimal import (
    Decimal,
    localcontext,
    ROUND_CEILING,
    ROUND_FLOOR as ROUND_FLOOR,
    ROUND_HALF_EVEN,
)
from fractions import Fraction
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from scipy.io import loadmat


ALPHA_Q = Fraction(2, 25)


MU_Q = Fraction(3, 25)


A_WELL_Q = Fraction(11, 20)


GAMMA_Q = Fraction(2, 25)


GAUSS_AMP_Q = Fraction(4, 5)


GAUSS_KAPPA_Q = Fraction(60)


GAUSS_X0_Q = Fraction(7, 20)


GAUSS_S0_Q = Fraction(1, 5)


S_LIFT_MIN_Q = Fraction(-1)


S_VAL_MIN_Q = Fraction(-3, 4)


S_VAL_MAX_Q = Fraction(3, 4)


S_LIFT_MAX_Q = Fraction(1)


C_INT_Q = Fraction(1, 2)


ALPHA = float(ALPHA_Q)


MU = float(MU_Q)


DECIMAL_PRECISION = 80


DECIMAL_PAD = Decimal("1e-65")


CLARABEL_OPTIONS = {
    "solver": "CLARABEL",
    "tol_gap_abs": 1e-9,
    "tol_gap_rel": 1e-9,
    "tol_feas": 1e-9,
    "max_iter": 500,
    "verbose": False,
}


def _d(q: Fraction) -> Decimal:
    return Decimal(q.numerator) / Decimal(q.denominator)


def _float_down(value: Decimal) -> float:
    candidate = float(value)
    if Decimal.from_float(candidate) > value:
        candidate = np.nextafter(candidate, -np.inf)
    return float(np.nextafter(candidate, -np.inf))


def _float_up(value: Decimal) -> float:
    candidate = float(value)
    if Decimal.from_float(candidate) < value:
        candidate = np.nextafter(candidate, np.inf)
    return float(np.nextafter(candidate, np.inf))


def _fq(value: float) -> Fraction:
    return Fraction.from_float(float(value))


def uniform_axis_q(a: Fraction, b: Fraction, n: int) -> list[Fraction]:
    return [a + (b - a) * Fraction(k, n) for k in range(n + 1)]


def buffered_s_axis_q(n: int) -> list[Fraction]:
    return sorted(
        set(uniform_axis_q(S_LIFT_MIN_Q, S_LIFT_MAX_Q, n) + [S_VAL_MIN_Q, S_VAL_MAX_Q])
    )


def probe_value_q(s: Fraction) -> Fraction:
    if s <= S_VAL_MIN_Q:
        return Fraction(1)
    if s >= S_VAL_MAX_Q:
        return Fraction(0)
    return (S_VAL_MAX_Q - s) / (S_VAL_MAX_Q - S_VAL_MIN_Q)


def rho_interval_q(x: Fraction, s: Fraction) -> tuple[float, float]:
    radius2 = (x - GAUSS_X0_Q) ** 2 + (s - GAUSS_S0_Q) ** 2
    polynomial = GAMMA_Q * (s * s - A_WELL_Q * A_WELL_Q) ** 2 + 1
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        exponential = (-_d(GAUSS_KAPPA_Q * radius2)).exp()
        value = _d(polynomial) - _d(GAUSS_AMP_Q) * exponential
        return _float_down(value - DECIMAL_PAD), _float_up(value + DECIMAL_PAD)


def certified_hessian_bound_q(vertices: list[tuple[Fraction, Fraction]]) -> float:
    x0, x1 = min(z[0] for z in vertices), max(z[0] for z in vertices)
    s0, s1 = min(z[1] for z in vertices), max(z[1] for z in vertices)
    dx_min = max(x0 - GAUSS_X0_Q, Fraction(0), GAUSS_X0_Q - x1)
    ds_min = max(s0 - GAUSS_S0_Q, Fraction(0), GAUSS_S0_Q - s1)
    dx_max = max(abs(x0 - GAUSS_X0_Q), abs(x1 - GAUSS_X0_Q))
    ds_max = max(abs(s0 - GAUSS_S0_Q), abs(s1 - GAUSS_S0_Q))
    poly_candidates = [
        abs(GAMMA_Q * (12 * s0 * s0 - 4 * A_WELL_Q * A_WELL_Q)),
        abs(GAMMA_Q * (12 * s1 * s1 - 4 * A_WELL_Q * A_WELL_Q)),
    ]
    if s0 <= 0 <= s1:
        poly_candidates.append(abs(-4 * GAMMA_Q * A_WELL_Q * A_WELL_Q))
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        exp_max = (
            -_d(GAUSS_KAPPA_Q * (dx_min * dx_min + ds_min * ds_min))
        ).exp() + DECIMAL_PAD
        gauss_xx = (
            _d(GAUSS_AMP_Q)
            * exp_max
            * (_d(2 * GAUSS_KAPPA_Q) + _d(4 * GAUSS_KAPPA_Q**2 * dx_max**2))
        )
        gauss_ss = (
            _d(GAUSS_AMP_Q)
            * exp_max
            * (_d(2 * GAUSS_KAPPA_Q) + _d(4 * GAUSS_KAPPA_Q**2 * ds_max**2))
        )
        gauss_xs = _d(4 * GAUSS_AMP_Q * GAUSS_KAPPA_Q**2 * dx_max * ds_max) * exp_max
        h_ss = max(_d(q) for q in poly_candidates) + gauss_ss
        bound = max(gauss_xx + gauss_xs, gauss_xs + h_ss) + DECIMAL_PAD
        return _float_up(bound)


@dataclass
class Mesh:
    x: np.ndarray
    s: np.ndarray
    x_q: list[Fraction]
    s_q: list[Fraction]
    nodes: np.ndarray
    nodes_q: list[tuple[Fraction, Fraction]]
    triangles: np.ndarray
    cell_ix: np.ndarray
    cell_is: np.ndarray
    areas: np.ndarray
    areas_q: list[Fraction]
    gx: sp.csr_matrix
    gs: sp.csr_matrix
    mass: sp.csr_matrix
    delta_hat: np.ndarray
    delta_theory: np.ndarray
    vertex_eval_width: np.ndarray
    hessian_upper: np.ndarray
    rho_hat_avg_minus: np.ndarray
    midpoint_violation: np.ndarray
    midpoint_rounding_width: np.ndarray
    edge_nodes: np.ndarray
    edge_global_normals: np.ndarray
    edge_normal_measure_q: list[tuple[Fraction, Fraction]]
    edge_lengths: np.ndarray
    lateral_edges: np.ndarray
    bottom_edges: np.ndarray
    local_edge_ids: np.ndarray
    local_edge_signs: np.ndarray
    branch: np.ndarray
    div_matrix: sp.csr_matrix
    eval_x: sp.csr_matrix
    eval_s: sp.csr_matrix
    eval_hat_lower: np.ndarray
    bottom_flux: np.ndarray


def build_mesh(
    x_values: list[Fraction] | np.ndarray, s_values: list[Fraction] | np.ndarray
) -> Mesh:
    x_q = [q if isinstance(q, Fraction) else _fq(float(q)) for q in x_values]
    s_q = [q if isinstance(q, Fraction) else _fq(float(q)) for q in s_values]
    x_values = np.asarray([float(q) for q in x_q], dtype=float)
    s_values = np.asarray([float(q) for q in s_q], dtype=float)
    nx, ns = len(x_values) - 1, len(s_values) - 1
    nodes = np.array([(x, s) for s in s_values for x in x_values], dtype=float)
    nodes_q = [(x, s) for s in s_q for x in x_q]

    def nid(ix: int, js: int) -> int:
        return js * (nx + 1) + ix

    triangles = []
    cell_ix = []
    cell_is = []
    for js in range(ns):
        for ix in range(nx):
            bl, br = nid(ix, js), nid(ix + 1, js)
            tl, tr = nid(ix, js + 1), nid(ix + 1, js + 1)
            triangles.extend([[bl, br, tr], [bl, tr, tl]])
            cell_ix.extend([ix, ix])
            cell_is.extend([js, js])
    triangles = np.asarray(triangles, dtype=int)
    cell_ix = np.asarray(cell_ix, dtype=int)
    cell_is = np.asarray(cell_is, dtype=int)
    nt, nn = len(triangles), len(nodes)

    rows_gx, cols_gx, vals_gx = [], [], []
    rows_gs, cols_gs, vals_gs = [], [], []
    rows_m, cols_m, vals_m = [], [], []
    areas = np.empty(nt)
    areas_q: list[Fraction] = []
    delta_hat = np.empty(nt)
    lower_vertices_bycell = np.empty((nt, 3))
    delta_theory = np.empty(nt)
    vertex_eval_width = np.empty(nt)
    hessian_upper = np.empty(nt)
    rho_hat_avg_minus = np.empty(nt)
    midpoint_violation = np.empty(nt)
    midpoint_rounding_width = np.empty(nt)
    branch = np.empty(nt, dtype=np.int8)

    edge_map: dict[tuple[int, int], int] = {}
    edge_nodes: list[tuple[int, int]] = []
    edge_normals: list[np.ndarray] = []
    edge_normal_measure_q: list[tuple[Fraction, Fraction]] = []
    edge_lengths: list[float] = []
    local_edge_ids = np.empty((nt, 3), dtype=int)
    local_edge_signs = np.empty((nt, 3), dtype=float)

    for t, tri in enumerate(triangles):
        p = nodes[tri]
        p_q = [nodes_q[int(k)] for k in tri]
        signed_twice_area_q = (p_q[1][0] - p_q[0][0]) * (p_q[2][1] - p_q[0][1]) - (
            p_q[1][1] - p_q[0][1]
        ) * (p_q[2][0] - p_q[0][0])
        if signed_twice_area_q <= 0:
            raise RuntimeError("Triangle orientation is not counterclockwise")
        area_q = signed_twice_area_q / 2
        area = float(area_q)
        areas_q.append(area_q)
        areas[t] = area
        affine = np.column_stack([np.ones(3), p])
        inv_affine = np.linalg.inv(affine)
        grad_x = inv_affine[1, :]
        grad_s = inv_affine[2, :]
        for local, global_node in enumerate(tri):
            rows_gx.append(t)
            cols_gx.append(global_node)
            vals_gx.append(grad_x[local])
            rows_gs.append(t)
            cols_gs.append(global_node)
            vals_gs.append(grad_s[local])
        local_mass = area / 12.0 * (np.ones((3, 3)) + np.eye(3))
        for a in range(3):
            for b in range(3):
                rows_m.append(tri[a])
                cols_m.append(tri[b])
                vals_m.append(local_mass[a, b])

        h2_q = max(
            (p_q[(i + 1) % 3][0] - p_q[i][0]) ** 2
            + (p_q[(i + 1) % 3][1] - p_q[i][1]) ** 2
            for i in range(3)
        )
        m_t = certified_hessian_bound_q(p_q)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            delta_theory_t = _float_up(
                _d(C_INT_Q * h2_q) * Decimal.from_float(m_t) + DECIMAL_PAD
            )
        rho_intervals = [rho_interval_q(*z) for z in p_q]
        vertex_eval_width_q = max(_fq(hi) - _fq(lo) for lo, hi in rho_intervals)
        vertex_eval_width_t = _float_up_q(vertex_eval_width_q)
        r_t = _float_up_q(_fq(delta_theory_t) + vertex_eval_width_q)
        lower_vertices = np.array(
            [np.nextafter(hi - r_t, -np.inf) for _, hi in rho_intervals],
            dtype=float,
        )
        lower_vertices_bycell[t] = lower_vertices
        realized_shift_q = max(
            _fq(hi) - _fq(lower_vertices[i]) for i, (_, hi) in enumerate(rho_intervals)
        )
        delta_hat_t = _float_up_q(max(_fq(r_t), realized_shift_q))
        delta_theory[t] = delta_theory_t
        vertex_eval_width[t] = vertex_eval_width_t
        hessian_upper[t] = m_t
        delta_hat[t] = delta_hat_t
        rho_hat_avg_minus[t] = float(lower_vertices.mean())
        centroid_q = (
            sum(z[0] for z in p_q) / 3,
            sum(z[1] for z in p_q) / 3,
        )
        midpoint_interval = rho_interval_q(*centroid_q)
        witness_lower = midpoint_interval[0] - min(hi for _, hi in rho_intervals)
        midpoint_violation[t] = max(float(np.nextafter(witness_lower, -np.inf)), 0.0)
        midpoint_rounding_width[t] = (
            midpoint_interval[1] - midpoint_interval[0] + vertex_eval_width_t
        )
        s_cell_min, s_cell_max = min(z[1] for z in p_q), max(z[1] for z in p_q)
        if s_cell_max <= S_VAL_MIN_Q:
            branch[t] = -1
        elif s_cell_min >= S_VAL_MAX_Q:
            branch[t] = 1
        elif s_cell_min >= S_VAL_MIN_Q and s_cell_max <= S_VAL_MAX_Q:
            branch[t] = 0
        else:
            raise RuntimeError("A cell crosses a buffered interface; insert s=+/-3/4")

        directed_edges = [(1, 2), (2, 0), (0, 1)]
        for i, (la, lb) in enumerate(directed_edges):
            na, nb = int(tri[la]), int(tri[lb])
            pa, pb = nodes[na], nodes[nb]
            tangent = pb - pa
            length = float(np.linalg.norm(tangent))
            outward = np.array([tangent[1], -tangent[0]]) / length
            key = tuple(sorted((na, nb)))
            if key not in edge_map:
                edge_map[key] = len(edge_nodes)
                edge_nodes.append(key)
                edge_normals.append(outward)
                edge_lengths.append(length)
                pa_q, pb_q = nodes_q[na], nodes_q[nb]
                edge_normal_measure_q.append((pb_q[1] - pa_q[1], -(pb_q[0] - pa_q[0])))
            eid = edge_map[key]
            local_edge_ids[t, i] = eid
            local_edge_signs[t, i] = (
                1.0 if float(np.dot(outward, edge_normals[eid])) > 0.0 else -1.0
            )

    ne = len(edge_nodes)
    edge_nodes_arr = np.asarray(edge_nodes, dtype=int)
    edge_normals_arr = np.asarray(edge_normals, dtype=float)
    edge_lengths_arr = np.asarray(edge_lengths, dtype=float)
    lateral_edges = []
    bottom_edges = []
    bottom_flux = np.zeros(ne)
    for eid, (na, nb) in enumerate(edge_nodes_arr):
        pa, pb = nodes[na], nodes[nb]
        if abs(pa[0] - pb[0]) < 1.0e-13 and (
            abs(pa[0] - x_values[0]) < 1.0e-13 or abs(pa[0] - x_values[-1]) < 1.0e-13
        ):
            lateral_edges.append(eid)
        if nodes_q[na][1] == S_LIFT_MIN_Q and nodes_q[nb][1] == S_LIFT_MIN_Q:
            bottom_edges.append(eid)
            bottom_flux[eid] = edge_normals_arr[eid, 1]

    rows_b, cols_b, vals_b = [], [], []
    rows_ex, cols_ex, vals_ex = [], [], []
    rows_es, cols_es, vals_es = [], [], []
    eval_hat_lower = np.empty(3 * nt)
    for t, tri in enumerate(triangles):
        p = nodes[tri]
        area = areas[t]
        for i in range(3):
            eid = local_edge_ids[t, i]
            coeff = local_edge_signs[t, i] / area
            rows_b.append(t)
            cols_b.append(eid)
            vals_b.append(coeff)
        for lv, z in enumerate(p):
            row = 3 * t + lv
            eval_hat_lower[row] = lower_vertices_bycell[t, lv]
            for i in range(3):
                eid = local_edge_ids[t, i]
                basis = (z - p[i]) / (2.0 * area)
                factor = local_edge_signs[t, i]
                rows_ex.append(row)
                cols_ex.append(eid)
                vals_ex.append(factor * basis[0])
                rows_es.append(row)
                cols_es.append(eid)
                vals_es.append(factor * basis[1])

    return Mesh(
        x=x_values,
        s=s_values,
        x_q=x_q,
        s_q=s_q,
        nodes=nodes,
        nodes_q=nodes_q,
        triangles=triangles,
        cell_ix=cell_ix,
        cell_is=cell_is,
        areas=areas,
        areas_q=areas_q,
        gx=sp.csr_matrix((vals_gx, (rows_gx, cols_gx)), shape=(nt, nn)),
        gs=sp.csr_matrix((vals_gs, (rows_gs, cols_gs)), shape=(nt, nn)),
        mass=sp.csr_matrix((vals_m, (rows_m, cols_m)), shape=(nn, nn)),
        delta_hat=delta_hat,
        delta_theory=delta_theory,
        vertex_eval_width=vertex_eval_width,
        hessian_upper=hessian_upper,
        rho_hat_avg_minus=rho_hat_avg_minus,
        midpoint_violation=midpoint_violation,
        midpoint_rounding_width=midpoint_rounding_width,
        edge_nodes=edge_nodes_arr,
        edge_global_normals=edge_normals_arr,
        edge_normal_measure_q=edge_normal_measure_q,
        edge_lengths=edge_lengths_arr,
        lateral_edges=np.asarray(lateral_edges, dtype=int),
        bottom_edges=np.asarray(bottom_edges, dtype=int),
        local_edge_ids=local_edge_ids,
        local_edge_signs=local_edge_signs.astype(int),
        branch=branch,
        div_matrix=sp.csr_matrix((vals_b, (rows_b, cols_b)), shape=(nt, ne)),
        eval_x=sp.csr_matrix((vals_ex, (rows_ex, cols_ex)), shape=(3 * nt, ne)),
        eval_s=sp.csr_matrix((vals_es, (rows_es, cols_es)), shape=(3 * nt, ne)),
        eval_hat_lower=eval_hat_lower,
        bottom_flux=bottom_flux,
    )


def _p1_gradients_q(
    mesh: Mesh, values: np.ndarray
) -> tuple[list[Fraction], list[Fraction]]:
    values_q = [_fq(v) for v in values]
    gx_q: list[Fraction] = []
    gs_q: list[Fraction] = []
    for t, tri in enumerate(mesh.triangles):
        p = [mesh.nodes_q[int(k)] for k in tri]
        v = [values_q[int(k)] for k in tri]
        twice_area = 2 * mesh.areas_q[t]
        gx_q.append(
            sum(v[i] * (p[(i + 1) % 3][1] - p[(i + 2) % 3][1]) for i in range(3))
            / twice_area
        )
        gs_q.append(
            sum(v[i] * (p[(i + 2) % 3][0] - p[(i + 1) % 3][0]) for i in range(3))
            / twice_area
        )
    return gx_q, gs_q


def _rt0_exact(
    mesh: Mesh, phi: np.ndarray
) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    phi_q = [_fq(q) for q in phi]
    eval_x: list[list[Fraction]] = []
    eval_s: list[list[Fraction]] = []
    divergence: list[Fraction] = []
    for t, tri in enumerate(mesh.triangles):
        p = [mesh.nodes_q[int(k)] for k in tri]
        area = mesh.areas_q[t]
        tx: list[Fraction] = []
        ts: list[Fraction] = []
        div = Fraction(0)
        for lv, z in enumerate(p):
            value_x = Fraction(0)
            value_s = Fraction(0)
            for i in range(3):
                eid = int(mesh.local_edge_ids[t, i])
                sign = int(mesh.local_edge_signs[t, i])
                value_x += phi_q[eid] * sign * (z[0] - p[i][0]) / (2 * area)
                value_s += phi_q[eid] * sign * (z[1] - p[i][1]) / (2 * area)
            tx.append(value_x)
            ts.append(value_s)
        for i in range(3):
            eid = int(mesh.local_edge_ids[t, i])
            div += phi_q[eid] * int(mesh.local_edge_signs[t, i]) / area
        eval_x.append(tx)
        eval_s.append(ts)
        divergence.append(div)
    return eval_x, eval_s, divergence


def dual_value_d0(mesh: Mesh, phi: np.ndarray) -> Fraction:
    _, _, divergence = _rt0_exact(mesh, phi)
    value = Fraction(0)
    for area, branch, div in zip(mesh.areas_q, mesh.branch, divergence, strict=True):
        if branch < 0:
            value += area * div
        elif branch == 0:
            value += area * max(div, Fraction(0))
    for edge in mesh.bottom_edges:
        value += _fq(mesh.bottom_flux[edge]) * _fq(phi[edge])
    return value


def _primal_audit(mesh: Mesh, v: np.ndarray) -> dict[str, object]:
    v_q = [_fq(q) for q in v]
    _, gs_q = _p1_gradients_q(mesh, v)
    lower_ids = [i for i, z in enumerate(mesh.nodes_q) if z[1] <= S_VAL_MIN_Q]
    upper_ids = [i for i, z in enumerate(mesh.nodes_q) if z[1] >= S_VAL_MAX_Q]
    bound_violation = max(
        [max(-q, q - 1, Fraction(0)) for q in v_q], default=Fraction(0)
    )
    monotonicity_violation = max(
        [max(q, Fraction(0)) for q in gs_q], default=Fraction(0)
    )
    buffer_residual = max(
        [abs(v_q[i] - 1) for i in lower_ids]
        + [abs(v_q[i]) for i in upper_ids]
        + [Fraction(0)]
    )
    total = max(bound_violation, monotonicity_violation, buffer_residual)
    return {
        "max_primal_violation": float(total),
        "max_primal_bound_violation": float(bound_violation),
        "max_primal_monotonicity_violation": float(monotonicity_violation),
        "max_buffer_equality_residual": float(buffer_residual),
        "exact_feasible": total == 0,
    }


def _dual_audit(mesh: Mesh, phi: np.ndarray) -> dict[str, object]:
    eval_x, eval_s, _ = _rt0_exact(mesh, phi)
    lower_q = [
        [_fq(mesh.eval_hat_lower[3 * t + lv]) for lv in range(3)]
        for t in range(len(mesh.triangles))
    ]
    spatial_violation = max(
        [max(abs(q) - ALPHA_Q, Fraction(0)) for row in eval_x for q in row]
        + [Fraction(0)]
    )
    vertical_violation = max(
        [
            max(-lower_q[t][lv] - eval_s[t][lv], Fraction(0))
            for t in range(len(eval_s))
            for lv in range(3)
        ]
        + [Fraction(0)]
    )
    lateral_residual = max(
        [abs(_fq(phi[int(e)])) for e in mesh.lateral_edges] + [Fraction(0)]
    )
    spatial_slack = min([ALPHA_Q - abs(q) for row in eval_x for q in row] + [ALPHA_Q])
    vertical_slack = min(
        [lower_q[t][lv] + eval_s[t][lv] for t in range(len(eval_s)) for lv in range(3)]
        + [Fraction(1)]
    )
    total = max(spatial_violation, vertical_violation, lateral_residual)
    return {
        "max_dual_violation": float(total),
        "max_dual_spatial_violation": float(spatial_violation),
        "max_dual_vertical_violation": float(vertical_violation),
        "max_lateral_flux_residual": float(lateral_residual),
        "min_dual_spatial_slack": float(spatial_slack),
        "min_dual_vertical_slack": float(vertical_slack),
        "exact_feasible": total == 0,
    }


def _postprocess_primal(
    mesh: Mesh, raw: np.ndarray
) -> tuple[np.ndarray, dict[str, object]]:
    nx = len(mesh.x_q) - 1
    output = np.asarray(raw, dtype=float).copy()
    for ix in range(nx + 1):
        previous = 1.0
        for js, s in enumerate(mesh.s_q):
            node = js * (nx + 1) + ix
            if s <= S_VAL_MIN_Q:
                value = 1.0
            elif s >= S_VAL_MAX_Q:
                value = 0.0
            else:
                value = min(max(float(output[node]), 0.0), previous)
            output[node] = value
            previous = value
    audit = _primal_audit(mesh, output)
    if not audit["exact_feasible"]:
        raise RuntimeError(f"Exact primal feasibility postprocessing failed: {audit}")
    return output, audit


def _postprocess_dual(
    mesh: Mesh, raw: np.ndarray
) -> tuple[np.ndarray, float, float, dict[str, object]]:
    raw = np.asarray(raw, dtype=float)
    scale = 1.0 - 2.0**-28
    shift = 0.0
    for _ in range(16):
        base = scale * raw
        base[mesh.lateral_edges] = 0.0
        base_audit = _dual_audit(mesh, base)
        minimum_shift = max(2.0e-10 - float(base_audit["min_dual_vertical_slack"]), 0.0)
        shift = float(np.nextafter(max(shift, minimum_shift), np.inf))
        phi = np.array(
            [
                base[e] + shift * float(mesh.edge_normal_measure_q[e][1])
                for e in range(len(base))
            ],
            dtype=float,
        )
        phi[mesh.lateral_edges] = 0.0
        audit = _dual_audit(mesh, phi)
        if audit["exact_feasible"]:
            return phi, scale, shift, audit
        if float(audit["max_dual_spatial_violation"]) > 0.0:
            scale *= 0.9
            shift = 0.0
        else:
            shift += max(float(audit["max_dual_vertical_violation"]), 2.0e-10)
    raise RuntimeError(
        f"Exact dual feasibility postprocessing failed: {_dual_audit(mesh, phi)}"
    )


def _psi_q(q: Fraction, branch: int) -> Fraction:
    if branch < 0:
        return q - MU_Q
    if branch > 0:
        return -MU_Q
    if q < -2 * MU_Q:
        return -MU_Q
    if q > 2 * MU_Q:
        return q - MU_Q
    return q * q / (8 * MU_Q) + q / 2 - MU_Q / 2


def _float_up_q(value: Fraction) -> float:
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return _float_up(_d(value))


def _float_down_q(value: Fraction) -> float:
    if value == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return _float_down(_d(value))


def _certified_components(
    mesh: Mesh, v: np.ndarray, phi: np.ndarray
) -> dict[str, object]:
    v_q = [_fq(q) for q in v]
    gx_q, gs_q = _p1_gradients_q(mesh, v)
    eval_x, eval_s, div_q = _rt0_exact(mesh, phi)
    lower_q = [
        [_fq(mesh.eval_hat_lower[3 * t + lv]) for lv in range(3)]
        for t in range(len(mesh.triangles))
    ]
    primal_q = Fraction(0)
    dual_q = Fraction(0)
    local_gap_q: list[Fraction] = []
    eta_data_hat_local_q: list[Fraction] = []
    for t, tri in enumerate(mesh.triangles):
        area = mesh.areas_q[t]
        vt = [v_q[int(k)] for k in tri]
        avg_lower = sum(lower_q[t]) / 3
        avg_v = sum(vt) / 3
        regularizer = (
            MU_Q
            * area
            / 12
            * (
                sum(
                    vt[i] * vt[j] * (2 if i == j else 1)
                    for i in range(3)
                    for j in range(3)
                )
                + sum(
                    (1 - vt[i]) * (1 - vt[j]) * (2 if i == j else 1)
                    for i in range(3)
                    for j in range(3)
                )
            )
        )
        primal_q += (
            area * (-gs_q[t]) * avg_lower + ALPHA_Q * area * abs(gx_q[t]) + regularizer
        )
        psi = _psi_q(div_q[t], int(mesh.branch[t]))
        dual_q += area * psi
        support = area * (
            ALPHA_Q * abs(gx_q[t])
            - gx_q[t] * sum(eval_x[t]) / 3
            + (-gs_q[t]) * sum(lower_q[t][lv] + eval_s[t][lv] for lv in range(3)) / 3
        )
        fenchel = regularizer + area * (psi - div_q[t] * avg_v)
        local_gap_q.append(support + fenchel)
        eta_data_hat_local_q.append(2 * _fq(mesh.delta_hat[t]) * area * (-gs_q[t]))
    phi_q = [_fq(q) for q in phi]
    for eid in mesh.bottom_edges:
        dual_q += _fq(mesh.bottom_flux[int(eid)]) * phi_q[int(eid)]
    eta_gap_q = primal_q + dual_q
    local_gap_sum_q = sum(local_gap_q, Fraction(0))
    eta_data_hat_q = sum(eta_data_hat_local_q, Fraction(0))
    eta_total_hat_q = eta_gap_q + eta_data_hat_q
    if min(local_gap_q, default=Fraction(0)) < 0:
        raise RuntimeError(f"Negative exact local gap: {float(min(local_gap_q))}")
    return {
        "primal_obj": _float_up_q(primal_q),
        "dual_obj": _float_up_q(dual_q),
        "eta_gap_hat2": _float_up_q(eta_gap_q),
        "eta_data_hat2": _float_up_q(eta_data_hat_q),
        "eta_total_hat2": _float_up_q(eta_total_hat_q),
        "gap_identity_error": float(abs(local_gap_sum_q - eta_gap_q)),
        "min_local_gap": _float_down_q(min(local_gap_q, default=Fraction(0))),
        "eta_data_hat_local": np.asarray(
            [_float_up_q(q) for q in eta_data_hat_local_q]
        ),
        "vertical_mass": float(
            sum(mesh.areas_q[t] * (-gs_q[t]) for t in range(len(gs_q)))
        ),
    }


def solve_pair(mesh: Mesh) -> dict[str, object]:
    nn = len(mesh.nodes)
    ne = len(mesh.edge_nodes)
    lower_buffer_nodes = np.asarray(
        [i for i, z in enumerate(mesh.nodes_q) if z[1] <= S_VAL_MIN_Q], dtype=int
    )
    upper_buffer_nodes = np.asarray(
        [i for i, z in enumerate(mesh.nodes_q) if z[1] >= S_VAL_MAX_Q], dtype=int
    )

    v = cp.Variable(nn)
    gxv = mesh.gx @ v
    gsv = mesh.gs @ v
    mass_psd = cp.psd_wrap(mesh.mass)
    ones = np.ones(nn)
    primal_objective = (
        cp.sum(cp.multiply(mesh.areas * (-mesh.rho_hat_avg_minus), gsv))
        + ALPHA * cp.sum(cp.multiply(mesh.areas, cp.abs(gxv)))
        + MU * (cp.quad_form(v, mass_psd) + cp.quad_form(ones - v, mass_psd))
    )
    primal_constraints = [
        v >= 0.0,
        v <= 1.0,
        gsv <= 0.0,
        v[lower_buffer_nodes] == 1.0,
        v[upper_buffer_nodes] == 0.0,
    ]
    primal_problem = cp.Problem(cp.Minimize(primal_objective), primal_constraints)
    tic = time.perf_counter()
    primal_problem.solve(**CLARABEL_OPTIONS)
    primal_solve_time_seconds = time.perf_counter() - tic
    if primal_problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"Primal solve failed: {primal_problem.status}")

    phi = cp.Variable(ne)
    div_phi = mesh.div_matrix @ phi
    psi_physical = cp.huber(div_phi, 2.0 * MU) / (8.0 * MU) + 0.5 * div_phi - 0.5 * MU
    physical_ids = np.flatnonzero(mesh.branch == 0)
    lower_ids = np.flatnonzero(mesh.branch < 0)
    upper_ids = np.flatnonzero(mesh.branch > 0)
    dual_objective = (
        cp.sum(cp.multiply(mesh.areas[physical_ids], psi_physical[physical_ids]))
        + cp.sum(cp.multiply(mesh.areas[lower_ids], div_phi[lower_ids] - MU))
        - MU * float(mesh.areas[upper_ids].sum())
        + mesh.bottom_flux @ phi
    )
    dual_constraints = [
        cp.abs(mesh.eval_x @ phi) <= ALPHA,
        mesh.eval_s @ phi >= -mesh.eval_hat_lower,
    ]
    if len(mesh.lateral_edges):
        dual_constraints.append(phi[mesh.lateral_edges] == 0.0)
    dual_problem = cp.Problem(cp.Minimize(dual_objective), dual_constraints)
    tic = time.perf_counter()
    dual_problem.solve(**CLARABEL_OPTIONS)
    dual_solve_time_seconds = time.perf_counter() - tic
    if dual_problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"Dual solve failed: {dual_problem.status}")

    raw_v = np.asarray(v.value).ravel()
    raw_phi = np.asarray(phi.value).ravel()
    v_val, primal_audit = _postprocess_primal(mesh, raw_v)
    phi_val, dual_scale, dual_shift, dual_audit = _postprocess_dual(mesh, raw_phi)
    certified = _certified_components(mesh, v_val, phi_val)
    return {
        "v": v_val,
        "phi": phi_val,
        "raw_v": raw_v,
        "raw_phi": raw_phi,
        "eta_data_hat_local": certified["eta_data_hat_local"],
        "primal_status": primal_problem.status,
        "dual_status": dual_problem.status,
        "raw_primal_obj": float(primal_problem.value),
        "raw_dual_obj": float(dual_problem.value),
        **certified,
        "primal_solve_time_seconds": primal_solve_time_seconds,
        "dual_solve_time_seconds": dual_solve_time_seconds,
        **primal_audit,
        **dual_audit,
        "dual_scale": dual_scale,
        "dual_vertical_shift": dual_shift,
        "certified_pair": bool(
            primal_audit["exact_feasible"] and dual_audit["exact_feasible"]
        ),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _generic_metrics(
    nodes: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta_theory = np.empty(len(triangles))
    vertex_eval_width = np.empty(len(triangles))
    delta_hat = np.empty(len(triangles))
    for t, tri in enumerate(triangles):
        p = nodes[tri]
        p_q = [(_fq(z[0]), _fq(z[1])) for z in p]
        h2_q = max(
            (p_q[(i + 1) % 3][0] - p_q[i][0]) ** 2
            + (p_q[(i + 1) % 3][1] - p_q[i][1]) ** 2
            for i in range(3)
        )
        m_t = certified_hessian_bound_q(p_q)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            delta_theory_t = _float_up(
                _d(C_INT_Q * h2_q) * Decimal.from_float(m_t) + DECIMAL_PAD
            )
        rho_intervals = [rho_interval_q(*z) for z in p_q]
        widths_q = [_fq(hi) - _fq(lo) for lo, hi in rho_intervals]
        vertex_eval_width_q = max(widths_q)
        delta_theory[t] = delta_theory_t
        vertex_eval_width[t] = _float_up_q(vertex_eval_width_q)
        radius = _float_up_q(_fq(delta_theory_t) + vertex_eval_width_q)
        realized = max(
            _fq(hi) - _fq(float(np.nextafter(hi - radius, -np.inf)))
            for _, hi in rho_intervals
        )
        delta_hat[t] = _float_up_q(max(_fq(radius), realized))
    return delta_theory, vertex_eval_width, delta_hat


def _generic_probe_eta_hat(
    nodes: np.ndarray, triangles: np.ndarray, delta_hat: np.ndarray
) -> float:
    total = Fraction(0)
    for t, tri in enumerate(triangles):
        p = nodes[tri]
        p_q = [(_fq(z[0]), _fq(z[1])) for z in p]
        values = [probe_value_q(z[1]) for z in p_q]
        twice_area = abs(
            (p_q[1][0] - p_q[0][0]) * (p_q[2][1] - p_q[0][1])
            - (p_q[1][1] - p_q[0][1]) * (p_q[2][0] - p_q[0][0])
        )
        gs = (
            sum(
                values[i] * (p_q[(i + 2) % 3][0] - p_q[(i + 1) % 3][0])
                for i in range(3)
            )
            / twice_area
        )
        total += 2 * _fq(delta_hat[t]) * (twice_area / 2) * max(-gs, Fraction(0))
    return _float_up_q(total)


def _orient_ccw(nodes: list[np.ndarray], tri: list[int]) -> list[int]:
    p = np.asarray([nodes[i] for i in tri])
    edge1 = p[1] - p[0]
    edge2 = p[2] - p[0]
    if edge1[0] * edge2[1] - edge1[1] * edge2[0] < 0.0:
        tri[1], tri[2] = tri[2], tri[1]
    return tri


def _red_green_refine(
    nodes: np.ndarray, triangles: np.ndarray, marked: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    node_list = [z.copy() for z in nodes]
    requested: set[tuple[int, int]] = set()
    for t in marked:
        a, b, c = (int(q) for q in triangles[t])
        requested.update(
            {tuple(sorted((a, b))), tuple(sorted((b, c))), tuple(sorted((c, a)))}
        )
    midpoint: dict[tuple[int, int], int] = {}
    for edge in requested:
        midpoint[edge] = len(node_list)
        node_list.append(0.5 * (nodes[edge[0]] + nodes[edge[1]]))

    new_triangles: list[list[int]] = []
    for tri_arr in triangles:
        p0, p1, p2 = (int(q) for q in tri_arr)
        e01, e12, e20 = (
            tuple(sorted((p0, p1))),
            tuple(sorted((p1, p2))),
            tuple(sorted((p2, p0))),
        )
        flags = (e01 in midpoint, e12 in midpoint, e20 in midpoint)
        count = sum(flags)
        m01 = midpoint.get(e01)
        m12 = midpoint.get(e12)
        m20 = midpoint.get(e20)
        if count == 0:
            pieces = [[p0, p1, p2]]
        elif count == 1 and flags[0]:
            pieces = [[p0, m01, p2], [m01, p1, p2]]
        elif count == 1 and flags[1]:
            pieces = [[p1, m12, p0], [m12, p2, p0]]
        elif count == 1:
            pieces = [[p2, m20, p1], [m20, p0, p1]]
        elif count == 2 and flags[0] and flags[1]:
            pieces = [[m01, p1, m12], [p0, m01, m12], [p0, m12, p2]]
        elif count == 2 and flags[1] and flags[2]:
            pieces = [[m12, p2, m20], [p1, m12, m20], [p1, m20, p0]]
        elif count == 2:
            pieces = [[m20, p0, m01], [p2, m20, m01], [p2, m01, p1]]
        else:
            pieces = [
                [p0, m01, m20],
                [m01, p1, m12],
                [m20, m12, p2],
                [m01, m12, m20],
            ]
        new_triangles.extend(_orient_ccw(node_list, piece) for piece in pieces)
    return np.asarray(node_list), np.asarray(new_triangles, dtype=int)


def adaptive_envelope_sequence(
    levels: int = 12, theta: float = 0.70, min_cells: int | None = None
) -> list[dict[str, object]]:
    initial = build_mesh(
        uniform_axis_q(Fraction(0), Fraction(1), 4),
        [
            S_LIFT_MIN_Q,
            S_VAL_MIN_Q,
            Fraction(-1, 2),
            Fraction(0),
            Fraction(1, 2),
            S_VAL_MAX_Q,
            S_LIFT_MAX_Q,
        ],
    )
    nodes = initial.nodes
    triangles = initial.triangles
    rows = []
    for level in range(levels):
        delta_theory, vertex_eval_width, delta_hat = _generic_metrics(nodes, triangles)
        eta_data_hat2 = _generic_probe_eta_hat(nodes, triangles, delta_hat)
        buffered_cells = int(
            np.count_nonzero(
                [
                    np.max(nodes[tri, 1]) <= float(S_VAL_MIN_Q)
                    or np.min(nodes[tri, 1]) >= float(S_VAL_MAX_Q)
                    for tri in triangles
                ]
            )
        )
        rows.append(
            {
                "level": level,
                "nodes": len(nodes),
                "cells": len(triangles),
                "max_delta_theory": float(delta_theory.max()),
                "max_delta_hat": float(delta_hat.max()),
                "max_vertex_eval_width": float(vertex_eval_width.max()),
                "eta_data_hat2_probe": eta_data_hat2,
                "buffered_cells": buffered_cells,
            }
        )
        if min_cells is not None and len(triangles) >= min_cells:
            break
        if level + 1 < levels:
            threshold = theta * float(delta_theory.max())
            marked = np.flatnonzero(delta_theory >= threshold)
            nodes, triangles = _red_green_refine(nodes, triangles, marked)
    return rows


def clip(poly, level, keep_above):
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ina = (a[2] >= level) if keep_above else (a[2] <= level)
        inb = (b[2] >= level) if keep_above else (b[2] <= level)
        if ina:
            out.append(a)
        if ina != inb:
            r = (level - a[2]) / (b[2] - a[2])
            out.append(tuple(a[k] + r * (b[k] - a[k]) for k in range(3)))
    return out


def correction(mesh, v, eps):
    total = Fraction(0)
    for tri in mesh.triangles:
        p = [(*mesh.nodes_q[int(i)], v[int(i)]) for i in tri]
        p = clip(clip(p, Fraction(1, 2) - eps, True), Fraction(1, 2) + eps, False)
        for i in range(1, len(p) - 1):
            a, b, c = p[0], p[i], p[i + 1]
            area = (
                abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2
            )
            d = [z[2] - Fraction(1, 2) for z in [a, b, c]]
            moment = (
                area
                * (
                    sum(q * q for q in d)
                    + sum(d[j] * d[k] for j in range(3) for k in range(j + 1, 3))
                )
                / 6
            )
            total += eps * eps * area - moment
    assert 0 <= total <= Fraction(3, 2) * eps * eps
    return total


def graph_upper(mesh, v, upper, t):
    assert t not in set(v)
    total = Fraction(0)
    for cell, tri in enumerate(mesh.triangles):
        p = [(*mesh.nodes_q[int(i)], v[int(i)], upper[int(i)]) for i in tri]
        cross = []
        for a, b in zip(p, p[1:] + p[:1]):
            if (a[2] < t < b[2]) or (b[2] < t < a[2]):
                r = (t - a[2]) / (b[2] - a[2])
                cross.append(tuple(a[k] + r * (b[k] - a[k]) for k in range(4)))
        if not cross:
            continue
        assert len(cross) == 2
        a, b = cross
        data = abs(b[0] - a[0]) * (
            (a[3] + b[3]) / 2 + Fraction.from_float(float(mesh.delta_theory[cell]))
        )
        total += data + ALPHA_Q * abs(b[1] - a[1])
    return total


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REFERENCE = ROOT / "reference"


def _plain_mat(value):
    if isinstance(value, dict):
        return {
            key[2:] if key.startswith("n_") and key[2:].isdigit() else key: _plain_mat(
                item
            )
            for key, item in value.items()
        }
    if isinstance(value, np.ndarray):
        return _plain_mat(value.tolist())
    if isinstance(value, list):
        return [_plain_mat(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_input(name):
    return _plain_mat(
        loadmat(DATA / f"{name}.mat", simplify_cells=True, mat_dtype=True)[name]
    )


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def decimal_bound(value, digits, rounding=ROUND_HALF_EVEN):
    with localcontext() as context:
        context.prec = 80
        if isinstance(value, Fraction):
            value = Decimal(value.numerator) / Decimal(value.denominator)
        else:
            value = Decimal(str(value))
        return str(value.quantize(Decimal(1).scaleb(-digits), rounding=rounding))


def upper_sig4(value):
    value = Decimal(str(value))
    return str(
        value.quantize(Decimal(1).scaleb(value.adjusted() - 3), rounding=ROUND_CEILING)
    )
