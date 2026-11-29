from fractions import Fraction as Q
from itertools import permutations
from math import factorial, isqrt

import cvxpy as cp
import numpy as np
import scipy.sparse as sp
from threadpoolctl import threadpool_limits

import common as m


ALPHA = Q(1, 40)


MU = Q(3, 25)


A = Q(1, 2)


B = Q(4, 5)


BUFFER = Q(3, 4)


TICKS = 2**28


LEVEL = Q(1, 2) + Q(1, 2 * TICKS)


SCALE = 10**13


DIRECTIONS = tuple(permutations(range(3)))


def density(point):
    x, y, s = point
    return 1 + (s * s - A * A) ** 2 + B * (x + y - 1) * s


def axes(n, ns):
    return tuple(
        [
            (Q(i, n), Q(j, n), Q(-1) + Q(2 * k, ns))
            for i in range(n + 1)
            for j in range(n + 1)
            for k in range(ns + 1)
        ]
    )


def make_mesh(n, ns):
    points = axes(n, ns)
    stride = ((n + 1) * (ns + 1), ns + 1, 1)
    anchor_ids = (
        np.arange(len(points)).reshape(n + 1, n + 1, ns + 1)[:-1, :-1, :-1].ravel()
    )
    offsets = np.array(
        [[0, stride[a], stride[a] + stride[b], sum(stride)] for a, b, c in DIRECTIONS]
    )
    tets = (anchor_ids[:, None, None] + offsets[None, :, :]).reshape(-1, 4)
    columns = np.repeat(np.arange(n * n), ns * 6)
    slabs = np.tile(np.repeat(np.arange(ns), 6), n * n)
    vertex_rho = [density(point) for point in points]
    hx = Q(1, n)
    hs = Q(2, ns)
    radii = []
    for k in range(ns):
        sa, sb = -1 + k * hs, -1 + (k + 1) * hs
        max_second = max(abs(12 * sa * sa - 4 * A * A), abs(12 * sb * sb - 4 * A * A))
        if sa <= 0 <= sb:
            max_second = max(max_second, 4 * A * A)
        radii.append(max_second * hs**2 / 8 + B * (2 * hx) * hs / 4)
    return points, tets, columns, slabs, vertex_rho, radii


def oriented_edges(tets):
    count = len(tets)
    mask = np.arange(count) % 6
    positions = np.array(
        [[order.index(axis) for axis in range(3)] for order in DIRECTIONS]
    )[mask]
    rows = np.arange(count)[:, None]
    return tets[rows, positions], tets[rows, positions + 1]


def primal_candidate(n, ns, mesh):
    points, tets, _, slabs, node_density, radius = mesh
    lo, hi = oriented_edges(tets)
    nt = len(tets)
    volume = Q(1, 3 * n * n * ns)
    steps = np.array([n, n, ns / 2])
    avg_rho = np.array(
        [
            float(sum(node_density[i] for i in ids) / 4 - radius[k])
            for ids, k in zip(tets, slabs)
        ]
    )
    v = cp.Variable(len(points))
    gradients = [steps[j] * (v[hi[:, j]] - v[lo[:, j]]) for j in range(3)]
    mass_rows = np.repeat(tets, 4, axis=1).ravel()
    mass_columns = np.tile(tets, (1, 4)).ravel()
    local_mass = (np.ones((4, 4)) + np.eye(4)) * float(volume) / 20
    mass = sp.coo_matrix(
        (np.tile(local_mass.ravel(), nt), (mass_rows, mass_columns)),
        shape=(len(points), len(points)),
    ).tocsr()
    lower = [i for i, p in enumerate(points) if p[2] <= -BUFFER]
    upper = [i for i, p in enumerate(points) if p[2] >= BUFFER]
    objective = float(volume) * (
        -avg_rho @ gradients[2]
        + float(ALPHA) * cp.sum(cp.norm(cp.vstack(gradients[:2]), 2, axis=0))
    ) + 2 * float(MU) * cp.quad_form(v - 0.5, cp.psd_wrap(mass))
    program = cp.Problem(
        cp.Minimize(objective),
        [v >= 0, v <= 1, v[hi[:, 2]] <= v[lo[:, 2]], v[lower] == 1, v[upper] == 0],
    )
    with threadpool_limits(limits=1):
        program.solve(**m.CLARABEL_OPTIONS)
    if program.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
        raise RuntimeError(f"Clarabel returned {program.status}")
    ticks = (
        np.rint(np.clip(v.value, 0, 1) * TICKS)
        .astype(np.int64)
        .reshape(n + 1, n + 1, ns + 1)
    )
    for k in range(ns + 1):
        s = -1 + Q(2 * k, ns)
        if s <= -BUFFER:
            ticks[:, :, k] = TICKS
        elif s >= BUFFER:
            ticks[:, :, k] = 0
        else:
            ticks[:, :, k] = np.minimum(ticks[:, :, k], ticks[:, :, k - 1])
    return ticks.ravel().tolist(), program.status


def floor_scaled(value):
    return (value.numerator * SCALE) // value.denominator


def ceil_scaled(value):
    return -floor_scaled(-value)


def sqrt_bounds(q):
    scaled = q.numerator * SCALE * SCALE
    lower = isqrt(scaled // q.denominator)
    upper = lower + (lower * lower * q.denominator < scaled)
    return Q(lower, SCALE), Q(upper, SCALE)


def threshold_facets(points, indices, v):
    below = [i for i in indices if v[i] < LEVEL]
    above = [i for i in indices if v[i] > LEVEL]
    if not below or not above:
        return []

    def intersect(i, j):
        a, b = points[i], points[j]
        t = (LEVEL - v[i]) / (v[j] - v[i])
        return tuple(x + t * (y - x) for x, y in zip(a, b))

    if len(below) == 1:
        return [tuple(intersect(below[0], j) for j in above)]
    if len(above) == 1:
        return [tuple(intersect(i, above[0]) for i in below)]
    a, b, c, d = (
        intersect(i, j)
        for i, j in (
            (below[0], above[0]),
            (below[0], above[1]),
            (below[1], above[1]),
            (below[1], above[0]),
        )
    )
    return [(a, b, c), (a, c, d)]


def averaging_polynomial(facet):
    x, y, s = map(tuple, zip(*facet))

    def moment(power):
        coefficients = sum(
            s[0] ** i * s[1] ** j * s[2] ** (power - i - j)
            for i in range(power + 1)
            for j in range(power - i + 1)
        )
        return Q(2 * factorial(power), factorial(power + 2)) * coefficients

    tilt = tuple(a + b - 1 for a, b in zip(x, y))
    product = (sum(tilt) * sum(s) + sum(a * b for a, b in zip(tilt, s))) / 12
    return 1 + moment(4) - 2 * A * A * moment(2) + A**4 + B * product


def face_key(points, ids, omitted):
    keys = tuple(sorted(i for i in ids if i != omitted))
    a, b, c = (points[i] for i in keys)
    ab = tuple(y - x for x, y in zip(a, b))
    ac = tuple(y - x for x, y in zip(a, c))
    normal_z = ab[0] * ac[1] - ab[1] * ac[0]
    return keys, normal_z


def column_dual_lower_bound(n, mesh, m_c):
    points, tets, columns, slabs, node_density, radii = mesh
    face_flux = {}
    for col, ids, slab in zip(columns, tets, slabs):
        phi_s = -m_c[col]
        for k in ids:
            assert phi_s + node_density[k] - radii[slab] >= 0
        for i in ids:
            key, normal_z = face_key(points, ids, i)
            flux = phi_s * normal_z / 2
            if key in face_flux:
                assert face_flux.pop(key) == flux
            else:
                face_flux[key] = flux
    for key, flux in face_flux.items():
        xyz = [points[i] for i in key]
        if not all(p[2] == -1 for p in xyz) and not all(p[2] == 1 for p in xyz):
            assert flux == 0 and any(
                all(p[axis] == side for p in xyz) for axis in (0, 1) for side in (0, 1)
            )

    l_minus = sum(m_c) / n**2
    bottom_up = sum(
        (abs(face_key(points, (*key, -1), -1)[1]) / 2)
        * (
            -m_c[
                min(int(points[i][0] * n) for i in key) * n
                + min(int(points[i][1] * n) for i in key)
            ]
        )
        for key in face_flux
        if all(points[i][2] == -1 for i in key)
    )
    assert bottom_up == -l_minus
    return l_minus


def audit(n, ns, mesh, ticks):
    points, tets, columns, slabs, node_density, radii = mesh
    v = [Q(x, TICKS) for x in ticks]
    assert all(0 <= x <= 1 and x != LEVEL for x in v)
    assert all(v[i] == 1 for i, p in enumerate(points) if p[2] <= -BUFFER)
    assert all(v[i] == 0 for i, p in enumerate(points) if p[2] >= BUFFER)
    lo, hi = oriented_edges(tets)
    m_c = [None] * (n * n)
    volume = Q(1, 3 * n * n * ns)
    mass = data_radius = Q(0)
    primal_ceil = 0
    partition_floor = partition_ceil = 0
    graph_floor = graph_ceil = graph_upper = 0
    projected = []
    for index, ids in enumerate(tets):
        k = slabs[index]
        col = columns[index]
        delta = radii[k]
        rho_low = min(node_density[j] for j in ids) - delta
        if m_c[col] is None or rho_low < m_c[col]:
            m_c[col] = rho_low
        gx, gy, gs = [
            (v[j] - v[i]) * step
            for i, j, step in zip(lo[index], hi[index], (n, n, Q(ns, 2)))
        ]
        assert gs <= 0
        mass += volume * (-gs)
        data_radius += 2 * delta * volume * (-gs)
        values = [v[i] for i in ids]
        square_sum = sum(x * x + (1 - x) ** 2 for x in values)
        squared_sums = sum(values) ** 2 + (4 - sum(values)) ** 2
        primal_cell_energy = (
            volume * (-gs) * (sum(node_density[i] for i in ids) / 4 - delta)
        )
        primal_cell_energy += MU * volume * (square_sum + squared_sums) / 20
        primal_cell_energy += ALPHA * volume * sqrt_bounds(gx * gx + gy * gy)[1]
        primal_ceil += ceil_scaled(primal_cell_energy)
        p0 = points[ids[0]]

        direction = DIRECTIONS[index % 6]
        for facet in threshold_facets(points, ids, v):
            p, q, r = facet
            a = [y - x for x, y in zip(p, q)]
            b = [y - x for x, y in zip(p, r)]
            normal = [
                a[(j + 1) % 3] * b[(j + 2) % 3] - a[(j + 2) % 3] * b[(j + 1) % 3]
                for j in range(3)
            ]
            area_xy = abs(normal[2]) / 2
            tv_l, tv_u = sqrt_bounds((normal[0] ** 2 + normal[1] ** 2) / 4)
            partition_floor += floor_scaled(area_xy)
            partition_ceil += ceil_scaled(area_xy)
            energy = area_xy * averaging_polynomial(facet)
            graph_floor += floor_scaled(energy + ALPHA * tv_l)
            graph_ceil += ceil_scaled(energy + ALPHA * tv_u)
            if area_xy:
                projected.append(facet)
            envelope_values = []
            for x in facet:
                w = [(a - b) * step for a, b, step in zip(x, p0, (n, n, Q(ns, 2)))]
                a, b, c = [w[i] for i in direction]
                weights = (1 - a, a - b, b - c, c)
                assert min(weights) >= 0 and sum(weights) == 1
                envelope_values.append(
                    sum(lam * node_density[i] for lam, i in zip(weights, ids)) + delta
                )
            graph_upper += ceil_scaled(
                area_xy * sum(envelope_values) / 3 + ALPHA * tv_u
            )
    assert mass == 1 and partition_floor <= SCALE <= partition_ceil

    l_minus = column_dual_lower_bound(n, mesh, m_c)
    lifted_gap_upper = Q(primal_ceil, SCALE) - l_minus - MU * (2 - BUFFER)
    total = lifted_gap_upper + data_radius
    independent_trial_upper = 1 - B * A / 3 + 2 * A * ALPHA * sqrt_bounds(Q(2))[1]
    assert l_minus <= Q(graph_floor, SCALE) <= Q(graph_ceil, SCALE)
    assert Q(graph_floor, SCALE) <= Q(graph_upper, SCALE)
    assert independent_trial_upper < 1
    return {
        "n": n,
        "ns": ns,
        "tetrahedra": len(tets),
        "nodes": len(points),
        "threshold": str(LEVEL),
        "vertical_mass": str(mass),
        "recovered_min": float(min(z[2] for f in projected for z in f)),
        "recovered_max": float(max(z[2] for f in projected for z in f)),
        "minimum_lower": str(l_minus),
        "graph_energy_lower": str(Q(graph_floor, SCALE)),
        "graph_energy_upper": str(Q(graph_ceil, SCALE)),
        "envelope_upper": str(Q(graph_upper, SCALE)),
        "lifted_gap_upper": str(lifted_gap_upper),
        "data_upper": str(data_radius),
        "total_upper": str(total),
        "independent_nonconstant_trial_upper": str(independent_trial_upper),
        "verified_shared_normal_flux": True,
    }, projected


def run(output, archived):
    from plot_figures import save_field_panels

    witnesses = m.load_input("lifted_2d") if archived else {}
    rows = []
    panels = []
    checks = []
    for n, ns in ((8, 16), (12, 24)):
        mesh = make_mesh(n, ns)
        witness = witnesses.get(str(n))
        if witness:
            ticks, status = witness["v_ticks"], witness["solver"]
        else:
            ticks, status = primal_candidate(n, ns, mesh)
        row, projected = audit(n, ns, mesh, ticks)
        row["solver"] = status
        if witness:
            assert witness["certification"] == row
        checks.append(row)
        panels.append((n, ns, projected))
        rows.append(
            {
                "n": n,
                "N_s": ns,
                "tetrahedra": row["tetrahedra"],
                "L_minus": m.decimal_bound(Q(row["minimum_lower"]), 6, m.ROUND_FLOOR),
                "energy_lo": m.decimal_bound(
                    Q(row["graph_energy_lower"]), 6, m.ROUND_FLOOR
                ),
                "energy_hi": m.decimal_bound(
                    Q(row["graph_energy_upper"]), 6, m.ROUND_CEILING
                ),
                "U": m.decimal_bound(Q(row["envelope_upper"]), 6, m.ROUND_CEILING),
            }
        )
        print(f"Checked two-dimensional pair, n={n}, N_s={ns}.", flush=True)
    m.write_csv(output / "table6.csv", rows)
    m.write_csv(output / "two_dimensional_checks.csv", checks)
    save_field_panels(panels, output)


if __name__ == "__main__":
    from reproduce import main

    main(4, run)
