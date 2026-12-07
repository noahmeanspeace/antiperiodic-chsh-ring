"""Finite Stage B experiments. Run with --output PATH to retain the JSON log."""

import argparse
import json
from fractions import Fraction
from itertools import product
from math import comb, cos, pi, sin, sqrt
from pathlib import Path

import cvxpy as cp
import numpy as np
from flint import arb, ctx, fmpq


def ring_coefficients(m):
    """Rows are Alice (even sites), columns Bob (odd sites), before division by n."""
    n = 2 * m
    coefficients = np.zeros((m, m), dtype=int)
    for site in range(n):
        for step, weight in [(1, 3), (3, -1)]:
            wraps, end = divmod(site + step, n)
            alice, bob = (site, end) if site % 2 == 0 else (end, site)
            coefficients[alice // 2, bob // 2] += (-1) ** wraps * weight
    return coefficients


def ring_spectrum(m):
    # One representative of each conjugate pair of antiperiodic Fourier modes.
    labels = np.arange(1, 2 * m, 2)
    angles = labels * (pi / (2 * m))
    scores = 3 * np.cos(angles) - np.cos(3 * angles)
    order = np.argsort(scores)
    best, second = order[-1], order[-2]
    theta = angles[best]
    weight = sin(3 * theta) / sin(theta)
    tuned_scores = 3 * weight * np.cos(angles) - np.cos(3 * angles)
    others = order[:-1]
    ratios = (tuned_scores[best] - tuned_scores[others]) / (scores[best] - scores[others])
    # Coordinates for the three phases (s,u,v) of a 2 x 2 XOR witness.
    gradients = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]])
    curvature = np.diag([weight * cos(theta)] * 3 + [-cos(3 * theta)])
    hessian_min = np.linalg.eigvalsh(gradients.T @ curvature @ gradients)[0]
    return {
        "q": int(labels[best]),
        "runner_q": int(labels[second]),
        "quantum_spiral": float(scores[best]),
        "gap": float(scores[best] - scores[second]),
        "chsh_floor": float(2 * sqrt(2) - scores[best]),
        "local_weight": weight,
        "transfer_ratio": float(max(ratios)),
        "window_min_curvature": float(hessian_min),
    }


def q1_probe(m):
    n = 2 * m
    matrix = ring_coefficients(m)
    # Analytically maximize over Bob signs, enumerate all Alice signs exactly.
    local_numerator = max(int(np.abs(np.array(a) @ matrix).sum())
                          for a in product((-1, 1), repeat=m))
    spectrum = ring_spectrum(m)
    gram = cp.Variable((n, n), symmetric=True)
    score = cp.sum(cp.multiply(matrix, gram[::2, 1::2])) / n
    problem = cp.Problem(cp.Maximize(score), [cp.diag(gram) == 1, gram >> 0])
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-10, tol_gap_rel=1e-10,
                  tol_feas=1e-10)
    if problem.status != cp.OPTIMAL:
        raise RuntimeError(f"Q1 m={m} returned {problem.status}")
    # Twirling a real symmetric Gram over signed shifts gives one scalar
    # per conjugate pair. Its mass is the trace on the real cos/sin plane / n.
    masses = []
    for q in range(1, n, 2):
        phase = np.arange(n) * pi * q / n
        plane = sqrt(2 / n) * np.column_stack((np.cos(phase), np.sin(phase)))
        masses.append(float(np.trace(plane.T @ gram.value @ plane) / n))
    ideal_phase = spectrum["q"] * pi * np.arange(n) / n
    ideal_gram = np.cos(ideal_phase[:, None] - ideal_phase[None, :])
    qubit_score = float(np.sum(matrix * ideal_gram[::2, 1::2]) / n)
    return {
        "m": m, "classical_exact": str(Fraction(local_numerator, n)),
        "nnz": int(np.count_nonzero(matrix)), **spectrum,
        "Q1_status": problem.status, "Q1": float(problem.value),
        "qubit_score": qubit_score, "Q1_error": abs(problem.value - qubit_score),
        "fourier_masses": masses,
        "gram_max_error": float(np.max(np.abs(gram.value - ideal_gram))),
        "gram_min_eig": float(np.linalg.eigvalsh(gram.value)[0]),
        "diag_error": float(max(abs(np.diag(gram.value) - 1))),
    }


def winding_scan():
    rows = [(m, ring_spectrum(m)) for m in range(3, 513)]
    exceptions = []
    # Nearest positive odd q to m/2, taking the lower one on a tie.
    for m, row in rows:
        predicted = min(range(1, 2 * m, 2), key=lambda q: (abs(2 * q - m), q))
        if row["q"] != predicted:
            exceptions.append(m)
    by_size = dict(rows)
    samples = {}
    for m in [4, 8, 16, 32, 64, 128, 256, 512]:
        row = by_size[m]
        # All cross-party angles have odd differences. Each row of the
        # absolute correlation difference contains the same multiset.
        odd = np.arange(1, 2 * m, 2)
        top = np.cos(odd * pi * row["q"] / (2 * m))
        runner = np.cos(odd * pi * row["runner_q"] / (2 * m))
        samples[m] = {"m3_gap": m**3 * row["gap"], "gap": row["gap"],
                      "transfer_ratio": row["transfer_ratio"],
                      "cross_correlator_rms": float(np.sqrt(np.mean((top - runner)**2))),
                      "chsh_floor": row["chsh_floor"]}
    # Finite cancellation check at the largest sampled size, independent
    # of subtracting similarly sized binary64 scores.
    with ctx.workprec(128):
        angles = [fmpq(q, 1024) for q in [255, 257]]
        pair = [3 * arb.cos_pi_fmpq(k) - arb.cos_pi_fmpq(3 * k) for k in angles]
        arb_gap = str(pair[0] - pair[1])
    return {
        "sizes": len(rows), "nearest_odd_exceptions": exceptions,
        "smallest_gap": min((r["gap"], m) for m, r in rows),
        "largest_K_over_m": max((r["transfer_ratio"] / m, m) for m, r in rows),
        "smallest_window_curvature": min((r["window_min_curvature"], m) for m, r in rows),
        "arb_128_bit_gap_q255_minus_q257_m512": arb_gap,
        "local_weight_range": [min(r["local_weight"] for m, r in rows),
                               max(r["local_weight"] for m, r in rows)],
        "m_multiple_of_four": samples,
    }


def clifford_probe():
    # On a maximally entangled state, Bob uses normalized sum/difference
    # directions for two Clifford vectors with scalar product c.
    def edge_score(c):
        return sqrt(2 + 2 * c) + sqrt(2 - 2 * c)

    rows = []
    for m in [2, 3, 4]:
        for t in [1 / 8, 1 / 32, 1 / 128]:
            total_weight = comb(2 * m, 2) - 1 + t
            copy_deficit = (2 * sqrt(2) - 2) * t / total_weight
            # Rotate both last vectors towards opposite signs of the first
            # axis. Only two strong edges and the weak edge change score.
            rotation_loss = (2 * (2 * sqrt(2) - edge_score(sin(t)))
                             + t * (2 * sqrt(2) - edge_score(cos(2 * t))))
            rotated_deficit = rotation_loss / total_weight
            rows.append({"m": m, "t": t, "copy_deficit": copy_deficit,
                         "rotated_deficit": rotated_deficit,
                         "ratio": rotated_deficit / copy_deficit})
    return rows


def steering_probe():
    tilt = 0.75
    z = np.diag([1, -1])
    state = np.array([2, 0, 0, 1]) / sqrt(5)
    rows = []
    for m in range(1, 9):
        roots = np.exp(1j * pi * np.arange(m) / m)
        radius = max(abs(np.array(s) @ roots) / m for s in product((-1, 1), repeat=m))
        lhs = sqrt((1 + tilt) ** 2 + radius**2)
        closed_radius = 1 / (m * sin(pi / (2 * m)))
        trusted_part = tilt * np.kron(z, np.eye(2)) + np.kron(z, z)
        ideal = trusted_part.astype(complex)
        wrong = ideal.copy()
        for phase in roots:
            axis = np.array([[0, phase.conjugate()], [phase, 0]])
            ideal += np.kron(axis, axis.T) / m
            wrong += np.kron(axis, axis) / m
        rows.append({"m": m, "lhs_sign_search": lhs, "radius_error": abs(radius - closed_radius),
                     "target_score": float(np.vdot(state, ideal @ state).real),
                     "ideal_top_eigenvalue": float(np.linalg.eigvalsh(ideal)[-1]),
                     "wrong_transpose_score": float(np.vdot(state, wrong @ state).real)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    results = {"A_q1": [q1_probe(m) for m in range(3, 9)], "A_modes": winding_scan(),
               "B_weak_edge": clifford_probe(), "C_steering": steering_probe()}
    log = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(log, encoding="utf-8")
    else:
        print(log, end="")


if __name__ == "__main__":
    main()
