"""Exploratory SWAP SDP for the antiperiodic ring at m=3,4.

Run: python -B src/swap_benchmark.py --output src/swap_results.json
Requires NumPy, SciPy and Clarabel. No fitting or random seeds are used.

On each side Z=M0 and the two output rows of the isometry are
K0=(I+Z)/2, K1=X(I-Z)/2. Their squared norms sum to I for any reflections.
At m=3 use X=sign(M1+M2), with sign(0)=+1; at m=4 use X=M2.
For ideal Mj=cos(phi+2*j*theta) Z_Pauli+sin(phi+2*j*theta) X_Pauli
these choices give the axis phi+pi/2: at m=3 the sum has length sqrt(3)
and bisects its two directions, and at m=4 the second step is a right angle.
The rows correspond to writing the Z bit to |0> and applying X controlled
on that bit. On the ideal qubit they extract its amplitudes in the local
frame. Bob's frame is rotated by theta; undo it by R(theta) on his output,
where R(t)=[[cos(t/2),-sin(t/2)],[sin(t/2),cos(t/2)]].
Equivalently compare the raw outputs to t=(I x R(-theta))|Phi+>.
For unobserved devices/junk traced out, squared fidelity is <T* T> with
T=sum_ab t_ab K_a(A)K_b(B). The only data constraint is the mean score.

All moment indices are pairs of local reduced words, with only adjacent
equal letters cancelled. Taking the real part of a physical Gram matrix
preserves PSD on real test vectors and both real objectives. Real parts of
adjoint moments agree, including for arbitrary complex device realizations.
Gram and polar localizing matrices below are finite principal tests, hence
give an outer relaxation. For D=M1+M2, X D=D X=|D| for the physical X,
including on the kernel. Impose Hermiticity and positivity of compressed
XD, allowing other extensions consistent with those finite tests.
"""

import argparse
import json
import platform
from collections import defaultdict
from itertools import product
from math import cos, pi, sin, sqrt, tan
from pathlib import Path

import clarabel
import numpy as np
import scipy
from scipy import sparse


DEFAULT_EPS = (0.0, 0.00001, 0.0001, 0.001, 0.01, 0.04)
TOL = 1e-7
REGULARIZATION = 1e-7
I = ((), ())


def reduce_word(letters):
    stack = []
    for letter in letters:
        if stack and stack[-1] == letter:
            stack.pop()
        else:
            stack.append(letter)
    return tuple(stack)


def moment(left, middle, right):
    """Canonical real part of <left^dagger middle right>."""
    a, b = (reduce_word(u[::-1] + w + v) for u, w, v in zip(left, middle, right))
    return min((a, b), (a[::-1], b[::-1]))


def ring(m):
    # Same integer convention as probe_ab.py; no dependency on its SDP/Arb stack.
    weights = np.zeros((m, m), dtype=int)
    for i in range(2 * m):
        for step, weight in [(1, 3), (3, -1)]:
            wraps, j = divmod(i + step, 2 * m)
            a, b = (i, j) if i % 2 == 0 else (j, i)
            weights[a // 2, b // 2] += (-1) ** wraps * weight
    return weights


def target(theta):
    c, s = cos(theta / 2), sin(theta / 2)
    return np.array([[c, -s], [s, c]]) / sqrt(2)  # rows Alice, columns Bob


def fidelity_polynomial(x, t):
    rows = [[((), 0.5), ((0,), 0.5)], [((x,), 0.5), ((x, 0), -0.5)]]
    amplitude = defaultdict(float)
    for a, b in product(range(2), repeat=2):
        for (u, p), (v, q) in product(rows[a], rows[b]):
            amplitude[u, v] += t[a, b] * p * q
    fidelity = defaultdict(float)
    for (u, p), (v, q) in product(amplitude.items(), repeat=2):
        fidelity[moment(u, I, v)] += p * q
    return fidelity


def psd_entries(basis, insertions, require_hermitian=False):
    """Upper triangle in Clarabel's column-major svec convention."""
    entries, equalities = [], []
    for j, right in enumerate(basis):
        for i, left in enumerate(basis[:j + 1]):
            scale = 1 if i == j else sqrt(2)
            upper = defaultdict(float)
            skew = defaultdict(int)
            for w in insertions:
                key = moment(left, w, right)
                upper[key] += scale
                if require_hermitian and i != j:
                    skew[key] += 1
                    skew[moment(right, w, left)] -= 1
            entries.append(upper)
            eq = tuple(sorted((k, c) for k, c in skew.items() if c))
            if eq:
                equalities.append(eq if eq[0][1] > 0 else tuple((k, -c) for k, c in eq))
    return entries, equalities


class Relaxation:
    def __init__(self, m):
        self.m = m
        self.theta = pi / (2 * m)  # q*=1 at both requested sizes
        self.beta = 3 * cos(self.theta) - cos(3 * self.theta)
        self.weights = ring(m)
        x = 3 if m == 3 else 2
        singles = [(), *((j,) for j in range(4))]  # m=3 includes auxiliary 3
        words = [*singles, (x, 0)]
        if m == 3:
            words.append((0, x))
        self.block_orders = []
        psd_rows = []
        equalities = set()

        def block(basis, insertions, hermitian=False):
            rows, eqs = psd_entries(basis, insertions, hermitian)
            self.block_orders.append(len(basis))
            psd_rows.extend(rows)
            equalities.update(eqs)

        block(list(product(words, repeat=2)), [I])
        if m == 3:
            for party in (0, 1):
                # Include measured letters on the opposite side: otherwise
                # the polar compression loses much of the score information.
                basis = list(product(singles, words) if party == 0
                             else product(words, singles))
                insertions = [((x, j), ()) if party == 0 else ((), (x, j))
                              for j in (1, 2)]
                block(basis, insertions, hermitian=True)

        eq_rows = [{I: 1.0}, *(dict(eq) for eq in sorted(equalities))]
        score = {((i,), (j,)): float(self.weights[i, j]) / (2 * m)
                 for i, j in product(range(m), repeat=2) if self.weights[i, j]}
        all_rows = [*eq_rows, score, *psd_rows]
        self.keys = sorted({key for row in all_rows for key in row})
        index = {key: i for i, key in enumerate(self.keys)}
        self.cost = np.zeros(len(index))
        for key, coefficient in fidelity_polynomial(x, target(self.theta)).items():
            self.cost[index[key]] = coefficient
        rr, cc, vv = [], [], []
        for i, row in enumerate(all_rows):
            for key, c in row.items():
                rr.append(i)
                cc.append(index[key])
                vv.append(c)
        self.matrix = sparse.csc_matrix((vv, (rr, cc)), shape=(len(all_rows), len(index)))
        self.eq_count = len(eq_rows)
        self.score_row = self.eq_count
        self.rhs = np.zeros(len(all_rows))
        # -matrix*y + s = rhs, so s_score=H-threshold, s_psd=svec(block).
        self.rhs[0] = -1
        cones = [clarabel.ZeroConeT(self.eq_count), clarabel.NonnegativeConeT(1),
                 *(clarabel.PSDTriangleConeT(n) for n in self.block_orders)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.static_regularization_constant = REGULARIZATION
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = TOL
        p = sparse.csc_matrix((len(index), len(index)))
        self.solver = clarabel.DefaultSolver(p, self.cost, -self.matrix, self.rhs, cones, settings)

    def diagnostics(self, y, threshold):
        values = self.matrix @ y
        off = self.score_row + 1
        minima = []
        for n in self.block_orders:
            j, i = np.tril_indices(n)  # (column,row) of the upper triangle
            block = np.zeros((n, n))
            block[i, j] = block[j, i] = values[off:off + len(i)] / np.where(i == j, 1, sqrt(2))
            off += len(i)
            minima.append(float(np.linalg.eigvalsh(block)[0]))
        return {
            "normalization_error": abs(values[0] - 1),
            "polar_hermiticity_max_abs": max(abs(values[1:self.eq_count]), default=0.0),
            "mean_score": values[self.score_row],
            "score_shortfall": max(0.0, threshold - values[self.score_row]),
            "min_eigenvalue_by_block": minima,
        }

    def solve(self, epsilon):
        threshold = self.beta - epsilon
        self.rhs[self.score_row] = -threshold
        self.solver.update(b=self.rhs)
        solution = self.solver.solve()
        if str(solution.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(f"m={self.m}, epsilon={epsilon}: {solution.status}")
        y = np.asarray(solution.x)
        return {
            "epsilon": epsilon, "mean_score_threshold": threshold,
            "status": str(solution.status), "iterations": solution.iterations,
            "solve_seconds": solution.solve_time,
            "sdp_primal_F": float(self.cost @ y), "sdp_dual_F": solution.obj_val_dual,
            "absolute_primal_dual_gap": abs(solution.obj_val - solution.obj_val_dual),
            "solver_primal_residual": solution.r_prim, "solver_dual_residual": solution.r_dual,
            **self.diagnostics(y, threshold),
        }


def planar(angle):
    return np.array([[cos(angle), sin(angle)], [sin(angle), -cos(angle)]])


def qubit_strategy(model, angles, name, *, polar_kernel=False, audit=False):
    """Evaluate physical Kraus amplitudes without using the moment polynomial."""
    m = model.m
    parties, swaps = [], []
    for offset in (0, 1):
        ops = [planar(angle) for angle in angles[offset::2]]
        if m == 3:
            if polar_kernel:  # m=3, q=3: M1=-M2 identically
                ops.append(np.eye(2))
            else:
                eig, basis = np.linalg.eigh(ops[1] + ops[2])
                ops.append((basis * np.where(eig < 0, -1, 1)) @ basis.T)
        z, x = ops[0], ops[3 if m == 3 else 2]
        swaps.append([(np.eye(2) + z) / 2, x @ (np.eye(2) - z) / 2])
        parties.append(ops)
    t = target(model.theta)
    bell = np.eye(2).ravel() / sqrt(2)
    vectors = np.stack([np.kron(a, b) @ bell for a, b in product(*swaps)])
    f = float(np.linalg.norm(t.ravel() @ vectors) ** 2)
    corr = np.array([[np.trace(a.T @ b) / 2 for b in parties[1][:m]]
                     for a in parties[0][:m]])
    score = float(np.sum(model.weights * corr) / (2 * m))
    point = (name, score, f)
    if not audit:
        return point, None
    cache = []
    for side in (0, 1):
        local = {}
        for w in {key[side] for key in model.keys}:
            op = np.eye(2)
            for letter in w:
                op = op @ parties[side][letter]
            local[w] = op
        cache.append(local)
    y = np.array([np.trace(cache[0][a].T @ cache[1][b]) / 2 for a, b in model.keys])
    check = model.diagnostics(y, score)
    check.update(direct_F=f, direct_mean_score=score, polynomial_error=abs(model.cost @ y - f),
                 output_trace_error=abs(np.sum(vectors**2) - 1))
    if max(check["polynomial_error"], check["output_trace_error"], abs(check["mean_score"] - score),
           check["normalization_error"], check["polar_hermiticity_max_abs"],
           -min(check["min_eigenvalue_by_block"])) > 1e-9:
        raise ArithmeticError(f"Physical calibration failed: {check}")
    return point, check


def physical_points(model):
    angles = np.arange(2 * model.m) * model.theta
    ideal, calibration = qubit_strategy(model, angles, "Phi+, winding 1", audit=True)
    if max(abs(ideal[1] - model.beta), abs(ideal[2] - 1)) > 1e-10:
        raise ArithmeticError("Ideal extraction mismatch")
    points = [ideal]
    for q in range(3, 2 * model.m, 2):
        point, _ = qubit_strategy(model, q * angles, f"Phi+, winding {q}",
                                  polar_kernel=(model.m == 3 and q == 3), audit=True)
        points.append(point)
    t = target(model.theta)
    for a, b in product(product((1, -1), repeat=model.m), repeat=2):
        score = np.array(a) @ model.weights @ np.array(b) / (2 * model.m)
        f = t[int(a[0] < 0), int(b[0] < 0)] ** 2
        points.append((f"deterministic A={a}, B={b}", float(score), float(f)))
    return points, calibration


def deformed_angles(model, threshold, direction):
    """Explicit qubit attack, chosen by an exploratory Hessian at the ideal spiral.

    Directions are fixed rounded coordinates. Bisection merely finds a physical
    input meeting the score threshold; it assumes no global worst-case property.
    """
    ideal = np.arange(2 * model.m) * model.theta
    candidates = []
    for sign in (-1, 1):
        def score(step):
            angles = ideal + sign * step * direction
            correlations = np.cos(angles[::2, None] - angles[None, 1::2])
            return float(np.sum(model.weights * correlations) / (2 * model.m))

        lo, hi = 0.0, pi / 2
        if score(hi) < threshold:
            for _ in range(48):
                mid = (lo + hi) / 2
                if score(mid) >= threshold:
                    lo = mid
                else:
                    hi = mid
        else:
            lo = hi
        step = sign * lo
        name = f"Phi+, angle_i=i*theta+({step!r})*direction_i"
        point, _ = qubit_strategy(model, ideal + step * direction, name)
        candidates.append(point)
    return candidates


def physical_comparison(points, threshold):
    # Shared classical flag chooses between ideal and a concrete alternative.
    top, high, f_top = points[0]
    candidates = [(f_top, top, 0.0, high, high, f_top)]
    for name, score, f in points[1:]:
        weight = min(1.0, (high - threshold) / (high - score)) if score < high else 1.0
        weight = max(0.0, weight)
        candidates.append(((1 - weight) * f_top + weight * f, name, weight,
                           (1 - weight) * high + weight * score, score, f))
    f, name, weight, score, alt_score, alt_f = min(candidates)
    return {"F": f, "mean_score": score, "alternative": name, "alternative_weight": weight,
            "alternative_score": alt_score, "alternative_F": alt_f}


def analytic_constants(model):
    # m=3: cos(3q*pi/6)=0 for all three odd modes, so h_a=2h and K=2.
    # m=4: the adjacent winding attains the spectral maximum 1+3*cot(pi/8).
    a = 2.0 if model.m == 3 else 1 + sqrt(2)
    transfer = 2.0 if model.m == 3 else 1 + 3 / tan(pi / 8)
    k = sqrt(1 + a)
    # Here a>=1 and k^3-(3a-1)=(2-k)^2*(k+1), avoiding subtraction.
    c = max(2 / (a * k), 1 / ((2 - k)**2 * (k + 1)))
    slope = c * transfer
    detuning = 2 * sqrt(2) - model.beta
    return {"a": a, "C_a": c, "K_m": transfer, "C_a_K_m": slope, "C_1": sqrt(2),
            "detuning": detuning, "branch_crossover_epsilon": sqrt(2) * detuning / (slope - sqrt(2))}


def benchmark(m, deficits):
    model = Relaxation(m)
    points, calibration = physical_points(model)
    constants = analytic_constants(model)
    directions = {3: np.array([0, 9, 8, 5, 4, 1]) / 9,
                  4: np.array([0, 0, 3, 7, 10, 10, 7, 3]) / 10}
    direction = directions[m]
    rows = []
    for eps in deficits:
        row = model.solve(eps)
        threshold = row["mean_score_threshold"]
        alternatives = deformed_angles(model, threshold, direction)
        row["physical_mixture"] = physical_comparison([*points, *alternatives], threshold)
        row["physical_minus_sdp_F"] = row["physical_mixture"]["F"] - row["sdp_primal_F"]
        losses = {"retuned_window": constants["C_a_K_m"] * eps,
                  "CHSH_window": constants["C_1"] * (eps + constants["detuning"])}
        row["analytic_infidelity_terms"] = losses
        row["analytic_better_window"] = min(losses, key=losses.get)
        row["analytic_window_F_floor"] = max(0.0, 1 - min(losses.values()))
        rows.append(row)
    return {"m": m, "theta": model.theta, "beta": model.beta, "integer_weights": model.weights.tolist(),
            "psd_block_orders": model.block_orders, "real_moments": len(model.keys),
            "linear_equalities": model.eq_count, "analytic_constants": constants,
            "qubit_deformation_direction": direction.tolist(),
            "ideal_calibration": calibration, "points": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--m", type=int, nargs="+", choices=(3, 4), default=(3, 4))
    parser.add_argument("--epsilon", type=float, nargs="+", default=DEFAULT_EPS)
    args = parser.parse_args()
    if any(not np.isfinite(e) or e < 0 for e in args.epsilon):
        parser.error("epsilon must be finite and nonnegative")
    report = {
        "purpose": "Exploratory finite outer-relaxation optima and physical comparisons. All numbers are floating point, with no certified bound.",
        "input": "Only <H_m> >= beta-epsilon; H_m=sum_ij integer_weights[i,j] A_i B_j/(2m). No marginal or individual correlator data.",
        "swap": "On both sides Z=M0, X=sign(M1+M2) for m=3 (sign(0)=+1), X=M2 for m=4. K0=(I+Z)/2, K1=X(I-Z)/2, append output bit 0/1 for these two rows. Bob post-rotates by R_y(theta).",
        "fidelity": "Squared overlap <Phi+|rho_out|Phi+>, rho_out normalized after tracing junk. Minimize for this fixed calibrated swap. No square root, postselection or maximization over channels.",
        "relaxation": "Real Gram of W x W, W={I,M0,M1,M2,M3,X M0}, additionally M0 X at m=3; M3 is auxiliary at m=3. Identify moments by adjacent cancellations, cross-party commutation and simultaneous reversal. No within-party sorting. For m=3 add two PSD localizers of X(M1+M2) with Hermiticity equalities on local singleton words (including I) times opposite W.",
        "interpretation": "The exact relaxed minimum is <= the physical fixed-map infimum, which is <= the fidelity of any displayed physical mixture. The numerical primal/dual pair estimates only the relaxation. A different extraction may do better.",
        "analytic_comparator": "MATHEMATICAL_RESULTS.md sections 4-5, specialized to m=3,4. F >= max(0,1-min(C(a)*K_m*epsilon,sqrt(2)*(epsilon+2*sqrt(2)-beta))). a=sin(3*theta)/sin(theta); C(a)=max(2/(a*sqrt(1+a)),1/((1+a)^(3/2)-max(1+a,3*a-1))); C(1)=sqrt(2). K_3=2, K_4=1+3*cot(pi/8). Same mean score and squared fidelity. The analytic window and isometry can be selected; the SDP and physical strategies evaluate the fixed map specified above.",
        "physical_comparator": "Flagged mixture of the ideal realization and one explicit strategy: deterministic outputs, odd winding, or Phi+ with local reflections cos(angle_i) Z + sin(angle_i) X, even i for Alice, odd i for Bob. The per-size direction is in site order. All scores and overlaps are evaluated on physical realizations.",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "clarabel": clarabel.__version__},
        "solver": {"name": "Clarabel", "threads": 1, "absolute_relative_and_feasibility_tolerance": TOL,
                   "static_regularization_constant": REGULARIZATION},
        "sources": ["https://arxiv.org/abs/1307.7053", "https://arxiv.org/abs/0803.4290"],
        "runs": [benchmark(m, args.epsilon) for m in args.m],
    }
    log = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(log, encoding="utf-8")
    else:
        print(log, end="")


if __name__ == "__main__":
    main()
