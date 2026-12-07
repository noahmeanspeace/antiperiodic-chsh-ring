"""Independent exact attacks on §§5–6. Inputs are raw reflections or winding numbers.

Matrix entries are exact algebraic numbers or symbolic expressions. Label inner
products use a cyclotomic field. No certificate or project code is read.
"""

import pytest
import sympy as sp


X = sp.Matrix([[0, 1], [1, 0]])
Y = sp.Matrix([[0, -sp.I], [sp.I, 0]])
Z = sp.diag(1, -1)
Q = sp.Rational
kron = sp.kronecker_product


def swap(z, x):
    identity = sp.eye(z.rows)
    return ((identity + z) / 2).col_join(x * (identity - z) / 2)


def lift(first, second):
    embedding = kron(sp.eye(first.rows), sp.Matrix([1, 0]))
    lifted = [kron(raw, Z) for raw in (first, second)]
    for raw, operator in zip((first, second), lifted):
        assert raw.H == raw and raw**2 == sp.eye(raw.rows)
        assert operator * embedding == embedding * raw
    return lifted


def spectral_parts(operator):
    """Recover |T|, sign_0(T), and ker(T) using orthogonal eigenspace projectors."""
    magnitude = sp.zeros(operator.rows)
    sign = sp.zeros(operator.rows)
    kernel = sp.zeros(operator.rows)
    for value, _, vectors in operator.eigenvects():
        basis = sp.Matrix.hstack(*vectors)
        projection = basis * (basis.H * basis).inv() * basis.H
        magnitude += abs(value) * projection
        sign += sp.sign(value) * projection
        if value == 0:
            kernel = projection
    return magnitude, sign, kernel


def check_axes_and_swap(z, x):
    identity = sp.eye(z.rows)
    assert z == z.H and x == x.H
    assert z**2 == x**2 == identity
    assert z * x == -x * z
    mapping = swap(z, x)
    assert mapping.H * mapping == identity
    for physical, target in ((z, Z), (x, X), (-sp.I * z * x, Y)):
        assert mapping * physical == kron(target, identity) * mapping


def test_left_mixed_kernels_in_odd_dimension():
    # Two coincident scalar pairs of opposite signs, one opposite pair, and
    # one irreducible complex block. Rotate the first two physical directions
    # so a diagonal-coordinate fallback cannot recognize either kernel.
    change = sp.diag(sp.Matrix([[3, -4], [4, 3]]) / 5, sp.eye(3))
    middle, difference = Q(3, 5) * Z, Q(4, 5) * Y
    first = change * sp.diag(1, 1, -1, middle - difference) * change.H
    second = change * sp.diag(1, -1, -1, middle + difference) * change.H
    a0, a2 = lift(first, second)
    m, n = (a0 + a2) / 2, (a2 - a0) / 2
    u, sign_m, ker_m = spectral_parts(m)
    v, sign_n, ker_n = spectral_parts(n)
    assert (ker_m.rank(), ker_n.rank()) == (2, 4)
    assert ker_m * ker_n == sp.zeros(10)
    aux_x = kron(sp.eye(5), X)
    z, x = sign_m + ker_m * aux_x, sign_n + ker_n * aux_x
    assert (u * z, v * x) == (m, n)
    assert u**2 + v**2 == sp.eye(10)
    for central in (u, v):
        for axis in (z, x):
            assert central * axis == axis * central
    check_axes_and_swap(z, x)

    # Filling a zero sign by +I is a reflection and reconstructs M exactly,
    # yet fails the Pauli relation. Reconstruction alone would accept it.
    wrong_z = sign_m + ker_m
    assert wrong_z**2 == sp.eye(10) and u * wrong_z == m
    assert wrong_z * x + x * wrong_z != sp.zeros(10)


def test_right_parallel_and_antiparallel_kernels_coexist_with_complex_block():
    b1, b3 = lift(sp.diag(1, -1, X), sp.diag(1, 1, (-3 * X + 4 * Y) / 5))
    d = (b1 * b3 + b3 * b1) / 2
    residual = b3 - d * b1
    h, sign, kernel = spectral_parts(residual)
    x = sign + kernel * kron(sp.eye(4), X)
    assert kernel == sp.diag(sp.eye(4), sp.zeros(4))
    assert d.eigenvals() == {1: 2, -1: 2, Q(-3, 5): 4}
    assert d**2 + h**2 == sp.eye(8) and b3 == d * b1 + h * x
    for central in (d, h):
        for axis in (b1, x):
            assert central * axis == axis * central
    check_axes_and_swap(b1, x)
    assert sign**2 == sp.eye(8) - kernel  # Dropping the kernel loses norm.


def test_accumulation_at_zero_precludes_operator_norm_sign_limit():
    # Take a countable direct sum of reflection pairs u_j Z ± v_j X,
    # with t_j=2^-j (j>=1). Every block is injective but inf_j u_j=0.
    t = sp.symbols("t", positive=True)
    u, v = 2 * t / (1 + t**2), (1 - t**2) / (1 + t**2)
    assert sp.cancel(u**2 + v**2) == 1
    lam = 3 * u**2
    assert sp.limit(lam, t, 0) == 0
    # At lambda_j the j-th regularized sign is exactly Z/2, a distance
    # 1/2 from Z for every j, while each fixed block converges as lambda -> 0.
    assert sp.simplify(u / sp.sqrt(u**2 + lam)) == Q(1, 2)
    fixed_lambda = sp.symbols("lambda", positive=True)
    assert sp.limit(u / sp.sqrt(u**2 + fixed_lambda), fixed_lambda, 0) == 1


def test_actual_bell_contraction_and_swap_branch_order():
    # ZZ is complex in these local frames. Compute the output Bell effect by
    # contracting the two equal-output branches, leaving both junk indices.
    zl, xl, zr, xr = Y, Z, X, -Y
    left, right = swap(zl, xl), swap(zr, xr)
    contraction = kron(left[:2, :], right[:2, :]) + kron(left[2:, :], right[2:, :])
    effect = (contraction.H * contraction / 2).expand()
    parity = kron(zl, zr)
    j = kron(-sp.I * zl * xl, -sp.I * zr * xr)
    assert effect == (sp.eye(4) - j) * (sp.eye(4) + parity) / 4
    assert effect**2 == effect and effect.rank() == 1
    assert (contraction.T * contraction / 2).expand() != effect
    plus, minus = (sp.eye(2) + zl) / 2, (sp.eye(2) - zl) / 2
    wrong_order = plus.col_join(minus * xl)
    assert wrong_order.H * wrong_order == 2 * plus != sp.eye(2)


@pytest.mark.parametrize(("m", "winding"), [(3, 1), (6, 3)])
def test_zero_deficit_swap_from_wrapped_odd_window(m, winding):
    # Start at the last Bob label. The next three reflections cross the
    # antiperiodic boundary. Input order here is (Bob, Alice); their local
    # frames differ so treating the physical state as a real Bell vector fails.
    n = 2 * m
    theta = sp.pi * winding / n
    frames = [sp.diag(1, sp.I), sp.Matrix([[0, 1], [1, 0]])]
    raw = []
    signed = []
    for index in range(n - 1, n + 3):
        wraps, label = divmod(index, n)
        frame = frames[label % 2]
        axis = sp.cos(label * theta) * Z + sp.sin(label * theta) * X
        raw.append(frame * axis * frame.H)
        signed.append((-1)**wraps * raw[-1])
    psi = kron(frames[1], frames[0]) * sp.Matrix([1, 0, 0, 1])
    k = 2 * sp.cos(theta)
    a = k**2 - 1

    def deficit(reflections):
        a0, b1, a2, b3 = reflections
        window = a * (kron(a0, b1) + kron(a2, b1) + kron(a2, b3)) - kron(a0, b3)
        return sp.simplify(k**3 - (psi.H * window * psi)[0] / 2)

    assert deficit(signed) == 0 and deficit(raw) > 0
    a0, b1, a2, b3 = signed
    a0, a2 = lift(a0, a2)
    b1, b3 = lift(b1, b3)
    _, zl, ker_m = spectral_parts((a0 + a2) / 2)
    _, xl, ker_n = spectral_parts((a2 - a0) / 2)
    d = (b1 * b3 + b3 * b1) / 2
    _, xr, ker_b = spectral_parts(b3 - d * b1)
    assert ker_m == ker_n == ker_b == sp.zeros(4)
    embed = kron(sp.eye(2), sp.Matrix([1, 0]))
    left, right = swap(zl, xl) * embed, swap(b1, xr) * embed
    branches = [kron(left[4*i:4*i+4, :], right[4*j:4*j+4, :]) * psi
                for i in range(2) for j in range(2)]
    assert (branches[0] - branches[3]).applyfunc(sp.simplify) == sp.zeros(16, 1)
    assert branches[1] == branches[2] == sp.zeros(16, 1)
    assert sp.simplify(branches[0].norm()**2) == 1  # input norm squared is 2


@pytest.mark.parametrize("sector", [1, -1])
def test_full_bell_sector_compression(sector):
    # Compress the original four terms, including off-diagonal couplings.
    # Z parity need not reduce W even though J does. Unnormalized Bell
    # columns suffice for the intertwining W*basis == basis*block.
    a, u, v, d, h = sp.symbols("a u v d h", real=True)
    a0, a2, b3 = u * Z - v * X, u * Z + v * X, d * Z + h * X
    window = a * (kron(a0, Z) + kron(a2, Z) + kron(a2, b3)) - kron(a0, b3)
    basis = sp.Matrix([[1, 0], [0, 1], [0, sector], [-sector, 0]])
    assert kron(Y, Y) * basis == sector * basis
    p, q, r = 2 * a * u, (a - 1) * u, (a + 1) * v
    diagonal = p + q * d - sector * r * h
    off_diagonal = q * h + sector * r * d
    block = sp.Matrix([[diagonal, off_diagonal], [off_diagonal, -diagonal]])
    assert (window * basis - basis * block).expand() == sp.zeros(4, 2)
    squared = p**2 + (q**2 + r**2) * (d**2 + h**2) + 2 * p * (q * d - sector * r * h)
    assert (block**2 - squared * sp.eye(2)).expand() == sp.zeros(2)
    sample = {a: 1, u: Q(3, 5), v: Q(4, 5), d: -Q(5, 13), h: Q(12, 13)}
    assert off_diagonal.subs(sample) == -sector * Q(8, 13)


@pytest.mark.parametrize(("k_endpoint", "last_sign"), [(1, -1), (2, 1)])
def test_separable_endpoint_and_sharp_bad_sector_gap(k_endpoint, last_sign):
    # A scalar strategy with U0=U1=U2=1 and U3=±1. On the lifted space
    # the completed axes are Z,X on both sides and W=b ZZ. Phi- saturates
    # the bad-sector estimate. The actual embedded input is the product |00>.
    k = sp.symbols("k", real=True)
    a = k**2 - 1
    score = a * (2 + last_sign) - last_sign
    gap = k**2 * (k - 1) if k_endpoint == 1 else (2 - k)**2 * (k + 1)
    assert sp.expand(k**3 - score - gap) == 0 and gap.subs(k, k_endpoint) == 0
    phi_minus = sp.Matrix([1, 0, 0, -1])
    assert kron(Y, Y) * phi_minus == phi_minus
    assert score * kron(Z, Z) * phi_minus == score * phi_minus
    one_site = swap(Z, X) * sp.Matrix([1, 0])
    zero, one = one_site[:2, :], one_site[2:, :]
    bell_junk = kron(zero, zero) + kron(one, one)
    assert bell_junk.norm()**2 / 2 == Q(1, 2)


@pytest.mark.parametrize("m", [4, 8, 20])
def test_flagged_windings_exact_score_and_optimal_common_label_rms(m):
    n = 2 * m
    field = sp.QQ.cyclotomic_field(2 * n)
    root = field.unit  # Use the embedding root = exp(i*pi/n).
    powers = [root**j for j in range(2 * n)]

    def cosine(j):
        return (powers[j % (2*n)] + powers[-j % (2*n)]) / 2

    def sine(j):
        return cosine(n//2 - j)

    slow, fast = m//2 - 1, m//2 + 1
    slow_rows = [(cosine(i*slow), sine(i*slow)) for i in range(n)]
    fast_rows = [(cosine(i*fast), sine(i*fast)) for i in range(n)]
    # Coordinates in the orthonormal vectors Z Phi+, X Phi+, separately
    # for each flag. Odd labels give the same vectors by transposition.
    columns = list(zip(*slow_rows)) + list(zip(*fast_rows))
    for i, first in enumerate(columns):
        for j, second in enumerate(columns):
            product = sum(x*y for x, y in zip(first, second))
            assert product == (field(n)/2 if i == j else field.zero)

    def ring_score(rows):
        def correlation(i, shift):
            wraps, j = divmod(i + shift, n)
            return (-1)**wraps * sum(x*y for x, y in zip(rows[i], rows[j]))

        return sum(3*correlation(i, 1) - correlation(i, 3) for i in range(n)) / n

    sqrt_two = 2 * cosine(n//4)
    gap = 4 * sqrt_two * sine(1)**3
    optimum = ring_score(slow_rows)
    assert optimum - ring_score(fast_rows) == gap != field.zero
    ell = m + 1
    assert (slow_rows[ell][0] - fast_rows[ell][0])**2 == 2 * cosine(1)**2
    # Branch-specific relabeling really can defeat the fixed-label witness.
    # This odd multiplier preserves parties and can flip local outputs.
    multiplier = slow * pow(fast, -1, 2*n) % (2*n)
    assert multiplier % 2 == 1
    assert len({i * multiplier % n for i in range(n)}) == n
    for i in range(n):
        wraps, j = divmod(i * multiplier, n)
        assert tuple((-1)**wraps * x for x in fast_rows[j]) == slow_rows[i]

    # The flags are coherent, with amplitudes alpha and gamma. A common
    # isometry preserves the normalized label-column norm and commutes with
    # label projection. Only the slow component can overlap a unit target:
    # Re <target, actual> <= ||slow component|| = alpha by Cauchy-Schwarz.
    # The identity isometry with junk |00> attains equality, also at p=1.
    amplitudes = [(1, 0), (Q(9999, 10001), Q(200, 10001)), (Q(3, 5), Q(4, 5)), (0, 1)]
    for alpha, gamma in amplitudes:
        alpha, gamma = field(alpha), field(gamma)
        p = gamma**2
        assert alpha**2 + p == field.one
        rows = [(alpha*c, alpha*s, gamma*other_c, gamma*other_s)
                for (c, s), (other_c, other_s) in zip(slow_rows, fast_rows)]
        assert all(sum(x*x for x in row) == field.one for row in rows)
        assert optimum - ring_score(rows) == p * gap
        fast_mass = sum(row[2]**2 + row[3]**2 for row in rows) / n
        assert fast_mass == p
        # Averaged target/physical overlaps have only two nonzero entries.
        # Their sum alpha bounds the overlap for any common isometry and junk:
        # each surviving coefficient multiplies an inner product of unit vectors.
        for target_axis, column in enumerate(columns[:2]):
            overlaps = [sum(c*x for c, x in zip(column, actual)) / n for actual in zip(*rows)]
            expected = [field.zero] * 4
            expected[target_axis] = alpha / 2
            assert overlaps == expected
        targets = [(c, s, field.zero, field.zero) for c, s in slow_rows]
        achieved = sum(sum((x-y)**2 for x, y in zip(row, target))
                       for row, target in zip(rows, targets)) / n
        assert achieved == 2 * (1 - alpha)
        assert achieved - p == (1 - alpha)**2
