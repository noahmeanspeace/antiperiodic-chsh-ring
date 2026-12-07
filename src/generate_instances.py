"""Generate the m=3,...,13 certificates for the antiperiodic Bell ring.

In each instance t=2*cos(pi/n), n=2*m. Field elements are integral
coefficient lists in ascending powers of t. The empty list represents zero.
two_cos[k] encodes 2*cos(k*pi/n). Site axes and both Fourier rows index
this shared table. Their physical coefficients are half the table values.
The physical beta and SOS weights are two_beta/2 and weight_n2/n**2.
"""

from flint import arb, ctx, fmpq, fmpz_poly


def make_instance(m):
    n = 2 * m
    modulus = fmpz_poly.cos_minpoly(2 * n)
    # FLINT can form 2*T_k(t/2) directly by rescaling its integer coefficients.
    table = []
    for k in range(n + 1):
        coefficients = []
        for j, value in enumerate(fmpz_poly.chebyshev_t(k).coeffs()):
            coefficient, remainder = divmod(2 * int(value), 1 << j)
            if remainder:
                raise ArithmeticError("scaled Chebyshev coefficient is not integral")
            coefficients.append(coefficient)
        table.append(fmpz_poly(coefficients) % modulus)

    def index(k):
        return min(k % (2 * n), (-k) % (2 * n))

    def twice_score(q):
        return 3 * table[index(q)] - table[index(3 * q)]

    def coeffs(polynomial):
        return [int(c) for c in polynomial.coeffs()]

    with ctx.workprec(160):
        root = 2 * arb.cos_pi_fmpq(fmpq(1, n))
        floor = (root * (1 << 64)).floor().unique_fmpz()
        if floor is None:
            raise ArithmeticError("ambiguous dyadic enclosure")

    q_star = 2 * ((m - 1) // 4) + 1
    beta2 = twice_score(q_star)
    modes = [
        {
            "q": q,
            "weight_n2": coeffs(beta2 - twice_score(q)),
            "cos_row": [index(i * q) for i in range(n)],
            "sin_row": [index(m - i * q) for i in range(n)],
        }
        for q in range(1, n, 2) if q != q_star
    ]
    return {
        "m": m,
        "modulus": coeffs(modulus),
        "root_floor_64": int(floor),
        "two_cos": [coeffs(p) for p in table],
        "q_star": q_star,
        "two_beta": coeffs(beta2),
        "axes": [[index(i * q_star), index(m - i * q_star)] for i in range(n)],
        "psi": [1, 0, 0, 1],
        "norm_squared": 2,
        "modes": modes,
    }
