"""Build the symbolic Fourier/NC certificate using exact SymPy coefficients."""

import sympy as sp


def coefficients(expr, symbol):
    poly = sp.Poly(sp.expand(expr), symbol)
    if poly.is_zero:
        return []
    return [str(poly.nth(k)) for k in range(poly.degree() + 1)]


def nc_window_check(c, rows, gram):
    """Reduce ordered quadratic words using only involution and cross-party swaps."""
    words = {}
    for row, left in enumerate(rows):
        for col, right in enumerate(rows):
            for i, x in enumerate(left):
                for j, y in enumerate(right):
                    word = () if i == j else (i, j)
                    if i % 2 and not j % 2:
                        word = (j, i)
                    words[word] = words.get(word, 0) + gram[row, col] * x * y
    a = 4*c**2 - 1
    expected = {(): 8*c**3, (0, 1): -a, (2, 1): -a, (2, 3): -a, (0, 3): 1}
    if any(sp.expand(words.get(w, 0) - expected.get(w, 0)) != 0
           for w in words.keys() | expected.keys()):
        raise ArithmeticError("weighted window NC expansion")


def nc_ring_check(edges, harmonic, z):
    """Check symbolic n=2m coefficients of translation sums in the NC quotient.

    Sum_i V_i V_(i+d) and its reversal agree for odd d only. Coalescence
    of shifts for small n preserves every formal identity verified here.
    """
    m = sp.Symbol("m", integer=True, positive=True)
    n = 2*m
    beta = sp.Symbol("beta", real=True)
    unit = sp.Symbol("I", commutative=False)

    def word_sum(d):
        if d == 0:
            return n*unit
        index = abs(d) if d % 2 else d
        return sp.Symbol(f"ordered_shift_sum({index})", commutative=False)

    # Pair cosine and sine squares before applying the signed character trace.
    exponent_pairs = {}
    for coeffs in [(sp.S.Half, sp.S.Half), (1/(2*sp.I), -1/(2*sp.I))]:
        for u, x in zip([1, -1], coeffs):
            for v, y in zip([1, -1], coeffs):
                exponent_pairs[u, v] = exponent_pairs.get((u, v), 0) + x*y
    if any(sp.expand(v - (sp.S.Half if u == -w else 0)) != 0
           for (u, w), v in exponent_pairs.items()):
        raise ArithmeticError("Fourier order or complex phase")
    shifts = {0} | {sign*d for d, _ in edges for sign in [-1, 1]}
    recovered = sum((beta-harmonic).expand().coeff(z, d)*word_sum(d) for d in shifts)/n
    target = beta*unit - sum(w*word_sum(d) for d, w in edges)/n
    if sp.expand(recovered - target) != 0:
        raise ArithmeticError("general m ordered NC coefficient")


def build():
    c, z = sp.symbols("c z", nonzero=True)
    edges = [(1, 3), (3, -1)]
    harmonic = sp.expand(sum(w * (z**d + z**(-d)) / 2 for d, w in edges))
    nc_ring_check(edges, harmonic, z)
    stencil = [[d, str(harmonic.coeff(z, d))] for d in [-3, -1, 1, 3]]
    rows = [[1, -2*c, 1, 0], [0, 1, -2*c, 1]]
    gram = sp.Matrix([[c, sp.Rational(1, 2)], [sp.Rational(1, 2), c]])
    nc_window_check(c, rows, gram)
    return {
        "version": 1,
        "instances": "instances.json",
        "domain": {"m_min": 3, "n_over_m": 2, "twist": -1, "odd_q": [1, "n-1"],
                   "peak_floor": [2, -1, 4, 1]},
        "score": {"edges": edges, "n_power": -1, "classical": 2},
        "fourier": {
            "symbol": stencil,
            "basis": "q odd, 0<q<n, q!=peak; z=exp(i*pi*q/n)",
            "wave_powers": [1, -1],
            "cos_gaussian": [["1/2", "0"], ["1/2", "0"]],
            "sin_gaussian": [["0", "-1/2"], ["0", "1/2"]],
            "weight": {"factor": 2, "n_power": -2, "peak_minus_mode": [1, -1]},
            "geometric_induction": {"term": [1, 0], "rhs": [[0, 0, 1], [1, 0, -1]]},
        },
        "window": {
            "variable": "c=cos(theta)",
            "a": coefficients(4*c**2-1, c), "maximum": coefficients(8*c**3, c),
            "residuals": [[coefficients(x, c) for x in row] for row in rows],
            "gram": [[coefficients(gram[i, j], c) for j in range(2)] for i in range(2)],
        },
        "swap": {
            "weighted_word_terms": [["p","ZZ"], ["qd","ZZ"], ["qh","ZX"],
                                    ["rd","XZ"], ["rh","XX"]],
            "bad_sectors": [["YY", 1], ["YY", -1, "ZZ", -1]],
            "square_completion": ["a/(2k)", "1/(2k)", "E+kD"],
            "bounds": {"k_low": "9/8", "k_high": "37/20", "window_C": 16,
                       "chsh_C": 2, "detuning": 15, "linear": 36, "uniform": 36}
        },
        "competitor": {"m_mod_4": 0, "q_offsets": [-1, 1], "gap_over_sqrt2_sin3": 4,
                       "remote_label": "n/2+1"},
    }
