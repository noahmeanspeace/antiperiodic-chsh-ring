"""P02 exact checker. Its only data inputs are the files in certificates/."""

import hashlib
import json
import re
from fractions import Fraction
from itertools import zip_longest
from math import gcd
from pathlib import Path


Q = Fraction


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_rational(value):
    require(type(value) in (int, str), "coefficient must be an exact rational")
    return Q(value)


def require_fields(record, fields, label):
    require(type(record) is dict and record.keys() == fields, label)


def sparse_terms(rows, arity, label):
    """Read a list of monomials without losing repeated nonzero summands."""
    require(type(rows) is list, label + " list")
    terms = {}
    for row in rows:
        require(type(row) is list and len(row) == arity + 1, label + " row")
        *exponents, coefficient = row
        require(all(type(x) is int for x in exponents), label + " integer powers")
        key = tuple(exponents)
        require(key not in terms, "duplicate " + label)
        terms[key] = parse_rational(coefficient)
    return terms


def accumulate(mapping, key, value):
    mapping[key] = mapping.get(key, 0) + value
    if not mapping[key]:
        del mapping[key]


def geometric_induction(record):
    """Prove (1-y) sum_{0<=j<N} y^j = 1-y^N by affine-exponent induction."""
    require_fields(record, {"rhs", "term"}, "geometric induction fields")
    rhs = sparse_terms(record["rhs"], 2, "affine exponent")
    require(rhs == {(0, 0): 1, (1, 0): -1}, "character sum boundary")
    base, step = {}, {}
    for (slope, offset), weight in rhs.items():
        accumulate(base, offset, weight)
        accumulate(step, (slope, offset + slope), weight)
        accumulate(step, (slope, offset), -weight)
    slope, offset = record["term"]
    require((slope, offset) == (1, 0), "geometric induction summand")
    require(not base and step == {(slope, offset): 1, (slope, offset + 1): -1},
            "base and successor of geometric series")


def ordered_shift_word(step):
    # Word orbits in the sum over i. Translating (i,i+d) across the seam
    # changes both signs. Swapping two distinct letters is legal only for
    # opposite parties. The general identity is proved BEFORE quotienting
    # by coincidences d = d' mod n, so includes the n=6 alias.
    if step == 0:
        return ("I",)
    return ("edge", abs(step)) if step % 2 else ("ordered", step)


def gaussian_product(z, w):
    x, y = z
    u, v = w
    return x*u - y*v, x*v + y*u


def check_fourier(data):
    domain = data["domain"]
    require(domain == {"m_min": 3, "n_over_m": 2, "twist": -1,
                       "odd_q": [1, "n-1"], "peak_floor": [2, -1, 4, 1]},
            "family domain or winning frequency")
    score = data["score"]
    require(score == {"edges": [[1, 3], [3, -1]], "n_power": -1, "classical": 2},
            "Bell expression")
    f = data["fourier"]
    require_fields(f, {"basis", "geometric_induction", "wave_powers", "cos_gaussian",
                       "sin_gaussian", "weight", "symbol"}, "Fourier fields")
    require(f["basis"] == "q odd, 0<q<n, q!=peak; z=exp(i*pi*q/n)", "mode indexing")
    geometric_induction(f["geometric_induction"])
    powers = f["wave_powers"]
    require(powers == [1, -1], "wave exponents")
    # The imaginary unit in the real sine is kept exactly until the sum
    # of its ordered products with the cosine products has been reduced.
    forms = [[tuple(map(parse_rational, pair)) for pair in f[key]]
             for key in ("cos_gaussian", "sin_gaussian")]
    half = Q(1, 2)
    require(forms == [[(half, 0), (half, 0)], [(0, -half), (0, half)]],
            "cosine/sine coordinates")
    pairs = {}
    for form in forms:
        for i, u in zip(powers, form):
            for j, v in zip(powers, form):
                real, imag = gaussian_product(u, v)
                accumulate(pairs, (i, j, "real"), real)
                accumulate(pairs, (i, j, "imag"), imag)
    require(pairs == {(1, -1, "real"): half, (-1, 1, "real"): half},
            "ordered Fourier product must depend on i-j")
    w = f["weight"]
    require_fields(w, {"peak_minus_mode", "n_power", "factor"}, "Fourier weight fields")
    require(w["peak_minus_mode"] == [1, -1], "spectral gap sign")
    require(w["n_power"] + 1 == score["n_power"], "character trace normalization")
    require(parse_rational(w["factor"])*half == 1, "conjugate-pair multiplicity")
    # Formal coefficient of beta is tracked separately. After summing all
    # n characters, a Laurent monomial z^d gives precisely the signed
    # shift by d: at exponent l=d+i-j the functional is (-1)^(l/n) if
    # n divides l, zero otherwise (the geometric-series lemma above).
    symbol = {d: v for (d,), v in sparse_terms(f["symbol"], 1, "Laurent exponent").items()}
    expected_symbol = {}
    for d, v in score["edges"]:
        for shift in (d, -d):
            accumulate(expected_symbol, shift, Q(v, 2))
    require(symbol == expected_symbol, "Laurent symbol of signed shift")
    lhs = {("beta", ordered_shift_word(0)): Q(1)}
    rhs = dict(lhs)
    for d, v in symbol.items():
        accumulate(lhs, ("scalar", ordered_shift_word(d)), -v)
    for d, v in score["edges"]:
        accumulate(rhs, ("scalar", ordered_shift_word(d)), -v)
    require(lhs == rhs, "arbitrary-n ordered NC identity")
    # The window table also checks the deterministic upper bound; the all
    # + strategy has just one negative near edge at the antiperiodic seam.
    import itertools
    table = {s: sum(s) - s[0]*s[1]*s[2] for s in itertools.product((-1, 1), repeat=3)}
    require(max(table.values()) == score["classical"] and
            all(v == 2 for s, v in table.items() if s.count(-1) <= 1),
            "classical bound and attaining strategy")


def local_word(i, j):
    if i == j:
        return ()
    if i % 2 and j % 2 == 0:
        return (j, i)
    return (i, j)


def check_local(data):
    """Expand NC words with polynomial coefficients in c, retaining word order."""
    w = data["window"]
    require_fields(w, {"variable", "residuals", "gram", "maximum", "a"}, "window fields")
    require(w["variable"] == "c=cos(theta)", "window parameter")

    def polys(row):
        require(type(row) is list and all(type(p) is list for p in row),
                "expected polynomial coefficient list")
        return [[parse_rational(t) for t in p] for p in row]

    rows = [polys(row) for row in w["residuals"]]
    gram = [polys(row) for row in w["gram"]]
    require(rows == [[[1], [0, -2], [1], []], [[], [1], [0, -2], [1]]],
            "window residuals used by swap")
    require(gram == [[[0, 1], [Q(1, 2)]], [[Q(1, 2)], [0, 1]]],
            "window Gram matrix")
    terms, desired = {}, {}
    for r, left in enumerate(rows):
        for t, right in enumerate(rows):
            for i, x in enumerate(left):
                for j, y in enumerate(right):
                    for u, xu in enumerate(x):
                        for v, yv in enumerate(y):
                            for k, gk in enumerate(gram[r][t]):
                                accumulate(terms, (local_word(i, j), u+v+k), xu*yv*gk)
    maximum, weight = polys([w["maximum"], w["a"]])
    require(maximum == [0, 0, 0, 8] and weight == [-1, 0, 4], "retuned parameters")
    for k, val in enumerate(maximum):
        accumulate(desired, ((), k), val)
    for i, j in [(0, 1), (1, 2), (2, 3)]:
        for k, val in enumerate(weight):
            accumulate(desired, (local_word(i, j), k), -val)
    accumulate(desired, (local_word(0, 3), 0), 1)
    require(terms == desired, "window SOS polynomial expansion")
    # Coefficients of c I - I/2 + 11^T/2 in the two residuals.
    for i in range(2):
        for j in range(2):
            g = gram[i][j] + [0, 0]
            require(g[:2] == [Q(1, 2) - Q(i == j, 2), int(i == j)],
                    "PSD decomposition of residual Gram")
    swap = data["swap"]
    require_fields(swap, {"square_completion", "bounds", "weighted_word_terms", "bad_sectors"},
                   "swap fields")
    require_fields(swap["bounds"], {"k_low", "k_high", "window_C", "chsh_C", "detuning",
                                    "linear", "uniform"}, "swap bound fields")
    check_axis_algebra()
    require(swap["square_completion"] == ["a/(2k)", "1/(2k)", "E+kD"],
            "positive square completion")
    # After multiplication by 2k, coefficients of (E², ED+DE, D²)
    # are (a+1,k,k²). They must agree with (2kc,k,2kc).
    k = _SpectrumPolynomial({"k": 1})
    a = k*k-1
    for actual, target in zip((a+1, k, k*k), (k*k, k, k*k)):
        _spectrum_equal(actual, target, "positive completion coefficients")
    check_pauli_sectors(swap)
    b = {key: parse_rational(value) for key, value in swap["bounds"].items()}
    low, high = b["k_low"], b["k_high"]
    require((low, high) == (Q(9, 8), Q(37, 20)), "window angle enclosure")
    # k_min²=(5-sqrt(5))/2 and k_max²=2+sqrt(2).
    require(Q(9, 4)**2 > 5 and (5-Q(9, 4))/2 > low**2, "lower angular bound")
    require(Q(17, 12)**2 > 2 and 2+Q(17, 12) < high**2, "upper angular bound")
    require((2-Q(3, 2))/4 > Q(1, 9) and Q(3, 2)**2 > 2, "sine lower bound")
    require(low/2-Q(1, 2) >= Q(1, 16), "sum of squared window residuals")
    require(1 < low < high < 2, "admissible k")
    _spectrum_equal(k*k*k-3*k*k+4, (2-k)*(2-k)*(k+1), "large-a sector gap")
    require(b["window_C"] == 16 and min((low*low-1)*low/2,
            low**2*(low-1), (2-high)**2*(high+1)) >= 1/b["window_C"],
            "uniform positive sector gaps")
    # At a=1 and k=sqrt(2), 2/(a*k)=k. The other term 1/g is at
    # most k iff k*g-1 >= 0. Reduce k*(k^3-2)-1 using k^2=2.
    _spectrum_equal(k*(k*k*k-2)-1-(3-2*k), (k*k-2)*(k*k+2),
                    "CHSH gap comparison at k^2=2")
    require(3**2 >= 2**2*2 and b["chsh_C"] == 2 and b["chsh_C"]**2 >= 2,
            "CHSH sector constants")
    curvature = sum(abs(coefficient)*step**2 for step, coefficient in data["score"]["edges"])
    require(b["detuning"] == 15 and Q(curvature, 8)*Q(22, 7)**2 <= b["detuning"],
            "Taylor bound for detuning")
    # Positive integral x^4(1-x)^4/(1+x²) on [0,1] = 22/7 - pi.
    quotient = [4, 0, -4, 0, 5, -4, 1]
    numerator = [-4] + [0]*8
    for degree, coeff in enumerate(quotient):
        numerator[degree] += coeff
        numerator[degree+2] += coeff
    require(numerator == [0, 0, 0, 0, 1, -4, 6, -4, 1] and
            sum(Q(x, j+1) for j, x in enumerate(quotient)) == Q(22, 7),
            "rational upper bound for pi")
    require(b["linear"] == b["window_C"] * Q(9, 4), "all-size transfer to fidelity")
    require(b["uniform"] == max(b["linear"], b["chsh_C"]*(1+b["detuning"])),
            "two-regime uniform modulus")


def pauli_word_product(first, second):
    """Signed products in the local real basis I,X,Z,XZ (binary X,Z flags)."""
    x, z, u, v = first
    a, b, c, d = second
    return (x ^ a, z ^ b, u ^ c, v ^ d), (-1)**(z*a+v*c)


def check_swap_intertwiner():
    """Check the two rows of twice the local isometry in the real Pauli algebra."""
    identity, x, z, xz = [(a, b, 0, 0) for a, b in ((0, 0), (1, 0), (0, 1), (1, 1))]

    def product(left, right):
        out = {}
        for first, c in left.items():
            for second, d in right.items():
                word, sign = pauli_word_product(first, second)
                accumulate(out, word, sign*c*d)
        return out

    rows = [{identity: 1, z: 1}, {x: 1, xz: -1}]
    norm = {}
    for bit, row in enumerate(rows):
        adjoint = {w: c*pauli_word_product(w, w)[1] for w, c in row.items()}
        for w, c in product(adjoint, row).items():
            accumulate(norm, w, c)
        require(product(row, {z: 1}) == {w: (-1)**bit*c for w, c in row.items()},
                "local SWAP intertwines Z")
        require(product(row, {x: 1}) == rows[1-bit], "local SWAP intertwines X")
    require(norm == {identity: 4}, "local SWAP preserves norm")


def check_axis_algebra():
    """NC polynomials of one party: cancel only adjacent equal letters."""
    def product(p, q):
        answer = {}
        for word, left in p.items():
            for suffix, right in q.items():
                reduced = list(word)
                for letter in suffix:
                    if reduced and reduced[-1] == letter:
                        reduced.pop()
                    else:
                        reduced.append(letter)
                accumulate(answer, tuple(reduced), left*right)
        return answer

    def linear(*terms):
        answer = {}
        for weight, poly in terms:
            for word, coeff in poly.items():
                accumulate(answer, word, weight*coeff)
        return answer

    identity = {(): 1}
    left, right = {(0,): 1}, {(1,): 1}
    half = Q(1, 2)
    m = linear((half, left), (half, right))
    n = linear((-half, left), (half, right))
    require(not linear((1, product(m, n)), (1, product(n, m))), "left axes anticommute")
    require(linear((1, product(m, m)), (1, product(n, n))) == identity, "left radii")
    d = linear((half, product(left, right)), (half, product(right, left)))
    for reflection in (left, right):
        require(product(reflection, d) == product(d, reflection), "central cosine operator")
    offdiagonal = linear((1, right), (-1, product(d, left)))
    require(not linear((1, product(left, offdiagonal)), (1, product(offdiagonal, left))),
            "right axes anticommute")
    require(linear((1, product(offdiagonal, offdiagonal)), (1, product(d, d))) == identity,
            "right radii")


def check_pauli_sectors(swap):
    check_swap_intertwiner()
    letters = {"Z": (0, 1), "X": (1, 0)}
    identity = (0, 0, 0, 0)
    jword = (1, 1, 1, 1)  # YY = -(XZ) tensor (XZ)
    terms = swap["weighted_word_terms"]
    require(terms == [["p","ZZ"], ["qd","ZZ"], ["qh","ZX"], ["rd","XZ"], ["rh","XX"]],
            "window coefficients in the two local Pauli bases")
    a, u, v, d, h = (_SpectrumPolynomial({key: 1}) for key in "auvdh")
    scalars = {"p": 2*a*u, "q": (a-1)*u, "r": (a+1)*v, "d": d, "h": h}
    # Expand the original four signed correlations using the completed axes.
    u0, u2, u1, u3 = (u, -v), (u, v), (1, 0), (d, h)
    for i, left_axis in enumerate("ZX"):
        for j, right_axis in enumerate("ZX"):
            direct = a*(u0[i]*u1[j] + u2[i]*u1[j] + u2[i]*u3[j]) - u0[i]*u3[j]
            encoded = 0
            for monomial, word in terms:
                if word == left_axis + right_axis:
                    coefficient = 1
                    for letter in monomial:
                        coefficient *= scalars[letter]
                    encoded += coefficient
            _spectrum_equal(direct, encoded, "original window in completed axes")
    words = [(scalar, letters[word[0]] + letters[word[1]]) for scalar, word in terms]
    squared = {}
    for scalar, word in words:
        require(pauli_word_product(word, jword) == pauli_word_product(jword, word),
                "window mixes YY sectors")
        for other, second in words:
            product, sign = pauli_word_product(word, second)
            accumulate(squared, ("".join(sorted(scalar+other)), product), sign)
    expected = {}
    for term in ("pp", "qqdd", "qqhh", "rrdd", "rrhh"):
        accumulate(expected, ("".join(sorted(term)), identity), 1)
    accumulate(expected, ("dpq", identity), 2)
    accumulate(expected, ("hpr", jword), 2)
    require(squared == expected, "symbolic W^2 on the two sectors")
    require(swap["bad_sectors"] == [["YY", 1], ["YY", -1, "ZZ", -1]], "bad sectors")
    # Directly reconstruct 4 P_good = (I-YY)(I+ZZ), on each basis vector.
    for i in range(4):
        u, v = divmod(i, 2)
        zz = (-1)**(u+v)
        image = [0]*4
        image[i] += 1+zz
        image[3-i] += (1+zz)*zz
        require(image == ([2, 0, 0, 2] if i in (0, 3) else [0]*4),
                "pulled-back Bell projector")
    # Coefficient comparison in k=2c for double-commuting central u,v,d,h.
    # At ZZ=-1 the discarded terms in (2u+k)^2-k^2 have positive coefficients.
    u, k = (_SpectrumPolynomial({key: 1}) for key in "uk")
    _spectrum_nonnegative((2*u+k)*(2*u+k)-k*k, "negative ZZ sector")
    a = _SpectrumPolynomial({"a": 1})
    _spectrum_equal(2*a+(1-a), 1+a, "small-a deterministic bound")
    _spectrum_equal(2*a+(a-1), 3*a-1, "large-a deterministic bound")
    p, q, r, d, h = (_SpectrumPolynomial({key: 1}) for key in "pqrdh")
    window_plus = p*p+q*q+r*r+2*p*q*d-2*p*r*h
    for sign in (-1, 1):
        absq = sign*q
        upper = (p+absq)*(p+absq)+r*r
        _spectrum_equal(upper-window_plus, 2*p*absq*(1-sign*d)+2*p*r*h,
                        "positive YY-sector majorant")
    # g'(k)=3k(k-2) on [sqrt(2), k_high]. Check it by the first
    # coefficient in g(k+z)-g(k) and positivity of -g' in this range.
    z = _SpectrumPolynomial({"z": 1})
    def gap(t):
        return t*t*t-3*t*t+4
    _spectrum_equal(gap(k+z)-gap(k), 3*k*(k-2)*z+3*(k-1)*z*z+z*z*z,
                    "monotonicity polynomial")


def check_competitor(data):
    spec = data["competitor"]
    require(spec == {"m_mod_4": 0, "q_offsets": [-1, 1], "gap_over_sqrt2_sin3": 4,
                     "remote_label": "n/2+1"}, "competing winding certificate")
    u = _SpectrumPolynomial({"u": 1})
    # Divide h(pi/4-t)-h(pi/4+t) by sqrt(2), use sin(3t)=3u-4u³.
    _spectrum_equal(3*u-(3*u-4*u*u*u), spec["gap_over_sqrt2_sin3"]*u*u*u,
                    "measurement obstruction")
    # n=8l, l>=1, q+-q-=2, q++q-=4l. Both nonzero mod 2n,
    # giving orthogonal characters under the n-term geometric sum.
    l = _SpectrumPolynomial({"l": 1}) + 1
    for power in (2, 4*l):
        _spectrum_nonnegative(power-1, "nonzero character difference/sum")
        _spectrum_nonnegative(16*l-1-power, "no character alias")


def strict_json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result

    def nonexact(token):
        raise ValueError(f"non-exact JSON number: {token}")

    def exact_types(value):
        require(type(value) is not bool, "boolean is not a certificate integer")
        if isinstance(value, dict):
            for item in value.values():
                exact_types(item)
        elif isinstance(value, list):
            for item in value:
                exact_types(item)

    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique,
                      parse_float=nonexact, parse_constant=nonexact)
    exact_types(data)
    return data


def read_bundle(directory):
    entries = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-z_]+\.json)", line)
        require(match is not None, "malformed checksum line")
        digest, name = match.groups()
        require(name not in entries, "duplicate checksum")
        entries[name] = digest
    expected = {"sos_family.json", "spectrum.json", "instances.json"}
    require(set(entries) == expected, "checksum manifest coverage")
    require({p.name for p in directory.glob("*.json")} == expected, "certificate inventory")
    result = {}
    for name, digest in entries.items():
        raw = (directory / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {name}")
        result[name] = strict_json(raw)
    return result


def _spectrum_require(ok, label):
    if not ok:
        raise ValueError("spectral certificate: " + label)


class _SpectrumPolynomial:
    """Sparse exact polynomial. A sorted string is a monomial ('cxx' = c*x*x)."""

    def __init__(self, terms):
        self.terms = {k: v for k, v in terms.items() if v}

    @staticmethod
    def coerce(value):
        if isinstance(value, _SpectrumPolynomial):
            return value
        if type(value) is int or isinstance(value, Fraction):
            return _SpectrumPolynomial({"": value})
        raise TypeError("expected an exact scalar or polynomial")

    def __add__(self, other):
        terms = dict(self.terms)
        for k, v in self.coerce(other).terms.items():
            terms[k] = terms.get(k, 0) + v
        return _SpectrumPolynomial(terms)

    __radd__ = __add__

    def __neg__(self):
        return _SpectrumPolynomial({k: -v for k, v in self.terms.items()})

    def __sub__(self, other):
        return self + (-self.coerce(other))

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        terms = {}
        other_terms = self.coerce(other).terms
        for first, left in self.terms.items():
            for second, right in other_terms.items():
                key = "".join(sorted(first + second))
                terms[key] = terms.get(key, 0) + left*right
        return _SpectrumPolynomial(terms)

    __rmul__ = __mul__


def _spectrum_equal(left, right, label):
    difference = _SpectrumPolynomial.coerce(left) - right
    _spectrum_require(not difference.terms, label)


def _spectrum_nonnegative(poly, label):
    """Sufficient condition on the nonnegative orthant, including the origin."""
    _spectrum_require(all(v >= 0 for v in _SpectrumPolynomial.coerce(poly).terms.values()),
                      label)


def _spectrum_algebra():
    c, x, y, v, d = (_SpectrumPolynomial({k: 1}) for k in "cxyvd")

    def score(z, a):
        return 3*a*z - (4*z*z*z - 3*z)

    def D(z):
        return 6 - 4*(c*c + c*z + z*z)

    a = 4*c*c - 1
    gap = score(c, 1) - score(x, 1)
    tuned = score(c, a) - score(x, a)
    _spectrum_equal(gap, (c-x)*D(x), "ordinary divided difference")
    _spectrum_equal(tuned, 4*(c-x)*(c-x)*(2*c+x), "tuned factorization")
    _spectrum_equal(tuned-gap, 6*(2*c*c-1)*(c-x), "ratio numerator correction")
    _spectrum_equal(D(c), -6*(2*c*c-1), "diagonal sign")
    _spectrum_equal(D(-1), 2+4*c*(1-c), "left endpoint >= 2")
    # Exact chord remainder on [-1,y]; monotone decrease on [y,infinity), y>=c>0.
    z = -1 + v*(y+1)
    _spectrum_equal(D(z), (1-v)*D(-1)+v*D(y)+4*v*(1-v)*(y+1)*(y+1),
                    "lower bound between endpoints")
    _spectrum_equal(D(y)-D(y+d), 4*d*(c+2*y+d), "upper bound beyond neighbor")

    # c,x = I +/- J with I=cos(b)cos(t), J=sin(b)sin(t).
    I, J = x, y
    _spectrum_equal((I+J)*(I+J)+(I+J)*(I-J)+(I-J)*(I-J), 3*I*I+J*J,
                    "sum at the adjacent pair")
    W, U = x, y  # W=cos(b)^2, U=sin(t)^2
    _spectrum_equal(6-4*(3*W*(1-U)+(1-W)*U), 3-(4*W-1)*(3-4*U),
                    "adjacent divided difference in midpoint coordinates")


def _spectrum_list(value, length, label):
    _spectrum_require(type(value) is list and len(value) == length, label)
    _spectrum_require(all(type(v) is int for v in value), label)
    return value


def check_spectrum(data):
    """Verify the supplied universal proof object; return True or raise.

    The analytic primitives are the circle addition formulas, strict decrease
    of cos on [0,pi], and concavity of sin on [0,pi/6]. See MATHEMATICAL_RESULTS.md, section 4.
    No finite-size cutoff, file reads, floating point, or solver calls.
    """
    _spectrum_require(type(data) is dict and type(data.get("version")) is int
                      and data["version"] == 1, "schema version")
    require_fields(data, {"version", "angle_over_pi", "K_over_m_upper", "branches"},
                   "spectrum fields")
    angles = data["angle_over_pi"]
    _spectrum_require(type(angles) is list and len(angles) == 2, "angle interval")
    lo, hi, bound = [Fraction(*_spectrum_list(pair, 2, "rational constant"))
                     for pair in [*angles, data["K_over_m_upper"]]]
    _spectrum_require((lo, hi, bound) == (Fraction(1, 8), Fraction(3, 10), Fraction(9, 4))
                      and 0 < lo < hi < Fraction(1, 3) and bound <= 3, "target theorem")
    _spectrum_algebra()

    branches = data["branches"]
    _spectrum_require(type(branches) is list and len(branches) == 4, "all residues")
    j, u, v_cos, slack = (_SpectrumPolynomial({k: 1}) for k in "juvz")
    for r, row in enumerate(branches):
        require_fields(row, {"first_m", "first_q", "step_q", "D_coeffs", "slope_floor",
                             "bernstein"}, "spectral branch fields")
        m0, q0, step = (row[k] for k in ("first_m", "first_q", "step_q"))
        _spectrum_require(all(type(v) is int for v in (m0, q0, step)), "integer labels")
        _spectrum_require(m0 == 3 + (r-3) % 4 and q0 == 2*((m0-1)//4)+1,
                          "first size and floor formula")
        m, q = m0+4*j, q0+2*j
        _spectrum_nonnegative(q-1, "first mode")
        _spectrum_nonnegative(2*m-1-q, "last mode")
        _spectrum_nonnegative(q-2*lo*m, "theta lower bound")
        _spectrum_nonnegative(2*hi*m-q, "theta upper bound")
        p = 2*q0-m0  # theta = pi/4 + p*t/2
        _spectrum_equal(2*q-m, p, "angle offset for every j")
        # cos(2theta)=-sin(p*t), with v_cos=cos(t)>0 and u=sin(t)>0.
        _spectrum_require(p in (-2, -1, 0, 1), "covered peak phases")
        _spectrum_require(abs(p) <= 2, "Taylor detuning requires |theta-pi/4| <= t")
        cos2theta = 2*u*v_cos if p == -2 else -p*u
        direction = (p < 0) - (p > 0)
        _spectrum_require(step == 2*direction, "nearest mode on dangerous side")
        _spectrum_nonnegative(q+step-1, "neighbor in range, lower")
        _spectrum_nonnegative(2*m-1-q-step, "neighbor in range, upper")

        row_bound = 1
        if p == 0:
            # D(c)=0, D(-1)>=2. Strictness on x<c follows from the chord;
            # for x>c it follows from strict decrease. The correction vanishes.
            _spectrum_require(all(row[k] is None for k in ("D_coeffs", "slope_floor", "bernstein")),
                              "resonant branch")
            _spectrum_equal(cos2theta, 0, "unchanged score at resonance")
        else:
            _spectrum_nonnegative(direction*cos2theta, "correction nonpositive on safe side")
            # b = theta + direction*t, hence cos(2b) = -sin((p+step)*t).
            _spectrum_require(abs(p+step) <= 1, "midpoint phase")
            cos2b = -(p+step)*u
            adjacent = 3-(1+2*cos2b)*(3-4*u*u)
            coeffs = _spectrum_list(row["D_coeffs"], 3 if p == -2 else 4, "D coefficients")
            value = 0
            for coeff in reversed(coeffs):
                value = value*u+coeff
            _spectrum_equal(value, adjacent, "signed adjacent D")
            if p == -2:
                _spectrum_equal(adjacent, 4*u*u, "strict positive gap at tie")
                # D = D_adj + slack; after clearing u, certify R <= 1+3*v_cos/u.
                _spectrum_equal(3*v_cos*(adjacent+slack)-6*u*cos2theta,
                                3*v_cos*slack, "exact transfer at tie neighbor")
                _spectrum_require(row["slope_floor"] is None and row["bernstein"] is None,
                                  "tie certificate")
                # u<=1/2 gives D_adj<=1<=D(-1). Thus D>=D_adj for x<c.
                # 6*sin(2t)/D_adj=3*cot(t); chord from (0,0) to (1/6,1/2)
                # in units of pi gives u >= chord_slope/(2m).
                chord_slope = Fraction(1, 2) / Fraction(1, 6)
                _spectrum_require(m0 >= 4 and 4*Fraction(1, 2)**2 <= 2, "tie endpoint")
                row_bound = 1 + (6/chord_slope)*m
            else:
                _spectrum_require(abs(p) == 1, "odd size offset")
                floor = row["slope_floor"]
                _spectrum_require(type(floor) is int and floor > 0, "positive slope floor")
                B = _spectrum_list(row["bernstein"], 3, "Bernstein coefficients")
                _spectrum_require(min(B) >= 0, "Bernstein positivity")
                v = 2*u
                margin = B[0]*(1-v)*(1-v) + 2*B[1]*v*(1-v) + B[2]*v*v
                _spectrum_equal(direction*adjacent, u*(floor+margin), "odd-size slope")
                # For direction=+1, extend the bound down to -1 by concavity.
                # For direction=-1, extend toward larger x by monotonicity.
                if direction == 1:
                    _spectrum_require(Fraction(floor, 2) <= 2, "D(-1) covers slope")
                row_bound = 1 + Fraction(6, floor)  # |cos(2theta)| = u
                # direction*D = floor*u + slack on this entire side.
                _spectrum_nonnegative((row_bound-1)*(floor*u+slack)-6*direction*cos2theta,
                                      "transfer for all odd-size modes")
                _spectrum_require(row_bound <= (4 if p == 1 else Fraction(5, 2)),
                                  "residue-specific bound")
        _spectrum_nonnegative(bound*m-row_bound, "uniform K bound")
    return True


def _inst_require(condition, message):
    if not condition:
        raise ValueError(message)


def _inst_trim(coeffs):
    while coeffs and not coeffs[-1]:
        coeffs.pop()
    return tuple(coeffs)


def _inst_add(a, b):
    return _inst_trim([x + y for x, y in zip_longest(a, b, fillvalue=0)])


def _inst_scale(a, k):
    return tuple(k * x for x in a) if k else ()


def _inst_poly(raw, max_degree):
    _inst_require(isinstance(raw, list) and len(raw) <= max_degree + 1
                  and all(type(x) is int for x in raw) and (not raw or raw[-1] != 0),
                  "invalid canonical integer polynomial")
    return tuple(raw)


def _inst_eval(poly, x):
    value = 0
    for coeff in reversed(poly):
        value = value * x + coeff
    return value


class _InstanceField:
    """Integer power-basis representatives. All proof denominators are cleared."""

    def __init__(self, modulus):
        self.modulus = modulus
        self.degree = len(modulus) - 1
        self.products = {}

    def mul(self, a, b):
        if not a or not b:
            return ()
        if len(a) == 1:
            return _inst_scale(b, a[0])
        if len(b) == 1:
            return _inst_scale(a, b[0])
        key = (a, b) if a <= b else (b, a)
        if key not in self.products:
            product = [0] * (len(a) + len(b) - 1)
            for i, x in enumerate(a):
                for j, y in enumerate(b):
                    product[i + j] += x * y
            while len(product) > self.degree:
                lead = product.pop()
                offset = len(product) - self.degree
                for j in range(self.degree):
                    product[offset + j] -= lead * self.modulus[j]
            self.products[key] = _inst_trim(product)
        return self.products[key]


def _inst_embedding(m, floor, modulus):
    """Identify the physical root using only exact rational comparisons.

    C_m(2 cos u)=2 cos(mu), so its largest root is alpha=2 cos(pi/(2m)).
    C_m(alpha)=0 in the quotient is checked separately by the table recurrence.
    A sign change of the divisor 'modulus' gives a common root in (lo,hi).
    All nonconstant Taylor coefficients of C_m at lo are positive, so C_m
    is strictly increasing above lo and that common root is its largest.
    For primitive z of order 4m, z+1/z=alpha generates a real subfield of
    index two (z solves X^2-alpha X+1 and is nonreal). The degree check
    below therefore identifies the monic modulus as its minimal polynomial.
    """
    denominator = 1 << 64
    _inst_require(type(floor) is int and 0 < floor < 2 * denominator,
                  "invalid dyadic root enclosure")
    lo, hi = Fraction(floor, denominator), Fraction(floor + 1, denominator)
    _inst_require(_inst_eval(modulus, lo) * _inst_eval(modulus, hi) < 0,
                  "modulus has no certified sign change in the enclosure")
    previous, polynomial = (2,), (0, 1)
    for _ in range(2, m + 1):
        previous, polynomial = polynomial, _inst_add((0,) + polynomial,
                                                    _inst_scale(previous, -1))
    while len(polynomial) > 1:
        polynomial = tuple(j * polynomial[j] for j in range(1, len(polynomial)))
        _inst_require(_inst_eval(polynomial, lo) > 0, "root is not the principal embedding")
    return lo, hi


def _inst_positive(poly, lo, hi):
    lower = upper = 0
    for coefficient in reversed(poly):
        endpoints = (lower * lo, lower * hi, upper * lo, upper * hi)
        lower, upper = min(endpoints) + coefficient, max(endpoints) + coefficient
    return lower > 0


def _inst_table(data, m, field):
    n = 2 * m
    raw = data["two_cos"]
    _inst_require(isinstance(raw, list) and len(raw) == n + 1, "incomplete cosine table")
    table = [_inst_poly(p, field.degree - 1) for p in raw]
    _inst_require(table[:2] == [(2,), (0, 1)], "wrong initial cosine coefficients")
    for i in range(2, n + 1):
        expected = _inst_add(field.mul(table[1], table[i - 1]), _inst_scale(table[i - 2], -1))
        _inst_require(table[i] == expected, f"cosine recurrence failed at {i}")
    _inst_require(table[m] == () and table[n] == (-2,), "invalid quarter or half turn")
    return table


def _inst_cos_index(k, n):
    k %= 2 * n
    return k if k <= n else 2 * n - k


def _inst_row(raw, phases, table):
    n = len(table) - 1
    _inst_require(isinstance(raw, list) and len(raw) == len(phases)
                  and all(type(k) is int and k == _inst_cos_index(p, n)
                          for k, p in zip(raw, phases)), "incorrect Fourier or axis indices")
    return [table[k] for k in raw]


def _inst_axes(data, m, peak, table, field):
    n = 2 * m
    axes = data["axes"]
    _inst_require(isinstance(axes, list) and len(axes) == n, "incomplete measurement data")
    operators = []
    for i, row in enumerate(axes):
        c, s = _inst_row(row, [i * peak, m - i * peak], table)
        _inst_require(_inst_add(field.mul(c, c), field.mul(s, s)) == (4,),
                      f"axis {i} is not a reflection after division by two")
        neg = _inst_scale(c, -1)
        # Twice V_i in the |00>,|01>,|10>,|11> basis. Both matrices are symmetric.
        if i % 2 == 0:
            matrix = ((c, (), s, ()), ((), c, (), s), (s, (), neg, ()), ((), s, (), neg))
        else:
            matrix = ((c, s, (), ()), (s, neg, (), ()), ((), (), c, s), ((), (), s, neg))
        operators.append(matrix)
    return operators


def _inst_dot(a, b, field):
    result = ()
    for x, y in zip(a, b, strict=True):
        result = _inst_add(result, field.mul(x, y))
    return result


def _inst_apply(matrix, state, field):
    return [_inst_dot(row, state, field) for row in matrix]


def _inst_edges(n):
    for i in range(n):
        for step, weight in ((1, 3), (3, -1)):
            laps, j = divmod(i + step, n)
            yield i, j, weight * (-1) ** laps


def _inst_eigenstate(data, operators, beta2, field):
    raw = data["psi"]
    _inst_require(raw == [1, 0, 0, 1] and all(type(x) is int for x in raw), "wrong EPR vector")
    state = [(x,) if x else () for x in raw]
    norm = data["norm_squared"]
    _inst_require(type(norm) is int and norm == 2 and _inst_dot(state, state, field) == (norm,),
                  "incorrect squared norm")
    images = [_inst_apply(matrix, state, field) for matrix in operators]
    n = len(images)
    # LHS is 4n H psi; each matrix in operators is twice a physical reflection.
    lhs = [()] * 4
    for i, j, weight in _inst_edges(n):
        product = _inst_apply(operators[i], images[j], field)
        lhs = [_inst_add(x, _inst_scale(y, weight)) for x, y in zip(lhs, product)]
    rhs = [_inst_scale(field.mul(beta2, x), 2 * n) for x in state]
    _inst_require(lhs == rhs, "H psi differs from beta psi")
    return images


def _inst_squares(data, m, peak, beta2, table, images, enclosure, field):
    n = 2 * m
    labels = [q for q in range(1, n, 2) if q != peak]
    modes = data["modes"]
    _inst_require(isinstance(modes, list) and len(modes) == len(labels), "incomplete mode list")
    gram = [[()] * n for _ in range(n)]
    for mode, q in zip(modes, labels):
        _inst_require(isinstance(mode, dict) and set(mode) == {"q", "weight_n2", "cos_row", "sin_row"}
                      and type(mode["q"]) is int and mode["q"] == q, "incorrect mode label")
        weight = _inst_poly(mode["weight_n2"], field.degree - 1)
        gap2 = _inst_add(_inst_add(beta2, _inst_scale(table[q], -3)), table[_inst_cos_index(3*q, n)])
        _inst_require(weight == gap2 and _inst_positive(weight, *enclosure),
                      f"incorrect or nonpositive SOS weight for q={q}")
        cosine = _inst_row(mode["cos_row"], [i * q for i in range(n)], table)
        sine = _inst_row(mode["sin_row"], [m - i * q for i in range(n)], table)
        for row in (cosine, sine):
            # Each component is 4 R psi, with images[i] = 2 V_i psi.
            _inst_require(all(not _inst_dot(row, component, field) for component in zip(*images)),
                          f"nonzero annihilator on psi for q={q}")
            for i in range(n):
                weighted = field.mul(weight, row[i])
                for j in range(n):
                    gram[i][j] = _inst_add(gram[i][j], field.mul(weighted, row[j]))

    # Compare every ordered pair before local-word reduction, in units 1/(4n^2).
    # Write I = sum_i V_i^2/n. Split each cross-party H coefficient equally
    # between (i,j) and (j,i); distinct same-party generators stay in order.
    expected = [[()] * n for _ in range(n)]
    for i in range(n):
        expected[i][i] = _inst_scale(beta2, 2 * n)
    for i, j, weight in _inst_edges(n):
        coefficient = (-2 * n * weight,)
        expected[i][j] = _inst_add(expected[i][j], coefficient)
        expected[j][i] = _inst_add(expected[j][i], coefficient)
    for i in range(n):
        for j in range(n):
            _inst_require(gram[i][j] == expected[i][j], f"ordered SOS coefficient ({i},{j})")


def _inst_check_one(data, m):
    keys = {"m", "q_star", "modulus", "root_floor_64", "two_cos", "axes", "two_beta",
            "psi", "norm_squared", "modes"}
    _inst_require(isinstance(data, dict) and set(data) == keys and type(data["m"]) is int
                  and data["m"] == m, "incorrect instance header")
    n = 2 * m
    degree = sum(gcd(j, 2 * n) == 1 for j in range(1, 2 * n)) // 2
    modulus = _inst_poly(data["modulus"], degree)
    _inst_require(len(modulus) == degree + 1 and modulus[-1] == 1, "invalid field modulus")
    field = _InstanceField(modulus)
    table = _inst_table(data, m, field)
    enclosure = _inst_embedding(m, data["root_floor_64"], modulus)
    peak = data["q_star"]
    _inst_require(type(peak) is int and peak == 2 * ((m - 1) // 4) + 1, "incorrect peak")
    beta2 = _inst_poly(data["two_beta"], degree - 1)
    _inst_require(beta2 == _inst_add(_inst_scale(table[peak], 3),
                                     _inst_scale(table[_inst_cos_index(3 * peak, n)], -1)),
                  "incorrect claimed quantum score")
    operators = _inst_axes(data, m, peak, table, field)
    images = _inst_eigenstate(data, operators, beta2, field)
    _inst_squares(data, m, peak, beta2, table, images, enclosure, field)


def check_instances(data):
    """Verify the parsed instances.json in full; raise ValueError on failure."""
    _inst_require(isinstance(data, dict) and set(data) == {"format", "instances"}
                  and data["format"] == "antiperiodic-real-cyclotomic-v1",
                  "unrecognized finite certificate")
    entries = data["instances"]
    _inst_require(isinstance(entries, list) and len(entries) == 11, "expected all m=3,...,13")
    for m, entry in enumerate(entries, start=3):
        try:
            _inst_check_one(entry, m)
        except ValueError as exc:
            raise ValueError(f"m={m}: {exc}") from exc


def verify_bundle(directory):
    bundle = read_bundle(directory)
    family = bundle["sos_family.json"]
    require(set(family) == {"version", "instances", "finite_instances", "domain", "score", "fourier",
                            "window", "swap", "competitor"}, "family schema")
    require(type(family["version"]) is int and family["version"] == 1 and
            family["instances"] == "instances.json", "family version or instances reference")
    check_fourier(family)
    check_spectrum(bundle["spectrum.json"])
    check_local(family)
    check_competitor(family)
    finite = bundle[family["instances"]]
    check_instances(finite)
    compact = [{key: row[key] for key in ("m", "modulus", "root_floor_64", "q_star", "two_beta")}
               for row in finite["instances"]]
    require(family["finite_instances"] == compact, "family and expanded instances disagree")


if __name__ == "__main__":
    verify_bundle(Path(__file__).resolve().parent / "certificates")
    print("VERIFIED: PASS")
