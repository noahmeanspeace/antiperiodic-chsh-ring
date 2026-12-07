"""Check the universal proof, sign conventions, degenerate swaps and failure exits."""

import hashlib
import itertools
import json
import shutil
import subprocess
import sys
from fractions import Fraction as Q
from pathlib import Path

import pytest

import verify


ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "certificates"


def load(name):
    return verify.strict_json((CERT / name).read_bytes())


@pytest.mark.parametrize("checker,path,value", [
    ("check_fourier", ("domain", "twist"), 1),
    ("check_fourier", ("domain", "peak_floor", 1), 1),
    ("check_fourier", ("fourier", "weight", "factor"), 1),
    ("check_fourier", ("fourier", "weight", "n_power"), -1),
    ("check_fourier", ("fourier", "symbol", 0, 1), "1/2"),
    ("check_fourier", ("fourier", "sin_gaussian", 1, 1), "-1/2"),
    ("check_fourier", ("fourier", "geometric_induction", "term", 1), 1),
    ("check_local", ("window", "residuals", 0, 1, 1), "2"),
    ("check_local", ("window", "gram", 1, 0, 0), "-1/2"),
    ("check_local", ("swap", "bounds", "window_C"), 15),
    ("check_local", ("swap", "bounds", "linear"), 35),
    ("check_local", ("swap", "bad_sectors", 0, 1), -1),
    ("check_competitor", ("competitor", "gap_over_sqrt2_sin3"), 2),
])
def test_mutated_universal_proof(checker, path, value):
    data = load("sos_family.json")
    node = data
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError):
        getattr(verify, checker)(data)


@pytest.mark.parametrize("index,field", [(0, "step_q"), (1, "bernstein"),
                                         (2, "slope_floor"), (3, "D_coeffs")])
def test_every_spectral_residue(index, field):
    data = load("spectrum.json")
    verify.check_spectrum(data)
    row = data["branches"][index]
    if isinstance(row[field], list):
        row[field][0] += 1
    else:
        row[field] = 17
    with pytest.raises(ValueError):
        verify.check_spectrum(data)


def test_same_side_order_and_cross_side_commutation():
    assert verify.local_word(0, 2) != verify.local_word(2, 0)
    assert verify.local_word(0, 3) == verify.local_word(3, 0)
    assert verify.ordered_shift_word(2) != verify.ordered_shift_word(-2)
    assert verify.ordered_shift_word(3) == verify.ordered_shift_word(-3)


def kron(a, b):
    return [[a[i//2][j//2]*b[i%2][j%2] for j in range(4)] for i in range(4)]


def determinant(matrix):
    if not matrix:
        return 1
    return sum((-1)**j * a * determinant([r[:j]+r[j+1:] for r in matrix[1:]])
               for j, a in enumerate(matrix[0]))


@pytest.mark.parametrize("u,v", [(1, 0), (0, 1), (Q(3, 5), Q(4, 5))])
@pytest.mark.parametrize("d,h", [(1, 0), (-1, 0), (0, 1), (Q(-3, 5), Q(4, 5))])
@pytest.mark.parametrize("k", [Q(6, 5), Q(9, 5)])
def test_exact_window_operator_inequality(u, v, d, h, k):
    # Both a-branches, kernels on either/both sides, nontrivial central angles.
    # Check ALL principal minors of C(a)(beta-W)-(I-Phi) on each 4x4 block.
    a = k*k-1
    gap = k**3-max(1+a, 3*a-1)
    constant = max(1/gap, 2/(a*k))
    z = [[1, 0], [0, -1]]
    a0, a2 = [[u, -v], [-v, -u]], [[u, v], [v, -u]]
    b3 = [[d, h], [h, -d]]
    terms = [(a, kron(a0, z)), (a, kron(a2, z)), (a, kron(a2, b3)), (-1, kron(a0, b3))]
    slack = []
    for i in range(4):
        row = []
        for j in range(4):
            w = sum(weight*matrix[i][j] for weight, matrix in terms)
            bell = Q(int(i in (0, 3) and j in (0, 3)), 2)
            row.append(constant*(k**3*(i == j)-w) - (i == j) + bell)
        slack.append(row)
    for size in range(1, 5):
        for subset in itertools.combinations(range(4), size):
            minor = [[slack[i][j] for j in subset] for i in subset]
            assert determinant(minor) >= 0


def test_perfect_window_at_zero_deficit():
    # A rational ideal angle has c=3/5, s=4/5. Direct action of all
    # component operators on the unnormalized |00>+|11> tests delta=0.
    c, s = Q(3, 5), Q(4, 5)
    a = 4*c*c-1
    a0, a2 = [[c, -s], [-s, -c]], [[c, s], [s, -c]]
    z = [[1, 0], [0, -1]]
    b3 = [[2*c*c-1, 2*c*s], [2*c*s, 1-2*c*c]]
    terms = [(a, kron(a0, z)), (a, kron(a2, z)), (a, kron(a2, b3)), (-1, kron(a0, b3))]
    assert [sum(weight*(mat[i][0]+mat[i][3]) for weight, mat in terms)
            for i in range(4)] == [8*c**3, 0, 0, 8*c**3]


@pytest.mark.parametrize("raw", [b'{"k":1,"k":2}', b'{"k":0.5}', b'{"k":NaN}', b'{"k":true}'])
def test_reject_ambiguous_data(raw):
    with pytest.raises(ValueError):
        verify.strict_json(raw)


def test_bare_interpreter_and_rehashed_tamper(tmp_path):
    script = tmp_path / "verify.py"
    shutil.copyfile(ROOT / "verify.py", script)
    certdir = tmp_path / "certificates"
    shutil.copytree(CERT, certdir)
    command = [sys.executable, "-I", "-S", "-O", str(script)]
    def run():
        return subprocess.run(command, cwd=tmp_path.parent, capture_output=True, text=True)
    clean = run()
    assert clean.returncode == 0 and clean.stdout.strip() == "VERIFIED: PASS", clean.stderr
    path = certdir / "sos_family.json"
    data = verify.strict_json(path.read_bytes())
    data["swap"]["bounds"]["window_C"] = 1
    path.write_bytes(json.dumps(data).encode("ascii"))
    stale = run()
    assert stale.returncode != 0 and "SHA-256 mismatch" in stale.stderr
    manifest = certdir / "SHA256SUMS"
    lines = manifest.read_text("ascii").splitlines()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = [f"{digest}  {path.name}" if line.endswith(path.name) else line for line in lines]
    manifest.write_bytes(("\n".join(lines)+"\n").encode("ascii"))
    forged = run()
    assert forged.returncode != 0 and "sector gaps" in forged.stderr
    assert "VERIFIED: PASS" not in forged.stdout
