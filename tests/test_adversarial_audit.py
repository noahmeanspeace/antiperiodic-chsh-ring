"""Independent score and certificate attacks from the Stage D audit."""

import hashlib
import json
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("attack,reason", [
    ("laurent", "duplicate Laurent exponent"),
    ("induction", "duplicate affine exponent"),
    ("polynomial_string", "polynomial coefficient list"),
    ("extra_bound", "swap bound fields"),
])
def test_rehashed_false_certificate(tmp_path, attack, reason):
    script = tmp_path / "verify.py"
    shutil.copyfile(ROOT / "verify.py", script)
    directory = tmp_path / "certificates"
    shutil.copytree(ROOT / "certificates", directory)
    path = directory / "sos_family.json"
    data = json.loads(path.read_bytes())
    if attack == "laurent":
        data["fourier"]["symbol"].insert(0, [1, 99])
    elif attack == "induction":
        data["fourier"]["geometric_induction"]["rhs"].insert(0, [0, 0, 99])
    elif attack == "polynomial_string":
        data["window"]["residuals"][0][0] = "1"
    else:
        data["swap"]["bounds"]["uniform_for_all_epsilon"] = 0
    path.write_bytes(json.dumps(data).encode("ascii"))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
             for p in sorted(directory.glob("*.json"))]
    (directory / "SHA256SUMS").write_bytes("".join(lines).encode("ascii"))
    run = subprocess.run([sys.executable, "-I", "-S", "-O", str(script)],
                         cwd=tmp_path.parent, capture_output=True, text=True)
    assert run.returncode != 0
    assert reason in run.stderr
    assert "VERIFIED: PASS" not in run.stdout


@pytest.mark.parametrize("m", [3, 4, 5, 6, 7])
def test_signed_windows_and_classical_norm(m):
    # Build n times the Bell coefficients from four-term windows. Independently
    # evaluate the two-displacement score on every deterministic behaviour.
    n = 2*m
    matrix = [[0] * m for _ in range(m)]
    for start in range(n):
        for left, right, weight in [(0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, -1)]:
            i, j = start + left, start + right
            sign = (-1) ** (i // n + j // n)
            a, b = (i, j) if i % 2 == 0 else (j, i)
            matrix[(a % n)//2][(b % n)//2] += sign * weight
    assert all(sum(bool(x) for x in row) == (2 if m == 3 else 4) for row in matrix)
    best = None
    for values in product((-1, 1), repeat=n):
        extended = values + tuple(-v for v in values[:3])
        score = sum(extended[i] * (3*extended[i+1] - extended[i+3]) for i in range(n))
        assert score == sum(values[2*x] * w * values[2*y+1]
                            for x, row in enumerate(matrix) for y, w in enumerate(row))
        best = score if best is None else max(best, score)
    assert best == 2*n


@pytest.mark.parametrize("m", [1024, 1025, 1026, 1027])
def test_close_modes_outside_certificate_table(m):
    # An out-of-sample cross-check of every nonpeak mode, with outward-rounded
    # Arb balls. It is independent of the verifier's divided-difference proof.
    flint = pytest.importorskip("flint")
    with flint.ctx.workprec(160):
        n = 2*m
        peak = 2*((m-1)//4) + 1

        def cosine(q):
            return flint.arb.cos_pi_fmpq(flint.fmpq(q, n))

        c = cosine(peak)
        a = 4*c*c - 1
        beta = 3*c - cosine(3*peak)
        tuned_beta = 3*a*c - cosine(3*peak)
        for q in range(1, n, 2):
            if q == peak:
                continue
            x, third = cosine(q), cosine(3*q)
            gap = beta - (3*x - third)
            tuned_gap = tuned_beta - (3*a*x - third)
            assert gap > 0 and tuned_gap > 0
            assert 4*tuned_gap < 9*m*gap
