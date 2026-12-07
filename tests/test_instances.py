"""Positive and adversarial tests of the public finite-certificate interface."""

import copy
import hashlib
import json
import unittest
from pathlib import Path

from verify import check_instances


CERT = Path(__file__).resolve().parents[1] / "certificates" / "instances.json"


class InstanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(CERT.read_bytes())

    def reject_edits(self, edits):
        for path, replacement in edits:
            with self.subTest(path=path, replacement=replacement):
                data = copy.deepcopy(self.data)
                target = data
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = replacement
                with self.assertRaises(ValueError):
                    check_instances(data)

    def test_all_exact_certificates(self):
        check_instances(self.data)

    def test_payload_digest(self):
        digest = hashlib.sha256(CERT.read_bytes()).hexdigest()
        self.assertIn(f"{digest}  {CERT.name}", (CERT.parent / "SHA256SUMS").read_text("ascii").splitlines())

    def test_boundary_and_resonant_instances(self):
        first = self.data["instances"][0]
        # For m=3 the antipodal links cancel and beta = 3 sqrt(3)/2.
        self.assertEqual((first["m"], first["modulus"], first["two_beta"]), (3, [-3, 0, 1], [0, 3]))
        for m in (6, 10):
            with self.subTest(m=m):
                inst = self.data["instances"][m - 3]
                # theta = pi/4. Moving by four sites reverses both entries of each axis.
                self.assertEqual(4 * inst["q_star"], 2 * m)
                for (c, s), (c4, s4) in zip(inst["axes"], inst["axes"][4:]):
                    self.assertEqual((c4, s4), (2 * m - c, 2 * m - s))

    def test_missing_or_repeated_modes_and_sizes(self):
        entries = self.data["instances"]
        self.reject_edits([
            (("instances",), entries[:-1]),
            (("instances", 1), entries[0]),
            (("instances", 0, "modes"), entries[0]["modes"][:1]),
            (("instances", 0, "modes", 1, "q"), 3),
        ])

    def test_conjugate_root_and_false_field_data(self):
        # The other positive root of x^4-4x^2+2 has a genuine sign change at
        # this dyadic cell. It corresponds to 2 cos(3 pi/8), a wrong embedding.
        self.reject_edits([
            (("instances", 1, "root_floor_64"), 14118526676175099533),
            (("instances", 0, "modulus"), [-2, 0, 1]),
            (("instances", 0, "two_cos", 2), [0, 1]),
            (("instances", 0, "two_cos", 2), [True]),
            (("instances", 0, "two_cos", 2), [1.0]),
        ])

    def test_wrong_peak_and_nonpositive_weights(self):
        self.reject_edits([
            (("instances", 9, "q_star"), 7),  # m=12, the competing winding
            (("instances", 0, "two_beta"), [0, 6]),
            (("instances", 0, "modes", 0, "weight_n2"), []),
            (("instances", 0, "modes", 0, "weight_n2"), [0, -3]),
            (("instances", 0, "modes", 1, "weight_n2"), [0, 3]),
        ])

    def test_wrong_matrix_state_or_fourier_row(self):
        self.reject_edits([
            (("instances", 0, "axes", 1), [1, 4]),
            (("instances", 0, "psi"), [1, 0, 0, -1]),
            (("instances", 0, "norm_squared"), 1),
            (("instances", 0, "modes", 0, "cos_row", 2), 0),
            (("instances", 0, "modes", 0, "sin_row", 1), 6),
        ])


if __name__ == "__main__":
    unittest.main()
