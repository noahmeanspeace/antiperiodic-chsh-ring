"""Generate the complete P02 exact certificate and its byte-level SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path

from generate_family import build
from generate_instances import make_instance
from generate_spectrum import spectrum_certificate_data


def generate(directory):
    instances = [make_instance(m) for m in range(3, 14)]
    family = build()
    # Compact exact instances in the family itself; fully expanded axes,
    # weights and annihilator rows live in the companion file.
    family["finite_instances"] = [
        {key: row[key] for key in ("m", "modulus", "root_floor_64", "q_star", "two_beta")}
        for row in instances
    ]
    bundle = {"sos_family.json": family, "spectrum.json": spectrum_certificate_data(),
              "instances.json": {"format": "antiperiodic-real-cyclotomic-v1",
                                 "instances": instances}}
    directory.mkdir(parents=True, exist_ok=True)
    lines = []
    for name, data in sorted(bundle.items()):
        raw = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("ascii")
        (directory / name).write_bytes(raw)
        lines.append(f"{hashlib.sha256(raw).hexdigest()}  {name}\n")
    (directory / "SHA256SUMS").write_bytes("".join(lines).encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "certificates")
    generate(parser.parse_args().output)
