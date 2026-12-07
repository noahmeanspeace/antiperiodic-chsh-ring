# The Antiperiodic CHSH Ring: Noncommutative Sum-of-Squares Bounds, Bell-Pair Extraction, and Measurement Instability

Exact rational/cyclotomic noncommutative sum-of-squares certificates, verification suite, and numerical probe scripts accompanying the manuscript:

> **The Antiperiodic CHSH Ring: Noncommutative Sum-of-Squares Bounds, Bell-Pair Extraction, and Measurement Instability**  
> Xuhao Yang  
> College of Physics, Sichuan University, Chengdu, China  
> ORCID: [0009-0004-8783-9788](https://orcid.org/0009-0004-8783-9788) · Email: `noahmeanspeace@gmail.com`

## Repository Structure

- `verify.py` — Standalone exact checker (`fractions.Fraction` and integer arithmetic only) verifying `certificates/instances.json`, `certificates/sos_family.json`, `certificates/spectrum.json`, and `certificates/SHA256SUMS`.
- `certificates/` — Precomputed exact certificates and SHA-256 manifest.
- `src/` — Certificate generation, Bell-pair swap benchmark, and SDP/Arb probe scripts.
- `tests/` — Adversarial audit and regression test suite.

## Verification

`verify.py` requires **Python 3.10+** (standard library only):

```bash
python verify.py
```

To install optional dependencies used by generator/probe scripts and `pytest`:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## License

Released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{yang2026antiperiodicchshring,
  title   = {The Antiperiodic CHSH Ring: Noncommutative Sum-of-Squares Bounds, Bell-Pair Extraction, and Measurement Instability},
  author  = {Yang, Xuhao},
  journal = {Communications in Mathematical Physics},
  year    = {2026}
}
```
