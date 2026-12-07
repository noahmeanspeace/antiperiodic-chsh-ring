"""Universal residue-class and positivity witnesses for the signed ring."""


def spectrum_certificate_data():
    """Return a fresh JSON-serializable proof object for certificates/spectrum.json.

    Each row parametrizes (m,q*) = (first_m,first_q) + j*(4,2), j >= 0.
    D_coeffs are in ascending powers of u=sin(pi/(2m)). For odd m, the
    Bernstein vector represents (sign(step_q)*D/sin(t) - slope_floor)
    in degree two on 0 <= 2*u <= 1.
    """
    return {
        "version": 1,
        "angle_over_pi": [[1, 8], [3, 10]],
        "K_over_m_upper": [9, 4],
        "branches": [
            {"first_m": 4, "first_q": 1, "step_q": 2, "D_coeffs": [0, 0, 4],
             "slope_floor": None, "bernstein": None},
            {"first_m": 5, "first_q": 3, "step_q": -2, "D_coeffs": [0, -6, 4, 8],
             "slope_floor": 2, "bernstein": [4, 3, 0]},
            {"first_m": 6, "first_q": 3, "step_q": 0, "D_coeffs": None,
             "slope_floor": None, "bernstein": None},
            {"first_m": 3, "first_q": 1, "step_q": 2, "D_coeffs": [0, 6, 4, -8],
             "slope_floor": 4, "bernstein": [2, 3, 2]},
        ],
    }
