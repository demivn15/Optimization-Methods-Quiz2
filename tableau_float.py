"""
tableau_float.py -- floating-point (IEEE-754 float64) dense simplex tableau.

Design mirrors TheAlgorithms/Python `linear_programming/simplex.py`
(a single NumPy float64 array; objective row first; Dantzig "most negative"
entering rule; minimum-ratio leaving rule; tolerance-based comparisons).
This is a *local re-implementation* used for reproducible, instrumented runs;
the unmodified original library is exercised in `q2_original_libs.py`.

Problem form solved:   max c^T x   s.t.  A x <= b,  x >= 0,  b >= 0
"""
import numpy as np

EPS = 1e-9          # numerical tolerance for sign / zero tests
MAX_ITER = 1000     # guard against cycling (Dantzig's rule can cycle in theory)


def build_tableau(c, A, b):
    """Initial tableau [[-c, 0, 0], [A, I, b]] (slack basis)."""
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    T = np.zeros((m + 1, n + m + 1))
    T[0, :n] = -np.asarray(c, dtype=float)      # row 0:  z - c^T x = 0
    T[1:, :n] = A
    T[1:, n:n + m] = np.eye(m)
    T[1:, -1] = b
    return T


def solve(c, A, b, verbose=False):
    """Primal simplex on the tableau. Returns (x, z, iterations, trace)."""
    T = build_tableau(c, A, b)
    m, n = len(b), len(c)
    basis = [n + i for i in range(m)]            # slack variables start basic
    trace = [T.copy()]
    for it in range(MAX_ITER):
        j = int(np.argmin(T[0, :-1]))            # entering: most negative z_j - c_j
        if T[0, j] >= -EPS:                      # optimality test
            break
        col = T[1:, j]
        if np.all(col <= EPS):
            raise ValueError("LP is unbounded")
        ratios = np.full(m, np.inf)
        pos = col > EPS
        ratios[pos] = T[1:, -1][pos] / col[pos]  # minimum-ratio test
        i = int(np.argmin(ratios))
        T[i + 1] /= T[i + 1, j]                  # normalise pivot row
        for r in range(m + 1):                   # eliminate column j elsewhere
            if r != i + 1:
                T[r] -= T[r, j] * T[i + 1]
        basis[i] = j
        trace.append(T.copy())
        if verbose:
            print(f"iter {it + 1}: enter x{j + 1}, leave row {i + 1}")
    x = np.zeros(n + m)
    for i, bi in enumerate(basis):
        x[bi] = T[i + 1, -1]
    return x[:n], T[0, -1], len(trace) - 1, trace
