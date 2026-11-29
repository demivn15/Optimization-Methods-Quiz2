"""
q2_original_libs.py -- run the Quiz 2 / Q2 LP (d = 4) through the two ORIGINAL
open-source simplex-tableau implementations selected for the comparison.

  A. TheAlgorithms/Python, linear_programming/simplex.py   (float64, NumPy)
     https://github.com/TheAlgorithms/Python/blob/master/linear_programming/simplex.py
  B. alirezaafzalaghaei/simplex, simplex.py                (exact Rational)
     https://github.com/alirezaafzalaghaei/simplex

Neither is on PyPI, so clone them next to this repo and pass their paths:

    git clone https://github.com/TheAlgorithms/Python.git   ../ext/TheAlgorithms
    git clone https://github.com/alirezaafzalaghaei/simplex ../ext/afzalaghaei
    python q2_original_libs.py --thealgorithms ../ext/TheAlgorithms \
                               --afzalaghaei  ../ext/afzalaghaei

IMPORTANT: the adapters were written from each project's documented interface.
They were NOT executed in the environment where this repository was prepared
(no network access), so if an interface changed upstream, adjust the few
marked lines.  The self-contained re-implementations (tableau_float.py,
tableau_exact.py) reproduce both designs and ARE what q2_compare.py runs.
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

d = 4


def load(path, name):
    """Import a module from an explicit file path (avoids needing packaging)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(mod)
    return mod


def run_thealgorithms(root):
    mod = load(os.path.join(root, "linear_programming", "simplex.py"), "ta_simplex")
    # Tableau layout expected by the library: objective row (-c | 0 | 0) first,
    # then [A | I | b]; second argument = number of decision variables,
    # third = number of artificial variables (0: all constraints are <=, b >= 0).
    T = np.array([
        [-d, -3, -1, 0, 0, 0, 0],
        [1, 4, 0, 1, 0, 0, 10 + d],
        [3, 6, 4, 0, 1, 0, 48],
        [0, 1, 1, 0, 0, 1, 8],
    ], dtype=float)                                   # library requires float64
    out = mod.Tableau(T, 3, 0).run_simplex()          # dict, e.g. {'P': .., 'x1': ..}
    print("TheAlgorithms/Python ->", out)
    return out


def run_afzalaghaei(root):
    sys.path.insert(0, root)
    from simplex import solve                          # module exposes solve(LP_text)
    # The README example uses the text format "min c...\n a... <= b" (one row per
    # constraint).  We express max f as the keyword 'max' (see repo notebooks);
    # if your copy only supports 'min', use 'min' with c -> -c and negate z.
    LP = f"""
max {d} 3 1
1 4 0 <= {10 + d}
3 6 4 <= 48
0 1 1 <= 8
"""
    z, A, b, c, x, B, Btrace = solve(LP)               # tuple documented in README
    print("alirezaafzalaghaei/simplex -> z =", z, " x =", x)
    return z, x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--thealgorithms", help="path to a clone of TheAlgorithms/Python")
    ap.add_argument("--afzalaghaei", help="path to a clone of alirezaafzalaghaei/simplex")
    a = ap.parse_args()
    if a.thealgorithms:
        run_thealgorithms(a.thealgorithms)
    if a.afzalaghaei:
        run_afzalaghaei(a.afzalaghaei)
    if not (a.thealgorithms or a.afzalaghaei):
        ap.print_help()
