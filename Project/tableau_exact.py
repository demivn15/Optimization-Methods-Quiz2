"""
tableau_exact.py -- exact-rational simplex tableau (fractions.Fraction).

Design mirrors alirezaafzalaghaei/simplex (Bazaraa-style tableau with a
z-row of z_j - c_j, basis tracking, `Rational` arithmetic, per-iteration
printing).  Local re-implementation for reproducible runs; the original is
exercised in `q2_original_libs.py` when installed.

Problem form solved:   max c^T x   s.t.  A x <= b,  x >= 0,  b >= 0
Entering rule: Dantzig (most negative z_j - c_j) or Bland (lowest index).
"""
from fractions import Fraction as F


def solve(c, A, b, rule="dantzig", verbose=False):
    """Returns (x, z, iterations, trace, names)."""
    m, n = len(A), len(c)
    # Row 0 is the z-row; rows 1..m are constraints; last column is the RHS.
    T = [[-F(ci) for ci in c] + [F(0)] * m + [F(0)]]
    for i in range(m):
        T.append([F(a) for a in A[i]] + [F(int(i == k)) for k in range(m)] + [F(b[i])])
    basis = [n + i for i in range(m)]
    names = [f"x{j+1}" for j in range(n)] + [f"s{i+1}" for i in range(m)]
    trace = [([row[:] for row in T], basis[:], None)]
    it = 0
    while True:
        neg = [j for j in range(n + m) if T[0][j] < 0]
        if not neg:
            break                                     # optimal: all z_j - c_j >= 0
        j = neg[0] if rule == "bland" else min(neg, key=lambda k: (T[0][k], k))
        rows = [(T[i][-1] / T[i][j], basis[i - 1], i)
                for i in range(1, m + 1) if T[i][j] > 0]
        if not rows:
            raise ValueError("LP is unbounded")
        _, _, r = min(rows)                           # min ratio, ties -> lowest basis index
        piv = T[r][j]
        T[r] = [v / piv for v in T[r]]
        for k in range(m + 1):
            if k != r and T[k][j] != 0:
                f = T[k][j]
                T[k] = [a - f * bb for a, bb in zip(T[k], T[r])]
        leaving = basis[r - 1]
        basis[r - 1] = j
        it += 1
        trace.append(([row[:] for row in T], basis[:], (names[j], names[leaving], piv)))
        if verbose:
            print(f"iter {it}: enter {names[j]}, leave {names[leaving]}, pivot {piv}")
    x = [F(0)] * (n + m)
    for i, bi in enumerate(basis):
        x[bi] = T[i + 1][-1]
    return x[:n], T[0][-1], it, trace, names


def format_tableau(T, basis, names, move=None):
    """Plain-text rendering of one tableau (entries stay exact fractions)."""
    rows = [["basis"] + names + ["RHS"], ["z"] + [str(v) for v in T[0]]]
    for i in range(1, len(T)):
        rows.append([names[basis[i - 1]]] + [str(v) for v in T[i]])
    lines = [" | ".join(f"{v:>7}" for v in r) for r in rows]
    if move:
        lines.insert(0, f"pivot: enter {move[0]}, leave {move[1]}, pivot element {move[2]}")
    return "\n".join(lines)
