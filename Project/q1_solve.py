"""
q1_solve.py -- Quiz 2, Question 1 (d = 4).

  (ii)  feasibility of (x1, x2) = (7, 3d) = (7, 12)
  (iii) optimum of  max 2 x1 + 4 x2  by
        (a) exact vertex enumeration,
        (b) exact-rational simplex tableau,
        (c) SciPy/HiGHS cross-check (with dual values = shadow prices),
        (d) feasible-region figure.

Unit convention (stated in the report): 1 gal of concentrate is identified
with 1 kg, so quantities in gal and kg are numerically the same.
"""
from fractions import Fraction as F
from itertools import combinations
import os

import numpy as np
from scipy.optimize import linprog

import tableau_exact as te

d = 4
# Variables: x1 = amount of P1, x2 = amount of P2.  Each row: a1*x1 + a2*x2 <= rhs
CONS = [
    ("k1:    (4+d)x1 + (7+d)x2 <= 67+d",  (F(4 + d), F(7 + d)), F(67 + d)),
    ("k2:    3x1               <= 30",    (F(3), F(0)),         F(30)),
    ("k3:    1.5x2             <= 9",     (F(0), F(3, 2)),      F(9)),
    ("ratio: -2x1 + x2         <= 0",     (F(-2), F(1)),        F(0)),   # x1 >= x2/2
    ("x1 >= 0: -x1 <= 0",                 (F(-1), F(0)),        F(0)),
    ("x2 >= 0: -x2 <= 0",                 (F(0), F(-1)),        F(0)),
]
PROFIT = (F(2), F(4))


def feasibility(x):
    """Substitute x into every constraint and report each verdict."""
    print(f"\n(ii) Feasibility check of (x1, x2) = ({x[0]}, {x[1]})")
    ok = True
    for name, a, rhs in CONS:
        lhs = a[0] * x[0] + a[1] * x[1]
        good = lhs <= rhs
        ok &= good
        print(f"  {name:<36s} LHS = {str(lhs):>5s}  <= {str(rhs):>3s} ?  {'OK' if good else 'VIOLATED'}")
    print("  => FEASIBLE" if ok else "  => INFEASIBLE")
    return ok


def vertices():
    """Exact enumeration: intersect every pair of boundary lines, keep feasible points."""
    pts = set()
    for (_, a, r), (_, b, s) in combinations(CONS, 2):
        det = a[0] * b[1] - a[1] * b[0]
        if det == 0:
            continue                                   # parallel boundaries
        x1 = (r * b[1] - a[1] * s) / det               # Cramer's rule
        x2 = (a[0] * s - r * b[0]) / det
        if all(c[0] * x1 + c[1] * x2 <= rhs for _, c, rhs in CONS):
            pts.add((x1, x2))
    return sorted(pts)


def make_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.linspace(0, 12, 400)
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot(xs, (71 - 8 * xs) / 11, label=r"$k_1$: $8x_1+11x_2=71$")
    ax.axvline(10, color="tab:orange", label=r"$k_2$: $x_1=10$")
    ax.axhline(6, color="tab:green", label=r"$k_3$: $x_2=6$")
    ax.plot(xs, 2 * xs, color="tab:red", label=r"ratio: $x_2=2x_1$")
    V = np.array([[0, 0], [71 / 8, 0], [71 / 30, 71 / 15]])
    ax.fill(V[:, 0], V[:, 1], alpha=0.25, color="gray", label="feasible region")
    ax.plot(*V.T, "ko")
    for (px, py), t in zip(V, ["(0,0)", "(71/8, 0)", "(71/30, 71/15)"]):
        ax.annotate(t, (px, py), textcoords="offset points", xytext=(6, 6))
    ax.plot(7, 12, "rx", ms=10, label="(7,12): infeasible")
    ax.plot(xs, (71 / 3 - 2 * xs) / 4, "k--", lw=1, label=r"optimal iso-profit $2x_1+4x_2=71/3$")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 13)
    ax.set_xlabel("$x_1$ (P1)")
    ax.set_ylabel("$x_2$ (P2)")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.grid(alpha=0.3)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures",
                       "q1_feasible_region.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"\nfigure written: {os.path.normpath(out)}")


def main():
    feasibility((F(7), F(3 * d)))

    print("\n(iii-a) Feasible vertices and objective values (exact):")
    best = None
    for p in vertices():
        z = PROFIT[0] * p[0] + PROFIT[1] * p[1]
        print(f"  ({p[0]}, {p[1]}) ~ ({float(p[0]):.4f}, {float(p[1]):.4f})"
              f"   z = {z} ~ {float(z):.4f}")
        if best is None or z > best[1]:
            best = (p, z)
    print(f"  best vertex: {best[0]}, z = {best[1]}")

    print("\n(iii-b) Exact simplex tableau (Dantzig rule); rows k1, k2, k3, ratio:")
    A = [[c[1][0], c[1][1]] for c in CONS[:4]]
    b = [c[2] for c in CONS[:4]]
    x, z, it, trace, names = te.solve(list(PROFIT), A, b)
    for k, (T, basis, move) in enumerate(trace):
        print(f"\n-- tableau {k} --")
        print(te.format_tableau(T, basis, names, move))
    print(f"\n  optimum x = ({x[0]}, {x[1]}), z = {z}, iterations = {it}")

    print("\n(iii-c) SciPy HiGHS cross-check")
    Af = np.array([[float(v) for v in row] for row in A])
    bf = np.array([float(v) for v in b])
    res = linprog(-np.array([2.0, 4.0]), A_ub=Af, b_ub=bf,
                  bounds=[(0, None)] * 2, method="highs")
    print(f"  x = {res.x}, z = {-res.fun:.6f}")
    print(f"  shadow prices (k1, k2, k3, ratio) = {-res.ineqlin.marginals}")

    make_figure()


if __name__ == "__main__":
    main()
