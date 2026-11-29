"""
q2_compare.py -- Quiz 2, Question 2 (d = 4).

    max  f = d*x1 + 3*x2 + x3
    s.t. x1 + 4*x2        <= 10 + d
         3*x1 + 6*x2 + 4*x3 <= 48
         x2 + x3          <= 8,      x >= 0

Runs (1) the float64 tableau, (2) the exact-rational tableau (Dantzig and
Bland rules), (3) SciPy/HiGHS as an independent reference, (4) a dual-
feasibility certificate computed in exact arithmetic, and (5) a small
benchmark on random LPs comparing run time and coefficient growth.
"""
from fractions import Fraction as F
import time
import numpy as np
from scipy.optimize import linprog

import tableau_exact as te
import tableau_float as tf

d = 4
C = [d, 3, 1]
A = [[1, 4, 0], [3, 6, 4], [0, 1, 1]]
B = [10 + d, 48, 8]


def certificate(x, z):
    """Exact optimality certificate: primal feasibility + dual feasibility + equal values.

    The binding constraints at x are rows 1 and 2, so solve A_B^T y = c_B-style:
    y1 + 3 y2 = 4  (column x1),  4 y2 = 1  (column x3),  y3 = 0 (row 3 slack).
    """
    y2 = F(1, 4)
    y1 = F(d) - 3 * y2
    y = [y1, y2, F(0)]
    dual_feasible = all(sum(y[i] * A[i][j] for i in range(3)) >= C[j] for j in range(3))
    dual_obj = sum(y[i] * B[i] for i in range(3))
    primal_feasible = all(sum(A[i][j] * x[j] for j in range(3)) <= B[i] for i in range(3)) \
        and all(v >= 0 for v in x)
    print(f"  dual y = {[str(v) for v in y]}, A^T y >= c: {dual_feasible}, "
          f"b^T y = {dual_obj}, primal feasible: {primal_feasible}, c^T x = {z}")
    assert dual_feasible and primal_feasible and dual_obj == z


def benchmark(sizes=(10, 20, 40, 80), seed=2026):
    """Time float vs exact tableau on random dense LPs (origin feasible, bounded)."""
    rng = np.random.default_rng(seed)
    print("\nBenchmark (random dense LPs, m = n):")
    print(f"{'n':>4} {'float [ms]':>11} {'exact [ms]':>11} {'iters':>6} {'max bits(num+den)':>18} {'|z_f - z_e|':>12}")
    for n in sizes:
        Ai = rng.integers(1, 10, size=(n, n))
        bi = rng.integers(10, 100, size=n)
        ci = rng.integers(1, 10, size=n)
        t0 = time.perf_counter()
        xf, zf, itf, _ = tf.solve(ci, Ai, bi)
        t1 = time.perf_counter()
        xe, ze, ite, trace, _ = te.solve(ci.tolist(), Ai.tolist(), bi.tolist())
        t2 = time.perf_counter()
        bits = max(v.numerator.bit_length() + v.denominator.bit_length()
                   for row in trace[-1][0] for v in row)
        print(f"{n:>4} {1e3*(t1-t0):>11.2f} {1e3*(t2-t1):>11.2f} {ite:>6} {bits:>18} {abs(zf-float(ze)):>12.2e}")


def main():
    print("=== Question 2 (d = 4) ===")
    xf, zf, itf, trace_f = tf.solve(C, A, B)
    print(f"\n[float64 tableau]  x = {xf}, f = {zf:.12f}, iterations = {itf}")

    for rule in ("dantzig", "bland"):
        xe, ze, ite, trace, names = te.solve(C, A, B, rule=rule)
        print(f"\n[exact tableau, {rule}]  x = ({', '.join(map(str, xe))}), f = {ze} "
              f"= {float(ze)}, iterations = {ite}")
        if rule == "dantzig":
            for k, (T, basis, move) in enumerate(trace):
                print(f"\n-- tableau {k} --")
                print(te.format_tableau(T, basis, names, move))
            x_exact, z_exact = xe, ze

    res = linprog(-np.array(C, float), A_ub=np.array(A, float), b_ub=np.array(B, float),
                  bounds=[(0, None)] * 3, method="highs")
    print(f"\n[SciPy HiGHS]  x = {res.x}, f = {-res.fun:.12f}, "
          f"shadow prices = {-res.ineqlin.marginals}")

    print("\n[exact optimality certificate]")
    certificate(x_exact, z_exact)

    print("\n[final tableau (float64), last rows]")
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    print(trace_f[-1])

    benchmark()


if __name__ == "__main__":
    main()
