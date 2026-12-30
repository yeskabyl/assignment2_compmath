"""
Extra runs for the video defence (questions 0-9 on page 4 of the assignment).

    python defence.py 4     runs question 4
    python defence.py       runs all ten questions

All methods are imported from main.py. This file only changes the input and
prints the numbers that the question asks for.
"""

import sys

import numpy as np

from main import (B, C, ITERATIVE, SYSTEMS, V0, determinant, eliminate_below,
                  gauss_seidel_sweep, gaussian_elimination, inverse_from_lu,
                  inverse_residual, iterate, jacobi_sweep, lu_factorization,
                  pivot_row, power_method, sor_sweep)

np.set_printoptions(precision=6, suppress=True)
A2, b2 = SYSTEMS["P2"]


def q0():
    """Jacobi and Gauss-Seidel: first sweep on P2"""
    start = np.zeros(3)
    print("Jacobi       ", jacobi_sweep(A2, b2, start))
    print("Gauss-Seidel ", gauss_seidel_sweep(A2, b2, start))
    print("exact         [1. 1. 1.]")
    print("sweeps needed: Jacobi", iterate(jacobi_sweep, A2, b2).updates,
          "/ Gauss-Seidel", iterate(gauss_seidel_sweep, A2, b2).updates)


def q1():
    """P1 failure: residuals and diagonal dominance"""
    A, b = SYSTEMS["P1"]
    for i, row in enumerate(np.abs(A)):
        rest = np.sum(row) - row[i]
        print(f"row {i + 1}: |diagonal| = {row[i]:g}, other entries add up "
              f"to {rest:g}, dominant: {bool(row[i] > rest)}")
    print(f"residual at the start (x = 0): {np.max(np.abs(b)):g}")
    for name, sweep in ITERATIVE.items():
        run = iterate(sweep, A, b)
        r = run.history
        print(f"{name:<13} r_1 = {r[0]:.3e}  r_10 = {r[9]:.3e}  "
              f"r_50 = {r[49]:.3e}  r_100 = {r[99]:.3e}  {run.status}")


def q2():
    """Choice of omega: SOR on P2"""
    for omega in (0.8, 1.0, 1.1, 1.3):
        run = iterate(lambda A, b, x: sor_sweep(A, b, x, omega), A2, b2)
        note = "  (the same as Gauss-Seidel)" if omega == 1.0 else ""
        print(f"omega = {omega}: {run.updates:2d} sweeps, "
              f"residual {run.residual:.3e}{note}")


def q3():
    """Tolerance: 1e-10 instead of 1e-6 on P2"""
    for name, sweep in ITERATIVE.items():
        old = iterate(sweep, A2, b2)
        new = iterate(sweep, A2, b2, tol=1e-10)
        print(f"{name:<13} {old.updates:2d} sweeps for 1e-6, "
              f"{new.updates:2d} sweeps for 1e-10 "
              f"(residual {new.residual:.3e})")


def q4():
    """Order of equations: P2 with equations 1 and 3 swapped"""
    A, b = A2[[2, 1, 0]], b2[[2, 1, 0]]
    print(np.column_stack((A, b)))
    run = iterate(gauss_seidel_sweep, A, b)
    print(f"Gauss-Seidel: residual {run.residual:.3e} after {run.updates} "
          f"sweeps, {run.status}")
    print("Gaussian elimination takes its first pivot from row",
          pivot_row(A, 0) + 1, "and gives", gaussian_elimination(A, b))


def q5():
    """Determinant of A in P2 by cofactors, then Cramer's rule"""
    total = 0.0
    for j in range(3):
        minor = np.delete(A2[1:], j, axis=1)
        term = (-1)**j * A2[0, j] * determinant(minor)
        total += term
        print(f"column {j + 1}: minor {minor.tolist()}, "
              f"det(minor) = {determinant(minor):g}, "
              f"term = {(-1)**j:+d} * {A2[0, j]:g} * {determinant(minor):g} "
              f"= {term:g}")
    print(f"det(A) = {total:g}")
    for i in range(3):
        A_i = A2.copy()
        A_i[:, i] = b2
        print(f"det(A_{i + 1}) = {determinant(A_i):g}, "
              f"unknown {i + 1} = {determinant(A_i) / total:g}")


def q6():
    """Gaussian elimination: first step on P2"""
    M = np.column_stack((A2, b2))
    print("column 1 is", M[:, 0], "-> pivot from row", pivot_row(M, 0) + 1)
    print("multipliers:", np.array(eliminate_below(M, 0)))
    print(M)
    print("column 2 from row 2 down is", M[1:, 1], "-> pivot from row",
          pivot_row(M, 1) + 1)


def q7():
    """P4 check: P, L, U and the norm of I - B X"""
    P, L, U = lu_factorization(B)
    X = inverse_from_lu(P, L, U)
    for name, matrix in (("P", P), ("L", L), ("U", U), ("X", X)):
        print(f"{name} =\n{matrix}")
    R = np.eye(3) - B @ X
    print("row sums of |I - B X|:",
          [f"{s:.2e}" for s in np.sum(np.abs(R), axis=1)])
    print(f"||I - B X||_inf = {inverse_residual(B, X):.6e}")


def q8():
    """P5 starting point: power method from (0, 1, 0)"""
    for start in (V0, np.array([0.0, 1, 0])):
        run = power_method(C, start)
        lam, v = run.result
        print(f"start {start}: lambda = {lam:.6f}, v = {v}, "
              f"residual {run.residual:.3e}, {run.updates} update(s)")


def q9():
    """Stopping rule: last residuals of Jacobi on P2"""
    run = iterate(jacobi_sweep, A2, b2)
    for k in range(12, run.updates + 1):
        r = run.history[k - 1]
        print(f"r_{k} = {r:.6e}  below 1e-6: {bool(r < 1e-6)}")
    print("stopped after sweep", run.updates, "with status", run.status)


QUESTIONS = [q0, q1, q2, q3, q4, q5, q6, q7, q8, q9]

if __name__ == "__main__":
    chosen = [int(sys.argv[1])] if len(sys.argv) > 1 else range(10)
    for number in chosen:
        print(f"\n--- Question {number}. {QUESTIONS[number].__doc__}")
        QUESTIONS[number]()
