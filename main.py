"""
Computational Mathematics, Assignment 2: linear systems and matrix methods.

P1-P3  every system is solved by Cramer's rule, Gaussian elimination,
       Gauss-Jordan elimination, Jacobi, Gauss-Seidel and SOR (18 runs)
P4     inverse of B by LU factorization with partial pivoting (option B)
P5     dominant eigenpair of C by the power method (option A)

Running the script prints the numbers used in the report and writes
results.csv (20 rows, one per run) next to this file.

Counting and stopping rules:
    * direct methods and LU run once: status "completed", no update count;
    * Jacobi, Gauss-Seidel and SOR start from zero, and one full sweep over
      all equations counts as one update;
    * the power method counts one update per new vector;
    * the residual is computed after every update. The run stops as
      "converged" when it is below 1e-6 and as "max_iter" after 100 updates.

The solvers in np.linalg are used only in print_checks().
"""

import csv
from collections import namedtuple
from pathlib import Path

import numpy as np

TOL = 1e-6        # tolerance on the residual
MAX_ITER = 100    # maximum number of sweeps or updates
OMEGA = 1.1       # relaxation factor of SOR
OUT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 1. Problems
# ---------------------------------------------------------------------------

SYSTEMS = {  # name: (A, b)
    "P1": (np.array([[1.0, 1, 1],
                     [2, -3, 4],
                     [3, 4, 5]]),
           np.array([9.0, 13, 40])),
    "P2": (np.array([[10.0, 1, 1],
                     [2, 10, 1],
                     [2, 2, 10]]),
           np.array([12.0, 13, 14])),
    "P3": (np.array([[5.0, 1, 1, 1],
                     [1, 7, 1, 1],
                     [1, 1, 6, 1],
                     [1, 1, 1, 4]]),
           np.array([4.0, 12, -5, -6])),
}

B = np.array([[1.0, 10, 1],      # P4
              [2, 0, 1],
              [3, 3, 2]])

C = np.array([[5.0, 0, 1],       # P5
              [0, -2, 0],
              [1, 0, 5]])
V0 = np.array([1.0, 0, 0])       # starting vector of the power method

# What is stored about one run:
#   result    vector x, matrix X, or the pair (eigenvalue, eigenvector)
#   residual  the norm that checks the result
#   updates   completed sweeps or updates, None for a direct method
#   status    "completed", "converged" or "max_iter"
#   history   residual after every update, empty for a direct method
Run = namedtuple("Run", "result residual updates status history")


# ---------------------------------------------------------------------------
# 2. Direct methods for P1-P3
# ---------------------------------------------------------------------------

def residual(A, b, x):
    """||b - A x||_inf, the largest absolute entry of b - A x."""
    return np.max(np.abs(b - A @ x))


def determinant(A):
    """Cofactor expansion along the first row."""
    if len(A) == 1:
        return A[0, 0]
    total = 0.0
    for j in range(len(A)):
        minor = np.delete(A[1:], j, axis=1)  # without row 1 and column j
        total += (-1)**j * A[0, j] * determinant(minor)
    return total


def cramer(A, b):
    """x_i = det(A_i) / det(A), where A_i is A with column i replaced by b."""
    det_A = determinant(A)
    x = np.zeros(len(b))
    for i in range(len(b)):
        A_i = A.copy()
        A_i[:, i] = b
        x[i] = determinant(A_i) / det_A
    return x


def pivot_row(M, k):
    """Partial pivoting: the row, from k down, with the largest |M[i, k]|."""
    return k + np.argmax(np.abs(M[k:, k]))


def eliminate_below(M, k):
    """One elimination step: make column k zero below the pivot M[k, k].

    Changes the augmented matrix M and returns the multipliers.
    """
    p = pivot_row(M, k)
    M[[k, p]] = M[[p, k]]        # swap rows (no change when p == k)
    multipliers = []
    for i in range(k + 1, len(M)):
        m = M[i, k] / M[k, k]
        M[i] -= m * M[k]
        multipliers.append(m)
    return multipliers


def back_substitution(U, c):
    """Solve U x = c for an upper triangular U, from the last row up."""
    n = len(c)
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x


def gaussian_elimination(A, b):
    """Reduce [A | b] to upper triangular form, then substitute back."""
    M = np.column_stack((A, b))
    n = len(b)
    for k in range(n - 1):
        eliminate_below(M, k)
    return back_substitution(M[:, :n], M[:, n])


def gauss_jordan(A, b):
    """Reduce [A | b] to [I | x], so no back substitution is needed."""
    M = np.column_stack((A, b))
    n = len(b)
    for k in range(n):
        p = pivot_row(M, k)
        M[[k, p]] = M[[p, k]]
        M[k] /= M[k, k]          # make the pivot equal to 1
        for i in range(n):
            if i != k:           # clear column k above and below the pivot
                M[i] -= M[i, k] * M[k]
    return M[:, n]


# ---------------------------------------------------------------------------
# 3. Iterative methods for P1-P3
# ---------------------------------------------------------------------------

def other_terms(A, x, i):
    """Sum of A[i, j] * x[j] over every j except j = i."""
    return sum(A[i, j] * x[j] for j in range(len(x)) if j != i)


def jacobi_sweep(A, b, x):
    """Every new value is computed from the old vector x only."""
    new = x.copy()
    for i in range(len(b)):
        new[i] = (b[i] - other_terms(A, x, i)) / A[i, i]
    return new


def gauss_seidel_sweep(A, b, x):
    """Every new value is used as soon as it is known."""
    new = x.copy()
    for i in range(len(b)):
        new[i] = (b[i] - other_terms(A, new, i)) / A[i, i]
    return new


def sor_sweep(A, b, x, omega=OMEGA):
    """Go omega times as far as the Gauss-Seidel value from the old value."""
    new = x.copy()
    for i in range(len(b)):
        gauss_seidel = (b[i] - other_terms(A, new, i)) / A[i, i]
        new[i] = (1 - omega) * x[i] + omega * gauss_seidel
    return new


def iterate(sweep, A, b, tol=TOL, max_iter=MAX_ITER):
    """Repeat the sweep from x = 0 until the residual is below tol."""
    x = np.zeros(len(b))
    history = []
    for k in range(1, max_iter + 1):
        x = sweep(A, b, x)
        r = residual(A, b, x)
        history.append(r)
        if r < tol:
            return Run(x, r, k, "converged", history)
    return Run(x, r, max_iter, "max_iter", history)


# ---------------------------------------------------------------------------
# 4. P4: inverse by LU factorization
# ---------------------------------------------------------------------------

def lu_factorization(A):
    """Return P, L, U with P A = L U, using partial pivoting."""
    n = len(A)
    P, L, U = np.eye(n), np.eye(n), A.copy()
    for k in range(n - 1):
        p = pivot_row(U, k)
        U[[k, p]] = U[[p, k]]
        P[[k, p]] = P[[p, k]]
        L[[k, p], :k] = L[[p, k], :k]    # multipliers move with their rows
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i] -= L[i, k] * U[k]
    return P, L, U


def forward_substitution(L, c):
    """Solve L z = c for a lower triangular L, from the first row down."""
    z = np.zeros(len(c))
    for i in range(len(c)):
        z[i] = (c[i] - L[i, :i] @ z[:i]) / L[i, i]
    return z


def inverse_from_lu(P, L, U):
    """Column j of the inverse solves L z = P e_j and then U y = z."""
    columns = []
    for e in np.eye(len(L)):             # e_1, e_2, e_3
        z = forward_substitution(L, P @ e)
        columns.append(back_substitution(U, z))
    return np.column_stack(columns)


def inverse_residual(A, X):
    """||I - A X||_inf, the largest absolute row sum of I - A X."""
    R = np.eye(len(A)) - A @ X
    return np.max(np.sum(np.abs(R), axis=1))


# ---------------------------------------------------------------------------
# 5. P5: power method
# ---------------------------------------------------------------------------

def power_method(A, v, tol=TOL, max_iter=MAX_ITER):
    """Multiply by A and normalise until (lambda, v) is an eigenpair."""
    history = []
    for k in range(1, max_iter + 1):
        w = A @ v
        v = w / np.linalg.norm(w)
        lam = v @ A @ v                          # Rayleigh quotient
        r = np.linalg.norm(A @ v - lam * v)      # ||A v - lambda v||_2
        history.append(r)
        if r < tol:
            return Run((lam, v), r, k, "converged", history)
    return Run((lam, v), r, max_iter, "max_iter", history)


# ---------------------------------------------------------------------------
# 6. All 20 runs
# ---------------------------------------------------------------------------

DIRECT = {
    "Cramer": cramer,
    "Gaussian elimination": gaussian_elimination,
    "Gauss-Jordan": gauss_jordan,
}
ITERATIVE = {
    "Jacobi": jacobi_sweep,
    "Gauss-Seidel": gauss_seidel_sweep,
    "SOR": sor_sweep,
}


def run_all():
    """Return a list of (problem, method, Run) in the order of the CSV."""
    runs = []
    for name, (A, b) in SYSTEMS.items():
        for method, solve in DIRECT.items():
            x = solve(A, b)
            runs.append((name, method,
                         Run(x, residual(A, b, x), None, "completed", [])))
        for method, sweep in ITERATIVE.items():
            runs.append((name, method, iterate(sweep, A, b)))

    X = inverse_from_lu(*lu_factorization(B))
    runs.append(("P4", "LU factorization",
                 Run(X, inverse_residual(B, X), None, "completed", [])))
    runs.append(("P5", "Power method", power_method(C, V0)))
    return runs


# ---------------------------------------------------------------------------
# 7. CSV output
# ---------------------------------------------------------------------------

def digits(value):
    """15 significant digits. Adding 0.0 turns -0 into 0."""
    return f"{value + 0.0:.15g}"


def format_result(result):
    """x=..; y=..  for a vector, [row; row; row] for a matrix."""
    if isinstance(result, tuple):
        lam, v = result
        return f"lambda={digits(lam)}; v=[{' '.join(map(digits, v))}]"
    if result.ndim == 2:
        rows = (" ".join(map(digits, row)) for row in result)
        return f"[{'; '.join(rows)}]"
    return "; ".join(f"{name}={digits(value)}"
                     for name, value in zip("xyzw", result))


def write_csv(runs, path):
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["problem", "method", "result", "residual",
                         "updates", "status"])
        for problem, method, run in runs:
            updates = "" if run.updates is None else run.updates
            writer.writerow([problem, method, format_result(run.result),
                             f"{run.residual:.6e}", updates, run.status])


# ---------------------------------------------------------------------------
# 8. Printed output for the report
# ---------------------------------------------------------------------------

def print_runs(runs):
    print(f"{'problem':<8} {'method':<21} {'residual':<13} {'updates':<8} "
          f"status")
    for problem, method, run in runs:
        updates = "" if run.updates is None else run.updates
        print(f"{problem:<8} {method:<21} {run.residual:<13.6e} "
              f"{updates:<8} {run.status}")


def print_dominance():
    """Compare |a_ii| with the sum of the other |a_ij| in every row."""
    print("\nDiagonal entry against the rest of its row")
    for name, (A, _) in SYSTEMS.items():
        for i, row in enumerate(np.abs(A)):
            rest = np.sum(row) - row[i]
            verdict = "dominant" if row[i] > rest else "NOT dominant"
            print(f"{name} row {i + 1}: {row[i]:g} against {rest:g}  "
                  f"{verdict}")


def print_worked_steps():
    """The two calculations on P2 that are written out in the report."""
    A, b = SYSTEMS["P2"]

    print("\nGaussian elimination on P2")
    M = np.column_stack((A, b))
    for k in range(len(b) - 1):
        multipliers = eliminate_below(M, k)
        print(f"step {k + 1}, multipliers {np.round(multipliers, 6)}")
        print(np.round(M, 6))

    print("\nFirst Gauss-Seidel sweep on P2")
    x = gauss_seidel_sweep(A, b, np.zeros(3))
    print(f"x = {x[0]:.6f}, y = {x[1]:.6f}, z = {x[2]:.6f}, "
          f"residual r_1 = {residual(A, b, x):.6f}")


def print_matrix_results(runs):
    P, L, U = lu_factorization(B)
    X = runs[-2][2].result               # the last two runs are P4 and P5
    lam, v = runs[-1][2].result
    print("\nP4: P B = L U and the inverse X")
    for name, matrix in (("P", P), ("L", L), ("U", U), ("X", X)):
        print(f"{name} =\n{np.round(matrix, 6) + 0.0}")
    print(f"\nP5: lambda = {lam:.12f}, v = {np.round(v, 9)}")


def print_checks(runs):
    """Compare our answers with the built-in solvers."""
    print("\nLargest difference from NumPy (np.linalg)")
    for problem, method, run in runs:
        if problem in SYSTEMS:
            A, b = SYSTEMS[problem]
            exact, ours = np.linalg.solve(A, b), run.result
        elif problem == "P4":
            exact, ours = np.linalg.inv(B), run.result
        else:
            values, vectors = np.linalg.eigh(C)
            best = np.argmax(np.abs(values))
            exact = np.append(np.abs(vectors[:, best]), values[best])
            ours = np.append(np.abs(run.result[1]), run.result[0])
        print(f"{problem:<8} {method:<21} {np.max(np.abs(ours - exact)):.1e}")
    for name, (A, _) in SYSTEMS.items():
        print(f"det(A) on {name}: ours {determinant(A):g}, "
              f"NumPy {np.linalg.det(A):.12g}")


def main():
    runs = run_all()
    write_csv(runs, OUT_DIR / "results.csv")
    print_runs(runs)
    print_dominance()
    print_worked_steps()
    print_matrix_results(runs)
    print_checks(runs)


if __name__ == "__main__":
    main()
