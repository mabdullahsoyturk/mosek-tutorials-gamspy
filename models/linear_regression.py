"""Linear regression with six penalty functions of the residuals (regression/regression.py)."""

import gamspy as gp
from _data import load
from _regression import Regression
from least_squares import least_squares


def absolute_bounds(lse, bound):
    """bound[i] >= |r[i]|."""
    above = gp.Equation(lse.m, "above", domain=lse.i)
    below = gp.Equation(lse.m, "below", domain=lse.i)
    above[lse.i] = bound >= lse.r[lse.i]
    below[lse.i] = bound >= -lse.r[lse.i]


def deadzone(X, y, a):
    """Sum of max(0, |r| - a); a = 0 gives the 1-norm."""
    lse = Regression(X, y)
    t = gp.Variable(lse.m, "t", domain=lse.i, type="positive")
    absolute_bounds(lse, t[lse.i] + a)
    return lse.solve(gp.Sum(lse.i, t[lse.i]))


def largest_residuals(X, y, k):
    """Sum of the k largest |r|; k = 1 gives the minmax (Chebyshev) approximation."""
    lse = Regression(X, y)
    s = gp.Variable(lse.m, "s")
    u = gp.Variable(lse.m, "u", domain=lse.i, type="positive")
    absolute_bounds(lse, s + u[lse.i])
    return lse.solve(k * s + gp.Sum(lse.i, u[lse.i]))


def p_norm(X, y, p):
    """min ||r||_p for p > 1; the power cone of the tutorial is replaced by the smooth function sum |r|^p."""
    lse = Regression(X, y)
    a = gp.Variable(lse.m, "a", domain=lse.i, type="positive")
    absolute_bounds(lse, a[lse.i])
    out = lse.solve(gp.Sum(lse.i, gp.math.rpower(a[lse.i] + 1e-12, p)), "NLP", "CONOPT")
    return out | {"objective": out["objective"] ** (1 / p)}


def solve():
    data = load("regression")
    X, y = data["X"], data["y"]
    out = {
        "l2": least_squares(X, y),
        "l1": deadzone(X, y, 0),
        "p=2": p_norm(X, y, 2),
        "p=3": p_norm(X, y, 3),
        "deadzone": deadzone(X, y, 0.05),
        "minmax": largest_residuals(X, y, 1),
        "largest_20": largest_residuals(X, y, 20),
    }
    return {"objective": out["l2"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
