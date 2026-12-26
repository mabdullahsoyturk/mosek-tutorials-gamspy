"""Polynomial least squares with lasso and ridge regularization (leastsquares/regression-leastsquares.py).

The notebook runs the lasso for five values of lambda1. The ridge penalty is defined there but not used; one run with it
is added here.
"""

import gamspy as gp
from _data import load
from _regression import Regression, powers

LAMBDAS = [0.1, 0.01, 0.001, 0.0001, 0.00001]


def regularized(X, y, lambda1, lambda2):
    """min ||X w - y||^2 + lambda1 ||w||_1 + lambda2 ||w||^2."""
    lse = Regression(X, y)
    m, i, j, w = lse.m, lse.i, lse.j, lse.w
    p = gp.Variable(m, "p", domain=j, type="positive", description="absolute value of w")
    above = gp.Equation(m, "above", domain=j)
    below = gp.Equation(m, "below", domain=j)
    above[j] = p[j] >= w[j]
    below[j] = p[j] >= -w[j]
    loss = gp.Sum(i, gp.math.sqr(lse.r[i]))
    penalty = lambda1 * gp.Sum(j, p[j]) + lambda2 * gp.Sum(j, gp.math.sqr(w[j]))
    return lse.solve(loss + penalty, "QCP", "CPLEX", barepcomp=1e-11)


def solve():
    data = load("polynomials")["lasso"]
    X = powers(data["x"], 15)
    values = [regularized(X, data["y"], lambda1, 0)["objective"] for lambda1 in LAMBDAS]
    ridge = regularized(X, data["y"], 0, 0.001)["objective"]
    return {"objective": values[-1], "lasso": values, "ridge": ridge}


if __name__ == "__main__":
    print(solve())
