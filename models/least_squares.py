"""Least-squares fit of a cubic polynomial (leastsquares/regression-leastsquares.py)."""

import gamspy as gp
from _data import load
from _regression import Regression, powers


def least_squares(X, y):
    """min t with t >= ||X w - y||_2."""
    lse = Regression(X, y)
    t = gp.Variable(lse.m, "t", type="positive")
    norm = gp.Equation(lse.m, "norm")
    norm[...] = gp.Sum(lse.i, gp.math.sqr(lse.r[lse.i])) <= gp.math.sqr(t)
    return lse.solve(t, "QCP", "CPLEX", barqcpepcomp=1e-11)


def solve():
    data = load("polynomials")["lse"]
    return least_squares(powers(data["x"], 4), data["y"])


if __name__ == "__main__":
    print(solve())
