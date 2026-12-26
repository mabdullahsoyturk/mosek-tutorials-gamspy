"""Robust regression with the Huber loss compared to least squares (leastsquares/regression-leastsquares.py)."""

import gamspy as gp
from _data import load
from _regression import Regression, powers
from least_squares import least_squares


def huber(X, y, threshold):
    """Residuals are split in u + v; u <= threshold is charged quadratically and v linearly."""
    lse = Regression(X, y)
    m, i, r = lse.m, lse.i, lse.r
    u = gp.Variable(m, "u", domain=i, type="positive")
    v = gp.Variable(m, "v", domain=i, type="positive")
    u.up[i] = threshold
    above = gp.Equation(m, "above", domain=i)
    below = gp.Equation(m, "below", domain=i)
    above[i] = u[i] + v[i] >= r[i]
    below[i] = u[i] + v[i] >= -r[i]
    loss = gp.Sum(i, gp.math.sqr(u[i]) + 2 * threshold * v[i])
    return lse.solve(loss, "QCP", "CPLEX", barepcomp=1e-11)


def solve():
    data = load("polynomials")["huber"]
    X = powers(data["x"], 4)
    robust = huber(X, data["y"], 5 * 0.005)
    return robust | {"least_squares": least_squares(X, data["y"])}


if __name__ == "__main__":
    print(solve())
