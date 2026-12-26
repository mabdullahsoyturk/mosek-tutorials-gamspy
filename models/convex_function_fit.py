"""Least-squares fit of a convex piecewise-linear function to 200 points (pwl-convex-approximation)."""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    data = load("convex_function")
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(data["y"])), description="points")
    j = gp.Alias(m, "j", i)
    d = gp.Set(m, "d", records=range(2), description="coordinates")
    X = gp.Parameter(m, "X", [i, d], records=np.array(data["X"]))
    y = gp.Parameter(m, "y", i, records=np.array(data["y"]))
    t = gp.Variable(m, "t", domain=i, description="value of the function at the point")
    s = gp.Variable(m, "s", domain=[i, d], description="subgradient at the point")

    convex = gp.Equation(m, "convex", domain=[i, j], description="the tangent at j lies below the value at i")
    convex[i, j].where[~i.sameAs(j)] = t[i] >= t[j] + gp.Sum(d, s[j, d] * (X[i, d] - X[j, d]))
    model = gp.Model(
        m, "fit", equations=[convex], problem="QCP", sense="MIN", objective=gp.Sum(i, gp.math.sqr(t[i] - y[i]))
    )
    model.solve(solver="CPLEX", solver_options={"threads": 2})
    return {"objective": model.objective_value, "values": t.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
