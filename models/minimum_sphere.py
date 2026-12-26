"""Smallest sphere that encloses a set of points, primal and dual (minimum-ellipsoid/minimum-ellipsoid.py)."""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    points = np.array(load("sphere")["points"])
    m = gp.Container()
    k = gp.Set(m, "k", records=range(len(points)), description="points")
    d = gp.Set(m, "d", records=range(points.shape[1]), description="coordinates")
    P = gp.Parameter(m, "P", [k, d], records=points)
    options = {"barqcpepcomp": 1e-11}

    r = gp.Variable(m, "r", type="positive", description="radius")
    center = gp.Variable(m, "center", domain=d)
    v = gp.Variable(m, "v", domain=[k, d], description="difference between the center and a point")
    difference = gp.Equation(m, "difference", domain=[k, d])
    inside = gp.Equation(m, "inside", domain=k)
    difference[k, d] = v[k, d] == center[d] - P[k, d]
    inside[k] = gp.Sum(d, gp.math.sqr(v[k, d])) <= gp.math.sqr(r)
    primal = gp.Model(m, "primal", equations=[difference, inside], problem="QCP", sense="MIN", objective=r)
    primal.solve(solver="CPLEX", solver_options=options)

    z = gp.Variable(m, "z", domain=k, type="positive")
    Y = gp.Variable(m, "Y", domain=[k, d])
    convex = gp.Equation(m, "convex")
    balance = gp.Equation(m, "balance", domain=d)
    cone = gp.Equation(m, "cone", domain=k)
    convex[...] = gp.Sum(k, z[k]) == 1
    balance[d] = gp.Sum(k, Y[k, d]) == 0
    cone[k] = gp.Sum(d, gp.math.sqr(Y[k, d])) <= gp.math.sqr(z[k])
    dual = gp.Model(
        m,
        "dual",
        equations=[convex, balance, cone],
        problem="QCP",
        sense="MAX",
        objective=gp.Sum((k, d), P[k, d] * Y[k, d]),
    )
    dual.solve(solver="CPLEX", solver_options=options)
    return {"objective": primal.objective_value, "center": center.toDense().tolist(), "dual": dual.objective_value}


if __name__ == "__main__":
    print(solve())
