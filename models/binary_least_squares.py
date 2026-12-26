"""Binary least squares as a mixed-integer cone problem (binary-quadratic/bls.py), 30 rows and 20 columns."""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    data = load("binary_least_squares")
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(data["b"])))
    j = gp.Set(m, "j", records=range(len(data["A"][0])))
    A = gp.Parameter(m, "A", [i, j], records=np.array(data["A"]))
    b = gp.Parameter(m, "b", i, records=np.array(data["b"]))
    x = gp.Variable(m, "x", domain=j, type="binary")
    r = gp.Variable(m, "r", domain=i)
    t = gp.Variable(m, "t", type="positive")
    residual = gp.Equation(m, "residual", domain=i)
    cone = gp.Equation(m, "cone")
    residual[i] = r[i] == gp.Sum(j, A[i, j] * x[j]) - b[i]
    cone[...] = gp.Sum(i, gp.math.sqr(r[i])) <= gp.math.sqr(t)
    model = gp.Model(m, "bls", equations=[residual, cone], problem="MIQCP", sense="MIN", objective=t)
    options = gp.Options(relative_optimality_gap=0, time_limit=300)
    model.solve(solver="CPLEX", options=options, solver_options={"threads": 2})
    return {"objective": model.objective_value, "x": np.rint(x.toDense()).astype(int).tolist()}


if __name__ == "__main__":
    print(solve())
