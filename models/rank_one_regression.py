"""Sparse regression with ridge and lasso terms and at most 51 of 64 predictors (rank-one-regression).

beta[j] = 0 or z[j] = 1 is modeled with special ordered sets, so no big-M value is needed. The diabetes data, their
squares and products were rebuilt from the copy in scikit-learn instead of the archive downloaded by the notebook.

The notebook writes the condition as one disjunction over whole vectors: all z are 1 or all beta are 0. Only beta = 0 is
left then, and its objective 2621009.1244 is the sum of squares of y.
"""

import gamspy as gp
import numpy as np
from _data import load

RIDGE = 5
LASSO = 1
PREDICTORS = 0.8 * 64


def solve():
    data = load("diabetes")
    X, y = np.array(data["X"]), np.array(data["y"])
    m = gp.Container()
    j = gp.Set(m, "j", records=range(X.shape[1]), description="predictors")
    k = gp.Set(m, "k", records=range(X.shape[1]), description="components")
    pair = gp.Set(m, "pair", records=["beta", "off"])
    # ||y - X beta||^2 + ridge ||beta||^2 = y'y - 2 y'X beta + ||L' beta||^2
    L = gp.Parameter(m, "L", [j, k], records=np.linalg.cholesky(X.T @ X + RIDGE * np.eye(X.shape[1])))
    c = gp.Parameter(m, "c", j, records=-2 * X.T @ y)
    u = gp.Variable(m, "u", domain=j, type="positive", description="absolute value of beta")
    z = gp.Variable(m, "z", domain=j, type="binary", description="predictor may be used")
    f = gp.Variable(m, "f", domain=k)
    s = gp.Variable(m, "s", domain=[j, pair], type="sos1", description="beta and 1 - z, at most one is nonzero")
    s.lo[j, "beta"] = -gp.SpecialValues.POSINF
    beta = s[j, "beta"]

    factor = gp.Equation(m, "factor", domain=k)
    above = gp.Equation(m, "above", domain=j)
    below = gp.Equation(m, "below", domain=j)
    off = gp.Equation(m, "off", domain=j)
    count = gp.Equation(m, "count")
    factor[k] = f[k] == gp.Sum(j, L[j, k] * beta)
    above[j] = u[j] >= beta
    below[j] = u[j] >= -beta
    off[j] = s[j, "off"] == 1 - z[j]
    count[...] = gp.Sum(j, z[j]) <= PREDICTORS

    objective = float(y @ y) + gp.Sum(j, c[j] * beta + LASSO * u[j]) + gp.Sum(k, gp.math.sqr(f[k]))
    model = gp.Model(m, "sparse", equations=m.getEquations(), problem="MIQCP", sense="MIN", objective=objective)
    options = gp.Options(relative_optimality_gap=1e-6, time_limit=120)
    model.solve(solver="CPLEX", options=options, solver_options={"threads": 2})
    return {
        "objective": model.objective_value,
        "predictors": int((np.abs(s.toDense()[:, 0]) > 1e-6).sum()),
        "without_predictors": float(y @ y),
    }


if __name__ == "__main__":
    print(solve())
