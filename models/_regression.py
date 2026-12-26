"""Sets, data and residual variable shared by the regression models."""

import gamspy as gp
import numpy as np


class Regression:
    """r = X w - y with free w."""

    def __init__(self, X, y):
        X, y = np.array(X, dtype=float), np.array(y, dtype=float)
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=range(X.shape[0]))
        self.j = j = gp.Set(m, "j", records=range(X.shape[1]))
        self.X = gp.Parameter(m, "X", [i, j], records=X)
        self.y = gp.Parameter(m, "y", i, records=y)
        self.w = gp.Variable(m, "w", domain=j)
        self.r = gp.Variable(m, "r", domain=i)
        self.residual = gp.Equation(m, "residual", domain=i)
        self.residual[i] = self.r[i] == gp.Sum(j, self.X[i, j] * self.w[j]) - self.y[i]

    def solve(self, objective, problem="LP", solver=None, **options):
        model = gp.Model(
            self.m,
            f"regression_{problem}",
            equations=self.m.getEquations(),
            problem=problem,
            sense="MIN",
            objective=objective,
        )
        model.solve(solver=solver, solver_options=options or None)
        return {"objective": model.objective_value, "w": self.w.toDense().tolist()}


def powers(x, degree):
    return [[t**k for k in range(degree)] for t in x]
