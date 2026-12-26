"""Distributionally robust portfolio model shared by the simulations of dist-robust-portfolio."""

import gamspy as gp
import numpy as np

SLOPES, INTERCEPTS = (-1, -51), (10, -40)  # loss + 10 CVaR as a maximum of two linear functions
RADII = [n * 10.0**e for e in (-3, -2, -1) for n in range(1, 10)]


class RobustPortfolio:
    """min radius * lam + mean(s): worst expected cost over a Wasserstein ball around the samples."""

    def __init__(self, samples, assets):
        self.m = m = gp.Container()
        i = gp.Set(m, "i", records=range(samples), description="samples")
        a = gp.Set(m, "a", records=[f"asset{n}" for n in range(1, assets + 1)])
        k = gp.Set(m, "k", records=["k1", "k2"], description="pieces of the cost")
        self.returns = gp.Parameter(m, "returns", [i, a])
        self.radius = gp.Parameter(m, "radius")
        slope = gp.Parameter(m, "slope", k, records=np.array(SLOPES, dtype=float))
        intercept = gp.Parameter(m, "intercept", k, records=np.array(INTERCEPTS, dtype=float))
        self.x = x = gp.Variable(m, "x", domain=a, type="positive", description="weights")
        self.tau = tau = gp.Variable(m, "tau")
        s = gp.Variable(m, "s", domain=i)
        lam = gp.Variable(m, "lam")
        piece = gp.Equation(m, "piece", domain=[i, k])
        norm = gp.Equation(m, "norm", domain=[a, k])
        budget = gp.Equation(m, "budget")
        piece[i, k] = intercept[k] * tau + slope[k] * gp.Sum(a, self.returns[i, a] * x[a]) <= s[i]
        norm[a, k] = lam >= -slope[k] * x[a]
        budget[...] = gp.Sum(a, x[a]) == 1
        self.model = gp.Model(
            m,
            "robust",
            equations=m.getEquations(),
            problem="LP",
            sense="MIN",
            objective=self.radius * lam + gp.Sum(i, s[i]) / samples,
        )

    def set_data(self, returns):
        self.returns.setRecords(np.array(returns))

    def certificate(self, radius):
        self.radius[...] = radius
        self.model.solve(solver="CPLEX", solver_options={"threads": 1, "epopt": 1e-9, "eprhs": 1e-9})
        return self.model.objective_value

    def average_cost(self, returns):
        """Cost of the current portfolio on other samples."""
        gain, tau = np.array(returns) @ self.x.toDense(), self.tau.toValue()
        return float(np.maximum(-gain + 10 * tau, -51 * gain - 40 * tau).mean())
