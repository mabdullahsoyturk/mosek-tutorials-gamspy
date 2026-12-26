"""Base model for covering points in the plane with disks (facility-location/small_disks.py and disks.py)."""

import gamspy as gp
import numpy as np


class Disks:
    """k disks with free centers and radii R; S[i, j] = 1 forces point i into disk j."""

    def __init__(self, points, k):
        points = np.array(points)
        big_m = 4 * float(np.max(points.max(0) - points.min(0)))
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=range(len(points)), description="points")
        self.j = j = gp.Set(m, "j", records=range(k), description="disks")
        self.d = d = gp.Set(m, "d", records=["x", "y"], description="coordinates")
        P = gp.Parameter(m, "P", [i, d], records=points)
        self.R = gp.Variable(m, "R", domain=j, type="positive", description="radius")
        self.R.up[j] = big_m
        self.X = gp.Variable(m, "X", domain=[j, d], description="center")
        self.S = gp.Variable(m, "S", domain=[i, j], type="binary")
        q = gp.Variable(m, "q", domain=[i, j], type="positive")
        v = gp.Variable(m, "v", domain=[i, j, d])
        reach = gp.Equation(m, "reach", domain=[i, j])
        difference = gp.Equation(m, "difference", domain=[i, j, d])
        cone = gp.Equation(m, "cone", domain=[i, j])
        reach[i, j] = q[i, j] == self.R[j] + big_m * (1 - self.S[i, j])
        difference[i, j, d] = v[i, j, d] == P[i, d] - self.X[j, d]
        cone[i, j] = gp.Sum(d, gp.math.sqr(v[i, j, d])) <= gp.math.sqr(q[i, j])

    def cover_all(self):
        cover = gp.Equation(self.m, "cover", domain=self.i)
        cover[self.i] = gp.Sum(self.j, self.S[self.i, self.j]) >= 1

    def solve(self, sense, objective, problem="MIQCP"):
        model = gp.Model(
            self.m, "disks", equations=self.m.getEquations(), problem=problem, sense=sense, objective=objective
        )
        options = gp.Options(relative_optimality_gap=0, time_limit=600)
        model.solve(solver="CPLEX", options=options, solver_options={"threads": 2, "epint": 0, "eprhs": 1e-9})
        if model.status not in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer):
            raise RuntimeError(f"no solution: {model.status}")
        return model.objective_value
