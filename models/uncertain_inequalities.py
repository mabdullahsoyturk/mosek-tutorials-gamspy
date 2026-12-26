"""Uncertain convex inequalities: exact form and two approximations (approx-uncertain-ineq/hard_uncertain.py).

minimize sum(x) such that log(sum_k exp((B[i, k] z - 1)' x)) <= 0 for all z in the box [-1, 1]^L and i = 1..100. The
exponential cones become exponentials. In the notebook the second approximation adds the term D'r with the sign that
only allows D'r = 0; this is kept, and the reference shows that the formula in the text has the same optimal value.
"""

from itertools import product

import gamspy as gp
from _data import load

ROWS, SIZE = 100, 100


class Uncertain:
    def __init__(self, entries, dimension):
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=range(ROWS), description="inequalities")
        self.j = j = gp.Set(m, "j", records=[f"x{n}" for n in range(SIZE)])
        self.k = k = gp.Set(m, "k", records=["first", "second"], description="terms of an inequality")
        self.z = z = gp.Set(m, "z", records=[f"z{n}" for n in range(dimension)], description="uncertain parameters")
        records = [(row, ("first", "second")[term], f"z{n}", f"x{col}", value) for row, term, n, col, value in entries]
        B = gp.Parameter(m, "B", [i, k, z, j], records=records)
        self.x = gp.Variable(m, "x", domain=j)
        self.total = gp.Variable(m, "total", description="sum of x")
        self.slope = gp.Variable(m, "slope", domain=[i, k, z], description="coefficient of the uncertain parameter")
        total_def = gp.Equation(m, "total_def")
        slope_def = gp.Equation(m, "slope_def", domain=[i, k, z])
        total_def[...] = self.total == gp.Sum(j, self.x[j])
        slope_def[i, k, z] = self.slope[i, k, z] == gp.Sum(j, B[i, k, z, j] * self.x[j])
        self.x.l[j] = 1 / SIZE

    def minimize(self):
        model = gp.Model(
            self.m,
            "uncertain",
            equations=self.m.getEquations(),
            problem="NLP",
            sense="MIN",
            objective=self.total,
        )
        model.solve(solver="CONOPT")
        return model.objective_value

    def exact(self):
        """One inequality for each vertex of the box."""
        m, i, k, z = self.m, self.i, self.k, self.z
        vertices = list(product((-1, 1), repeat=len(z)))
        v = gp.Set(m, "v", records=[f"v{n}" for n in range(len(vertices))], description="vertices of the box")
        side = gp.Parameter(
            m,
            "side",
            [v, z],
            records=[(f"v{n}", f"z{d}", s) for n, vertex in enumerate(vertices) for d, s in enumerate(vertex)],
        )
        valid = gp.Equation(m, "valid", domain=[i, v])
        valid[i, v] = gp.Sum(k, gp.math.exp(gp.Sum(z, side[v, z] * self.slope[i, k, z]) - self.total)) <= 1
        return self.minimize()

    def approximation(self, scaled):
        m, i, k, z = self.m, self.i, self.k, self.z
        side = gp.Set(m, "side", records=["upper", "lower"], description="z <= 1 and -z <= 1")
        u = gp.Variable(m, "u", domain=[i, side, z], type="positive")
        V = gp.Variable(m, "V", domain=[i, k, side, z], type="positive")
        r = gp.Variable(m, "r", domain=[i, z], type="positive")
        scale = gp.Variable(m, "scale", domain=i, type="positive", description="1 + d'r")
        scale_def = gp.Equation(m, "scale_def", domain=i)
        nominal = gp.Equation(m, "nominal", domain=i)
        dual = gp.Equation(m, "dual", domain=[i, k, z])
        scale.lo[i] = 1
        scale.l[i] = 1
        if not scaled:
            r.fx[i, z] = 0
        scale_def[i] = scale[i] == 1 + 2 * gp.Sum(z, r[i, z])
        bound = gp.Sum((side, z), V[i, k, side, z] + u[i, side, z]) - self.total
        nominal[i] = gp.Sum(k, gp.math.exp(bound / scale[i])) <= 1
        covered = V[i, k, "upper", z] - V[i, k, "lower", z] + u[i, "upper", z] - u[i, "lower", z]
        dual[i, k, z] = self.slope[i, k, z] <= covered if scaled else self.slope[i, k, z] == covered
        return self.minimize()


def solve():
    data = load("uncertain_inequalities")
    out = {"exact": [], "approximation_1": [], "approximation_2": []}
    for size in range(1, 5):
        entries = data[str(size)]
        out["exact"].append(Uncertain(entries, size).exact())
        out["approximation_1"].append(Uncertain(entries, size).approximation(scaled=False))
        out["approximation_2"].append(Uncertain(entries, size).approximation(scaled=True))
    return {"objective": out["exact"][-1]} | out


if __name__ == "__main__":
    print(solve())
