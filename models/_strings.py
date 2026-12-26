"""Weights connected by strings: the instances of the tutorial and the primal and dual models (equilibrium)."""

import gamspy as gp
import numpy as np

GRAVITY = 9.81


def chain(n, length):
    return {(i, i + 1): length for i in range(n - 1)}


INSTANCES = {  # weights, string lengths, fixed points
    "small": ([0.0, 1.1, 0.0], {(0, 1): 1.0, (1, 2): 2.0, (0, 2): 5.0}, {0: (0.0, 1.0), 2: (2.0, 1.3)}),
    "network": (
        [0.0, 1.1, 2.2, 0.0, 2.1, 2.2, 0.2],
        {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (1, 4): 1.0, (4, 5): 0.3, (5, 2): 1.0, (5, 6): 0.5, (1, 3): 8.0},
        {0: (0.0, 1.0), 3: (2.0, 1.0)},
    ),
    "six_weights": ([1.0] * 6, chain(6, 1.0), {0: (0.0, 10.0), 5: (3.0, 8.0)}),
    "suspended": ([1.0] * 20, chain(20, 0.09) | {(5, 14): 0.3}, {0: (0.0, 1.0), 13: (0.5, 0.9), 17: (0.7, 1.1)}),
    "catenary": ([1.0] * 1000, chain(1000, 0.001), {0: (0.0, 1.0), 999: (0.7, 1.0)}),
}


class Strings:
    def __init__(self, weights, lengths, fixed):
        self.m = m = gp.Container()
        self.i = i = gp.Set(m, "i", records=range(len(weights)), description="points")
        self.d = d = gp.Set(m, "d", records=["x", "y"], description="coordinates")
        self.s = s = gp.Set(m, "s", records=[f"{a}_{b}" for a, b in lengths], description="strings")
        self.fixed = gp.Set(m, "fixed", i, records=list(fixed))
        self.weight = gp.Parameter(m, "weight", i, records=np.array(weights))
        self.length = gp.Parameter(m, "length", s, records=np.array(list(lengths.values())))
        ends = [(f"{a}_{b}", v, sign) for a, b in lengths for v, sign in ((a, 1), (b, -1))]
        self.incidence = gp.Parameter(m, "incidence", [s, i], records=ends)
        self.position = gp.Parameter(
            m, "position", [i, d], records=[(k, c, v) for k, xy in fixed.items() for c, v in zip("xy", xy)]
        )

    def equilibrium(self, stiffness=None):
        """Lowest potential energy; with a stiffness the strings are springs that can be stretched."""
        m, i, d, s = self.m, self.i, self.d, self.s
        x = gp.Variable(m, "x", domain=[i, d], description="coordinates of the points")
        x.fx[i, d].where[self.fixed[i]] = self.position[i, d]
        v = gp.Variable(m, "v", domain=[s, d], description="difference of the end points")
        r = gp.Variable(m, "r", domain=s, type="positive", description="largest distance of the end points")
        stretch = gp.Variable(m, "stretch", domain=s, type="positive")
        if stiffness is None:
            stretch.fx[s] = 0
        difference = gp.Equation(m, "difference", domain=[s, d])
        reach = gp.Equation(m, "reach", domain=s)
        cone = gp.Equation(m, "cone", domain=s)
        difference[s, d] = v[s, d] == gp.Sum(i.where[self.incidence[s, i]], self.incidence[s, i] * x[i, d])
        reach[s] = r[s] == self.length[s] + stretch[s]
        cone[s] = gp.Sum(d, gp.math.sqr(v[s, d])) <= gp.math.sqr(r[s])
        energy = GRAVITY * gp.Sum(i, self.weight[i] * x[i, "y"])
        if stiffness is not None:
            energy += stiffness / 2 * gp.Sum(s, gp.math.sqr(stretch[s]))
        model = gp.Model(
            m, "strings", equations=[difference, reach, cone], problem="QCP", sense="MIN", objective=energy
        )
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        return {"objective": model.objective_value, "x": x.toDense().tolist()}

    def forces(self):
        """Dual problem: tensions y >= ||v|| that balance the weights."""
        m, i, d, s = self.m, self.i, self.d, self.s
        y = gp.Variable(m, "y", domain=s, type="positive", description="tension")
        v = gp.Variable(m, "v", domain=[s, d], description="force along the string")
        z = gp.Variable(m, "z", domain=[i, d], description="force in the fixed points")
        z.fx[i, d].where[~self.fixed[i]] = 0
        cone = gp.Equation(m, "cone", domain=s)
        balance = gp.Equation(m, "balance", domain=[i, d])
        cone[s] = gp.Sum(d, gp.math.sqr(v[s, d])) <= gp.math.sqr(y[s])
        load = GRAVITY * self.weight[i].where[d.sameAs("y")]
        balance[i, d] = gp.Sum(s.where[self.incidence[s, i]], self.incidence[s, i] * v[s, d]) + load + z[i, d] == 0
        pull = -gp.Sum(s, self.length[s] * y[s]) - gp.Sum((i, d), self.position[i, d] * z[i, d])
        model = gp.Model(m, "forces", equations=[cone, balance], problem="QCP", sense="MAX", objective=pull)
        model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-10})
        return {"objective": model.objective_value, "tension": y.toDense().tolist()}
