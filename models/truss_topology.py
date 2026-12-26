"""Stiffest truss of a given volume under three load scenarios (truss-design/TrussTopology.py)."""

import gamspy as gp
import numpy as np

FORCES = [[0.0008, 1.0668, 0.2944], [0.0003, 0.0593, -1.3362], [-0.0006, -0.0956, 0.7143], [-1.0003, -0.8323, 1.6236]]
GEOMETRY = [[1, 0, 0.5, 0, 0], [0, 0, -0.5, -1, 0], [0, 0.5, 0, 0, 1], [0, 0.5, 0, 1, 0]]
MAX_VOLUME = 10


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="bars")
    j = gp.Set(m, "j", records=range(4), description="degrees of freedom of the nodes")
    k = gp.Set(m, "k", records=range(3), description="load scenarios")
    f = gp.Parameter(m, "f", [j, k], records=np.array(FORCES))
    b = gp.Parameter(m, "b", [j, i], records=np.array(GEOMETRY))
    tau = gp.Variable(m, "tau", type="positive", description="largest compliance")
    t = gp.Variable(m, "t", domain=i, type="positive", description="volume of the bar")
    s = gp.Variable(m, "s", domain=[i, k], description="tension")
    sigma = gp.Variable(m, "sigma", domain=[i, k], type="positive", description="bound on s^2 / (2 t)")

    cone = gp.Equation(m, "cone", domain=[i, k])
    compliance = gp.Equation(m, "compliance", domain=k)
    volume = gp.Equation(m, "volume")
    balance = gp.Equation(m, "balance", domain=[j, k])
    cone[i, k] = gp.math.sqr(s[i, k]) <= 2 * t[i] * sigma[i, k]
    compliance[k] = gp.Sum(i, sigma[i, k]) <= tau
    volume[...] = gp.Sum(i, t[i]) <= MAX_VOLUME
    balance[j, k] = gp.Sum(i, b[j, i] * s[i, k]) == f[j, k]

    model = gp.Model(m, "truss", equations=m.getEquations(), problem="QCP", sense="MIN", objective=tau)
    model.solve(solver="CPLEX", solver_options={"barqcpepcomp": 1e-11})
    return {"objective": model.objective_value, "volume": t.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
