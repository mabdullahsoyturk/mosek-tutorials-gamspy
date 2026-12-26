"""Energy-efficient assignment of radio channels to users, F-SPARC (f-sparc/fsparc.py).

The rate of a channel, B log2(1 + p / n), is concave in the power p. After the Charnes-Cooper transformation every
tangent of it is a linear constraint; tangents are added to a MIP at its solution until the rates are exact. The
tutorial writes the same set with exponential cones.
"""

import ast

import gamspy as gp
import numpy as np
from _data import DATA

SYSTEM_POWER = 10
BANDWIDTH = 1.25
MAX_POWER = 36


def read(name):
    text = (DATA / name).read_text()
    noise, demand = text.split("noise")[1].split("demand")
    return ast.literal_eval(noise.strip()), ast.literal_eval(demand.strip())


def fsparc(noise, demand):
    noise = np.array(noise)
    channels, users = len(noise), len(demand)
    m = gp.Container()
    c = gp.Set(m, "c", records=range(200), description="tangents")
    i = gp.Set(m, "i", records=range(channels), description="channels")
    j = gp.Set(m, "j", records=range(users), description="users")
    active = gp.Set(m, "active", [i, c])
    d = gp.Parameter(m, "d", j, records=np.array(demand))
    value = gp.Parameter(m, "value", [i, c], description="rate at the power of the tangent")
    slope = gp.Parameter(m, "slope", [i, c], description="derivative of the rate")
    point = gp.Parameter(m, "point", [i, c], description="power of the tangent")

    x = gp.Variable(m, "x", domain=[i, j], type="binary", description="channel is assigned to the user")
    # Charnes-Cooper transformation: t = 1 / total power, all other quantities are multiplied by t
    t = gp.Variable(m, "t")
    t.lo[...], t.up[...] = 1 / MAX_POWER, 1 / SYSTEM_POWER
    w = gp.Variable(m, "w", domain=[i, j], type="positive", description="t if the channel is assigned, otherwise 0")
    p = gp.Variable(m, "p", domain=[i, j], type="positive", description="scaled power")
    z = gp.Variable(m, "z", domain=[i, j], type="positive", description="scaled data rate")

    one_user = gp.Equation(m, "one_user", domain=i)
    power = gp.Equation(m, "power")
    link = gp.Equation(m, "link", domain=[i, j])
    on = gp.Equation(m, "on", domain=[i, j])
    shared = gp.Equation(m, "shared", domain=i)
    demanded = gp.Equation(m, "demanded", domain=j)
    rate = gp.Equation(m, "rate", domain=[i, j, c])
    one_user[i] = gp.Sum(j, x[i, j]) <= 1
    power[...] = SYSTEM_POWER * t + gp.Sum((i, j), p[i, j]) == 1
    link[i, j] = p[i, j] <= (MAX_POWER - SYSTEM_POWER) * w[i, j]
    on[i, j] = w[i, j] <= x[i, j] / SYSTEM_POWER
    shared[i] = gp.Sum(j, w[i, j]) <= t
    demanded[j] = gp.Sum(i, z[i, j]) >= d[j] * t
    tangent = value[i, c] * w[i, j] + slope[i, c] * (p[i, j] - point[i, c] * w[i, j])
    rate[i, j, c].where[active[i, c]] = z[i, j] <= tangent
    model = gp.Model(
        m, "fsparc", equations=m.getEquations(), problem="MIP", sense="MAX", objective=gp.Sum((i, j), z[i, j])
    )

    def capacity(q):
        return BANDWIDTH * np.log2(1 + q / noise)

    options = gp.Options(relative_optimality_gap=0, time_limit=300)
    points = [[q * n for q in (0, 1, 10, 100, 1000)] + list(np.geomspace(0.01, 26, 12)) for n in noise]
    for _ in range(60):
        rows = [(a, k, q) for a, qs in enumerate(points) for k, q in enumerate(qs)]
        active.setRecords([(a, k) for a, k, _ in rows])
        point.setRecords(rows)
        value.setRecords([(a, k, BANDWIDTH * np.log2(1 + q / noise[a])) for a, k, q in rows])
        slope.setRecords([(a, k, BANDWIDTH / np.log(2) / (noise[a] + q)) for a, k, q in rows])
        model.solve(solver="CPLEX", options=options, solver_options={"threads": 2, "epint": 0, "eprhs": 1e-9})
        scale = t.toValue()
        used = p.toDense().sum(axis=1) / scale
        excess = z.toDense().sum(axis=1) / scale - capacity(used)
        if excess.max() < 1e-7:
            break
        for a in np.flatnonzero(excess > 1e-8):
            points[a].append(float(used[a]))
    return {"objective": model.objective_value, "used_power": SYSTEM_POWER + float(used.sum())}


def solve():
    out = {name: fsparc(*read(f"random_{name}.txt")) for name in ("15_3_0.85", "10_2_0.75")}
    return {"objective": out["15_3_0.85"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
