"""Unit commitment with quadratic costs, ramps and minimum up and down times (unitcommitment/ucpMarimo.py, ucp.py).

The parser returns the minimum up times before the down times, but the notebook unpacks them in the opposite order, and
its loops end one period early. The published runs with 20 units and three days are repeated with these limits, up to a
gap of 0.3%. The run with 10 units and one day uses the limits as they are meant and is solved to optimality.
"""

import gamspy as gp
import numpy as np
from _data import DATA

PUBLISHED = {"basic": (1.019420094138e07, 1.027162588214e07), "outages": (1.023477931612e07, 1.033170236397e07)}
OUTAGES = list(  # units and hours drawn by the notebook with seed 0
    zip([12, 15, 0, 3, 3, 7, 9, 19, 18, 4], [17, 63, 70, 44, 51, 42, 30, 14, 25, 52])
)


def read(name, days=1):
    lines = [line.split() for line in (DATA / name).read_text().splitlines()]
    units = int(lines[2][1])
    demand = [float(v) for v in lines[10]] * days
    start = next(k for k, line in enumerate(lines) if line[0] == "ThermalSection") + 1
    rows = np.array([lines[start + 2 * k][:16] for k in range(units)], dtype=float)
    ramps = np.array([lines[start + 2 * k + 1][1:] for k in range(units)], dtype=float)
    return {
        "demand": demand,
        "a": rows[:, 1],
        "b": rows[:, 2],
        "c": rows[:, 3],
        "pmin": rows[:, 4],
        "pmax": rows[:, 5],
        "initial": rows[:, 6].astype(int),  # positive: hours on, negative: hours off
        "up": rows[:, 7].astype(int),
        "down": rows[:, 8].astype(int),
        "startup": rows[:, 13] * rows[:, 12].astype(int),
        "fixed": rows[:, 14],
        "p0": rows[:, 15],
        "ramp_up": np.maximum(ramps[:, 0], rows[:, 4]),
        "ramp_down": np.maximum(ramps[:, 1], rows[:, 4]),
    }


def limits(data, as_published):
    """Shortest runs of on and off hours, and hours that must pass from the start of the run in progress."""
    if as_published:
        return data["down"] - 1, data["up"] - 1, data["down"], data["up"]
    return data["up"], data["down"], data["up"], data["down"]


def commitment(data, as_published, gap, outages=None):
    units, hours = len(data["a"]), len(data["demand"])
    on_run, off_run, on_first, off_first = limits(data, as_published)
    longest = int(max(on_run.max(), off_run.max()))
    m = gp.Container()
    t = gp.Set(m, "t", records=range(hours + 1), description="hours, 0 is the initial state")
    i = gp.Set(m, "i", records=[f"unit{k}" for k in range(units)])
    w = gp.Set(m, "w", records=[f"w{k}" for k in range(1, longest + 1)], description="distance of two hours")
    s = gp.Alias(m, "s", w)

    def parameter(name, values):
        return gp.Parameter(m, name, i, records=np.array(values, dtype=float))

    demand = gp.Parameter(m, "demand", t, records=np.r_[0, data["demand"]])
    a, b, fixed, startup = (parameter(name, data[name]) for name in ("a", "b", "fixed", "startup"))
    pmin, pmax, up, down = (parameter(f"{name}_", data[name]) for name in ("pmin", "pmax", "ramp_up", "ramp_down"))
    shortest_on, shortest_off = parameter("shortest_on", on_run), parameter("shortest_off", off_run)

    p = gp.Variable(m, "p", domain=[i, t], type="positive", description="production")
    u = gp.Variable(m, "u", domain=[i, t], type="binary", description="unit is on")
    v = gp.Variable(m, "v", domain=[i, t], type="binary", description="unit is started")
    for k, state in enumerate(data["initial"]):
        unit = f"unit{k}"
        p.fx[unit, "0"], u.fx[unit, "0"] = data["p0"][k], int(state > 0)
        remaining = (on_first if state > 0 else off_first)[k] - abs(state)
        for h in range(1, min(remaining, hours) + 1):
            u.fx[unit, str(h)] = int(state > 0)
    for k, h in outages or []:
        u.fx[f"unit{k}", str(h)] = 0

    later = gp.Ord(t) > 1
    start = gp.Equation(m, "start", domain=[i, t])
    most = gp.Equation(m, "most", domain=[i, t])
    least = gp.Equation(m, "least", domain=[i, t])
    load = gp.Equation(m, "load", domain=t)
    ramp_up = gp.Equation(m, "ramp_up", domain=[i, t])
    ramp_down = gp.Equation(m, "ramp_down", domain=[i, t])
    no_short_on = gp.Equation(m, "no_short_on", domain=[i, w, s, t])
    no_short_off = gp.Equation(m, "no_short_off", domain=[i, w, s, t])
    start[i, t].where[later] = v[i, t] >= u[i, t] - u[i, t.lag(1)]
    most[i, t] = p[i, t] <= pmax[i] * u[i, t]
    least[i, t] = p[i, t] >= pmin[i] * u[i, t]
    load[t].where[later] = gp.Sum(i, p[i, t]) >= demand[t]
    ramp_up[i, t].where[later] = p[i, t] - p[i, t.lag(1)] <= up[i]
    ramp_down[i, t].where[later] = p[i, t.lag(1)] - p[i, t] <= down[i]
    inside = (gp.Ord(s) < gp.Ord(w)) & (gp.Ord(t) + gp.Ord(w) <= gp.Card(t))
    first, last, between = u[i, t], u[i, t.lead(gp.Ord(w))], u[i, t.lead(gp.Ord(s))]
    no_short_on[i, w, s, t].where[inside & (gp.Ord(w) <= shortest_on[i])] = first + last >= between
    no_short_off[i, w, s, t].where[inside & (gp.Ord(w) <= shortest_off[i])] = first + last <= between + 1

    production = a[i] * gp.math.sqr(p[i, t]) + b[i] * p[i, t]
    cost = gp.Sum(gp.Domain(i, t).where[later], production + fixed[i] * u[i, t] + startup[i] * v[i, t])
    model = gp.Model(
        m,
        "commitment",
        equations=m.getEquations(),
        problem="MIQCP",
        sense="MIN",
        objective=cost + float(data["c"].sum()) * hours,
    )
    options = gp.Options(relative_optimality_gap=gap, time_limit=600)
    model.solve(solver="CPLEX", options=options, solver_options={"threads": 2})
    return model.objective_value


def solve():
    out = {"objective": commitment(read("10_0_1_w.mod"), as_published=False, gap=0)}
    large = read("20_0_3_w.mod", days=3)
    for name, outages in (("basic", None), ("outages", OUTAGES)):
        lowest, highest = PUBLISHED[name]
        cost = commitment(large, as_published=True, gap=0.003, outages=outages)
        out[f"{name}_within_published_bounds"] = lowest <= cost <= highest
    return out


if __name__ == "__main__":
    print(solve())
