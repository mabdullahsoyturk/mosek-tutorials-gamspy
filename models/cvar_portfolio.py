"""Portfolios with minimal CVaR, log-exponential and higher-moment risk (stochastic-risk/stochastic-risk-measures.py).

100 stocks, 2000 scenarios of 10-day returns. The exponential cones of the tutorial become smooth
constraints. Its power cones are described by tangents, which are added to an LP until the norm is exact.
With the exponent 5.9 of the tutorial the best norm is zero: the portfolio minimizes the largest loss. A run with
exponent 2 is added, where this is not the case.
"""

from itertools import islice

import gamspy as gp
import numpy as np
from _prices_file import fetch

STOCKS, SCENARIOS = 100, 2000
ALPHA = 0.9
MIN_RETURN = 0.005
Q = 5.9
SCALE = 100  # returns and losses are measured in percent


def returns():
    with open(fetch("allPrices.txt")) as f:
        prices = np.array([line.split(",")[: SCENARIOS + 10] for line in islice(f, STOCKS)], dtype=float)
    return (prices[:, 10:] - prices[:, :-10]) / prices[:, :-10]


def solve():
    r = returns()
    m = gp.Container()
    j = gp.Set(m, "j", records=range(SCENARIOS), description="scenarios")
    i = gp.Set(m, "i", records=range(STOCKS), description="stocks")
    R = gp.Parameter(m, "R", [i, j], records=SCALE * r)
    mean = gp.Parameter(m, "mean", i, records=SCALE * r.mean(axis=1))
    x = gp.Variable(m, "x", domain=i, type="positive", description="invested share")
    w = gp.Variable(m, "w", domain=j, type="positive", description="loss above eta")
    eta = gp.Variable(m, "eta")
    t = gp.Variable(m, "t")

    excess = gp.Equation(m, "excess", domain=j)
    reward = gp.Equation(m, "reward")
    budget = gp.Equation(m, "budget")
    excess[j] = w[j] + gp.Sum(i, R[i, j] * x[i]) + eta >= 0
    reward[...] = gp.Sum(i, mean[i] * x[i]) >= SCALE * MIN_RETURN
    budget[...] = gp.Sum(i, x[i]) <= 1
    linear = [excess, reward, budget]

    cvar = gp.Model(
        m,
        "cvar",
        equations=linear,
        problem="LP",
        sense="MIN",
        objective=eta + gp.Sum(j, w[j]) / (SCENARIOS * (1 - ALPHA)),
    )
    cvar.solve(solver="CPLEX", solver_options={"threads": 2, "lpmethod": 4})
    out = {"cvar": cvar.objective_value / SCALE}

    v = gp.Variable(m, "v", domain=j, type="positive")
    log_exp = gp.Equation(m, "log_exp", domain=j)
    mean_exp = gp.Equation(m, "mean_exp", description="t >= log(mean(exp(w)))")
    log_exp[j] = v[j] >= gp.math.exp((w[j] - t) / SCALE)
    mean_exp[...] = gp.Sum(j, v[j]) <= SCENARIOS
    t.l[...] = gp.Smax(j, w.l[j])
    risk = eta + t / (1 - ALPHA)
    model = gp.Model(
        m, "log_exp_cr", equations=[*linear, log_exp, mean_exp], problem="NLP", sense="MIN", objective=risk
    )
    model.solve(solver="CONOPT")
    out["log_exp_cr"] = model.objective_value / SCALE

    t.lo[...] = 0
    u = gp.Variable(m, "u", type="positive")
    root = gp.Equation(m, "root")
    cone = gp.Equation(m, "cone", description="t >= (mean(w^2))^(1/2)")
    root[...] = u == SCENARIOS**0.5 * t
    cone[...] = gp.Sum(j, gp.math.sqr(w[j])) <= gp.math.sqr(u)
    model = gp.Model(m, "hmcr_2", equations=[*linear, root, cone], problem="QCP", sense="MIN", objective=risk)
    model.solve(solver="CPLEX", solver_options={"threads": 2, "barqcpepcomp": 1e-10})
    out["hmcr_q=2"] = model.objective_value / SCALE

    # v >= t (w / t)^q is homogeneous in (v, w, t); its tangent at the ratio g = w / t is linear
    c = gp.Set(m, "c", records=range(50), description="tangents")
    active = gp.Set(m, "active", [j, c])
    ratio = gp.Parameter(m, "ratio", [j, c])
    power = gp.Parameter(m, "power", [j, c])
    tangent = gp.Equation(m, "tangent", domain=[j, c])
    norm = gp.Equation(m, "norm", description="t >= (mean(w^q))^(1/q)")
    tangent[active[j, c]] = v[j] >= Q * power[j, c] * w[j] - (Q - 1) * power[j, c] * ratio[j, c] * t
    norm[...] = gp.Sum(j, v[j]) <= SCENARIOS * t
    model = gp.Model(m, "hmcr", equations=[*linear, tangent, norm], problem="LP", sense="MIN", objective=risk)
    ratios = [[0.7, 1.0, 1.5, 2.2, 3.0] for _ in range(SCENARIOS)]
    for _ in range(40):
        rows = [(a, k, g) for a, gs in enumerate(ratios) for k, g in enumerate(gs)]
        active.setRecords([(a, k) for a, k, _ in rows])
        ratio.setRecords(rows)
        power.setRecords([(a, k, g ** (Q - 1)) for a, k, g in rows])
        model.solve(solver="CPLEX", solver_options={"threads": 2})
        scale = max(t.toValue(), 1e-9)
        reached = w.toDense() / scale
        missing = reached**Q - v.toDense() / scale
        if missing.sum() < 1e-6 * SCENARIOS:
            break
        for a in np.flatnonzero(missing > 1e-7):
            ratios[a].append(float(reached[a]))
    out["hmcr"] = model.objective_value / SCALE
    return {"objective": out["cvar"]} | out


if __name__ == "__main__":
    print(solve())
