"""Assignment of workers to patients: least cost, then affinity within a budget (hierarchical-model/hierarchical.py)."""

import gamspy as gp
import numpy as np
from _data import load

ALPHAS = [round(0.05 * k, 2) for k in range(11)]


def solve():
    data = load("hierarchical")
    m = gp.Container()
    w = gp.Set(m, "w", records=range(10), description="workers")
    p = gp.Set(m, "p", records=range(10), description="patients")
    cost = gp.Parameter(m, "cost", [w, p], records=np.array(data["cost"]))
    affinity = gp.Parameter(m, "affinity", [w, p], records=np.array(data["affinity"]))
    budget = gp.Parameter(m, "budget")
    x = gp.Variable(m, "x", domain=[w, p], type="binary")

    one_worker = gp.Equation(m, "one_worker", domain=p)
    one_patient = gp.Equation(m, "one_patient", domain=w)
    within_budget = gp.Equation(m, "within_budget")
    one_worker[p] = gp.Sum(w, x[w, p]) == 1
    one_patient[w] = gp.Sum(p, x[w, p]) == 1
    total_cost = gp.Sum((w, p), cost[w, p] * x[w, p])
    within_budget[...] = total_cost <= budget

    options = gp.Options(relative_optimality_gap=0)
    cheapest = gp.Model(
        m, "cheapest", equations=[one_worker, one_patient], problem="MIP", sense="MIN", objective=total_cost
    )
    cheapest.solve(solver="CPLEX", options=options)
    lowest = cheapest.objective_value
    best = gp.Model(
        m,
        "best",
        equations=[one_worker, one_patient, within_budget],
        problem="MIP",
        sense="MAX",
        objective=gp.Sum((w, p), affinity[w, p] * x[w, p]),
    )
    affinities = []
    for alpha in ALPHAS:
        budget[...] = (1 + alpha) * lowest + 1e-7
        best.solve(solver="CPLEX", options=options)
        affinities.append(best.objective_value)
    return {"objective": lowest, "affinity": affinities}


if __name__ == "__main__":
    print(solve())
