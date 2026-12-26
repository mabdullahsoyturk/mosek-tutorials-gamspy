"""Geometric programs in log-space (gp-toolbox/gptoolbox.py)."""

import gamspy as gp
import numpy as np


def solve_gp(names, objective, constraints):
    """min objective(x) subject to posynomials <= 1 and x > 0.

    A posynomial is a list of monomials (coefficient, {variable: exponent}). With x = exp(y) the logarithm of every
    posynomial is convex; the tutorial writes it with exponential cones.
    """
    posynomials = [objective, *constraints]
    monomials = [(q, c, powers) for q, terms in enumerate(posynomials) for c, powers in terms]
    m = gp.Container()
    j = gp.Set(m, "j", records=list(names), description="variables")
    q = gp.Set(m, "q", records=range(len(posynomials)), description="posynomials, the first is the objective")
    k = gp.Set(m, "k", records=range(len(monomials)), description="monomials")
    member = gp.Set(m, "member", [q, k], records=[(p, n) for n, (p, _, _) in enumerate(monomials)])
    single = gp.Set(m, "single", q, records=[p for p, terms in enumerate(posynomials) if len(terms) == 1])
    a = gp.Parameter(m, "a", [k, j], records=[(n, v, e) for n, (_, _, w) in enumerate(monomials) for v, e in w.items()])
    log_c = gp.Parameter(m, "log_c", k, records=[(n, np.log(c)) for n, (_, c, _) in enumerate(monomials)])

    y = gp.Variable(m, "y", domain=j, description="logarithm of x")
    t = gp.Variable(m, "t", description="logarithm of the objective")
    exponent = log_c[k] + gp.Sum(j, a[k, j] * y[j]) - t.where[member["0", k]]

    linear = gp.Equation(m, "linear", domain=q, description="posynomials with one term")
    convex = gp.Equation(m, "convex", domain=q)
    linear[single[q]] = gp.Sum(member[q, k], exponent) <= 0
    convex[q].where[~single[q]] = gp.Sum(member[q, k], gp.math.exp(exponent)) <= 1

    equations = ([linear] if len(single) else []) + ([convex] if len(single) < len(posynomials) else [])
    model = gp.Model(m, "geometric", equations=equations, problem="NLP", sense="MIN", objective=t)
    model.solve(solver="CONOPT")
    if model.status == gp.ModelStatus.Unbounded:
        return {"status": "no optimal solution"}
    x = np.exp(y.toDense())
    return {"status": "optimal", "objective": float(np.exp(model.objective_value)), "x": dict(zip(names, x.tolist()))}
