"""Three small conic models that introduce the Fusion API (fusion-intro/fusion.py)."""

import gamspy as gp
import numpy as np
from _data import load


def solve():
    data = load("fusion")
    m = gp.Container()
    i = gp.Set(m, "i", records=range(10))
    j = gp.Set(m, "j", records=range(6))
    A = gp.Parameter(m, "A", [i, j], records=np.array(data["A"]))
    b = gp.Parameter(m, "b", i, records=np.array(data["b"]))
    f = gp.Parameter(m, "f", j, records=np.array(data["f"]))
    lamb = gp.Parameter(m, "lamb", j, records=np.array(data["lamb"]))
    x = gp.Variable(m, "x", domain=j)
    t = gp.Variable(m, "t", type="positive")
    t.l[...] = 1

    cone = gp.Equation(m, "cone", description="t >= ||A x + b||_2")
    cut = gp.Equation(m, "cut")
    cone[...] = gp.math.sqr(t) >= gp.Sum(i, gp.math.sqr(gp.Sum(j, A[i, j] * x[j]) + b[i]))
    cut[...] = gp.Sum(j, f[j] * x[j]) >= 1

    exponential = t + gp.Sum(j, lamb[j] * gp.math.exp(x[j]))
    out = {}
    for name, equations, objective in (
        ("regression", [cone], t),
        ("restricted", [cone, cut], t),
        ("exponential", [cone, cut], exponential),
    ):
        model = gp.Model(m, name, equations=equations, problem="NLP", sense="MIN", objective=objective)
        model.solve(solver="CONOPT")
        out[name] = {"objective": model.objective_value, "x": x.toDense().tolist()}
    return {"objective": out["exponential"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
