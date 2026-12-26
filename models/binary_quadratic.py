"""Unconstrained binary quadratic problems solved as mixed-integer programs (binary-quadratic/example.py and qp.py).

Products of binary variables are linearized. The BiqMac files contain maximization problems; as in the tutorial x'Qx is
minimized.
"""

import gamspy as gp
import numpy as np
from _data import DATA, load


def read_biqmac(name):
    lines = [line.split() for line in (DATA / name).read_text().strip().splitlines()]
    n = int(lines[0][0])
    Q = np.zeros((n, n))
    for a, b, v in lines[1:]:
        Q[int(a) - 1, int(b) - 1] = Q[int(b) - 1, int(a) - 1] = int(v)
    return Q


def minimize(Q, P=None):
    """min x'Qx + P'x over binary x."""
    n = len(Q)
    linear = np.diag(Q) + (0 if P is None else np.array(P))
    m = gp.Container()
    i = gp.Set(m, "i", records=range(n))
    j = gp.Alias(m, "j", i)
    c = gp.Parameter(m, "c", i, records=linear)
    q = gp.Parameter(m, "q", [i, j], records=2 * np.triu(Q, 1), description="coefficient of the product, i < j")
    x = gp.Variable(m, "x", domain=i, type="binary")
    y = gp.Variable(m, "y", domain=[i, j], type="positive", description="product of x[i] and x[j]")
    first = gp.Equation(m, "first", domain=[i, j])
    second = gp.Equation(m, "second", domain=[i, j])
    both = gp.Equation(m, "both", domain=[i, j])
    first[i, j].where[q[i, j] < 0] = y[i, j] <= x[i]
    second[i, j].where[q[i, j] < 0] = y[i, j] <= x[j]
    both[i, j].where[q[i, j] > 0] = y[i, j] >= x[i] + x[j] - 1
    model = gp.Model(
        m,
        "bqp",
        equations=[first, second, both],
        problem="MIP",
        sense="MIN",
        objective=gp.Sum(i, c[i] * x[i]) + gp.Sum((i, j), q[i, j] * y[i, j]),
    )
    options = gp.Options(relative_optimality_gap=0, time_limit=600)
    model.solve(solver="CPLEX", options=options, solver_options={"threads": 2})
    solution = np.rint(x.toDense()).astype(int)
    return {"objective": model.objective_value, "x": solution.tolist()}


def solve():
    data = load("binary_quadratic")
    out = {"random_25": minimize(np.array(data["Q"]), data["P"])}
    for name in ("bqp50-1", "bqp100-1", "gka4a"):
        out[name] = {"objective": minimize(read_biqmac(f"{name}.sparse"))["objective"]}
    return {"objective": out["random_25"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
