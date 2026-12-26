"""Branch and bound for binary quadratic problems with semidefinite relaxations (binary-quadratic/branchbound.py).

GAMSPy has no semidefinite variables. The matrix [X x; x' 1] of the relaxation is written as V V' with a low rank, a
nonconvex problem that is solved locally. The bound does not rely on its optimality: the multipliers u of the
constraints X[i, i] = x[i] give the valid bound R - 1/4 (P - u)' (Q + diag(u))^-1 (P - u) whenever Q + diag(u) is
positive definite.
"""

import heapq
from itertools import count
from math import ceil, sqrt

import gamspy as gp
import numpy as np
from _data import load


def relaxation(Q, P, R):
    """Lower bound and x of min <Q, X> + P'x + R with X[i, i] = x[i] and [X x; x' 1] semidefinite."""
    n = len(P)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(n))
    j = gp.Alias(m, "j", i)
    r = gp.Set(m, "r", records=range(ceil(sqrt(2 * (n + 1))) + 1), description="columns of V")
    q = gp.Parameter(m, "q", [i, j], records=Q)
    p = gp.Parameter(m, "p", i, records=P)
    V = gp.Variable(m, "V", domain=[i, r], description="the row of the last diagonal element is (1, 0, ...)")
    start = np.random.default_rng(0).normal(0, 0.2, (n, len(r)))
    start[:, 0] = 0.5
    level = gp.Parameter(m, "level", [i, r], records=start)
    V.l[i, r] = level[i, r]
    diagonal = gp.Equation(m, "diagonal", domain=i)
    diagonal[i] = gp.Sum(r, gp.math.sqr(V[i, r])) == V[i, "0"]
    objective = gp.Sum((i, j, r), q[i, j] * V[i, r] * V[j, r]) + gp.Sum(i, p[i] * V[i, "0"])
    model = gp.Model(m, "low_rank", equations=[diagonal], problem="NLP", sense="MIN", objective=objective)
    model.solve(solver="CONOPT")
    u = -diagonal.toDense(column="marginal")
    shift = max(0, 1e-8 - np.linalg.eigvalsh(Q + np.diag(u))[0])
    u = u + shift
    bound = R - (P - u) @ np.linalg.solve(Q + np.diag(u), P - u) / 4
    return float(bound), V.toDense()[:, 0]


def branch_and_bound(Q, P, tolerance=1e-6):
    best = [np.inf, None]
    order = count()
    nodes = []

    def add(Q, P, R, fixed, free):
        if len(free):
            bound, x = relaxation(Q, P, R)
        else:
            bound, x = R, np.zeros(0)
        rounded = np.rint(x)
        value = rounded @ Q @ rounded + P @ rounded + R
        if value < best[0]:
            solution = fixed.copy()
            solution[free] = rounded
            best[:] = [float(value), solution]
        if len(free):
            heapq.heappush(nodes, (bound, next(order), Q, P, R, fixed, free, int(np.argmax(np.abs(x - rounded)))))
        return bound

    n = len(P)
    root = add(Q, P, 0.0, np.zeros(n), np.arange(n))
    while nodes and nodes[0][0] < best[0] - tolerance:
        _, _, Q, P, R, fixed, free, pivot = heapq.heappop(nodes)
        rest = np.delete(np.arange(len(free)), pivot)
        for value in (0, 1):
            child = fixed.copy()
            child[free[pivot]] = value
            add(
                Q[np.ix_(rest, rest)],
                P[rest] + 2 * value * Q[rest, pivot],
                R + value * (Q[pivot, pivot] + P[pivot]),
                child,
                free[rest],
            )
    return {"objective": best[0], "x": best[1].astype(int).tolist(), "root_bound": root}


def solve():
    data = load("binary_quadratic")
    return branch_and_bound(np.array(data["Q"]), np.array(data["P"]))


if __name__ == "__main__":
    print(solve())
