"""Largest sum of the elements of a semidefinite matrix with a fixed diagonal (fusion-intro/fusion.py).

GAMSPy has no semidefinite variables. X = V V' with a square V describes every semidefinite matrix; the resulting
quadratic problem is nonconvex and solved locally. The published solution of the semidefinite program is reproduced.
"""

import gamspy as gp

DIAGONAL = [1.14650871, 1.53215379, 1.24939437, 1.83655452, 1.94416765]  # drawn by the notebook


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5))
    k = gp.Set(m, "k", records=range(5))
    j = gp.Alias(m, "j", i)
    d = gp.Parameter(m, "d", i, records=list(enumerate(DIAGONAL)))
    V = gp.Variable(m, "V", domain=[i, k])
    V.l[i, k] = 0.5 + 0.1 * gp.math.mod(gp.Ord(i) * gp.Ord(k), 3)
    X = gp.Variable(m, "X", domain=[i, j])

    factor = gp.Equation(m, "factor", domain=[i, j])
    diagonal = gp.Equation(m, "diagonal", domain=i)
    factor[i, j] = X[i, j] == gp.Sum(k, V[i, k] * V[j, k])
    diagonal[i] = X[i, i] == d[i]

    model = gp.Model(
        m, "sdp", equations=[factor, diagonal], problem="NLP", sense="MAX", objective=gp.Sum((i, j), X[i, j])
    )
    model.solve(solver="CONOPT")
    return {"objective": model.objective_value, "X": X.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
