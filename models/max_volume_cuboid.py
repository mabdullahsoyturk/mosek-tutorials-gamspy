"""Largest axis-parallel cuboid inscribed in a regular icosahedron (max-volume-cuboid/maxVolumeCuboid.py)."""

from itertools import product

import gamspy as gp

PHI = (1 + 5**0.5) / 2
VERTICES = [(0, s, t * PHI) for s in (1, -1) for t in (1, -1)]
VERTICES += [(s, t * PHI, 0) for s in (1, -1) for t in (1, -1)]
VERTICES += [(t * PHI, 0, s) for s in (1, -1) for t in (1, -1)]
CORNERS = list(product((0, 1), repeat=3))


def solve():
    m = gp.Container()
    v = gp.Set(m, "v", records=range(len(VERTICES)), description="vertices of the icosahedron")
    k = gp.Set(m, "k", records=range(len(CORNERS)), description="corners of the cuboid")
    j = gp.Set(m, "j", records=range(3), description="coordinates")
    vertex = gp.Parameter(
        m, "vertex", [v, j], records=[(a, b, x) for a, row in enumerate(VERTICES) for b, x in enumerate(row)]
    )
    corner = gp.Parameter(
        m, "corner", [k, j], records=[(a, b, x) for a, row in enumerate(CORNERS) for b, x in enumerate(row)]
    )
    x = gp.Variable(m, "x", domain=j, type="positive", description="edge lengths")
    p = gp.Variable(m, "p", domain=j, description="corner with the smallest coordinates")
    u = gp.Variable(m, "u", domain=[v, k], type="positive", description="convex multipliers")
    x.lo[j] = 0.01
    x.l[j] = 1

    inside = gp.Equation(m, "inside", domain=[k, j])
    convex = gp.Equation(m, "convex", domain=k)
    inside[k, j] = p[j] + corner[k, j] * x[j] == gp.Sum(v, u[v, k] * vertex[v, j])
    convex[k] = gp.Sum(v, u[v, k]) == 1

    # the geometric mean cone becomes the concave objective sum log(x)
    model = gp.Model(
        m,
        "cuboid",
        equations=[inside, convex],
        problem="NLP",
        sense="MAX",
        objective=gp.Sum(j, gp.math.log(x[j])),
    )
    model.solve(solver="CONOPT")
    volume = float(x.toDense().prod())
    return {"objective": volume ** (1 / 3), "volume": volume}


if __name__ == "__main__":
    print(solve())
