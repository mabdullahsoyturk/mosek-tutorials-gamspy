"""Shortest cycles equivalent to given cycles on a surface (surfacecycles/surfaceCycles.py, shc2.py).

The given cycles span the features of the surface; they were computed as a null space and stored in data/cycles.json.
"""

import gamspy as gp
import numpy as np
from _data import DATA, load


def read_ply(name):
    header, body = (DATA / name).read_text().split("end_header\n")
    vertices, faces = (int(line.split()[-1]) for line in header.splitlines() if line.startswith("element"))
    rows = [line.split() for line in body.splitlines()]
    coordinates = np.array(rows[:vertices], dtype=float)
    triangles = [tuple(sorted(int(v) for v in row[1:])) for row in rows[vertices : vertices + faces]]
    edges = sorted({pair for a, b, c in triangles for pair in ((a, b), (a, c), (b, c))})
    return coordinates, triangles, edges


def shortest(name, cycles):
    """min sum length[e] |x[e]| such that x differs from the cycle by boundaries of triangles."""
    coordinates, triangles, edges = read_ply(f"{name}.ply")
    index = {edge: k for k, edge in enumerate(edges)}
    boundary = [
        (index[edge], k, sign)
        for k, (a, b, c) in enumerate(triangles)
        for edge, sign in (((b, c), 1), ((a, c), -1), ((a, b), 1))
    ]
    m = gp.Container()
    e = gp.Set(m, "e", records=range(len(edges)), description="edges")
    f = gp.Set(m, "f", records=range(len(triangles)), description="triangles")
    length = gp.Parameter(
        m, "length", e, records=np.array([np.linalg.norm(coordinates[a] - coordinates[b]) for a, b in edges])
    )
    D = gp.Parameter(m, "D", [e, f], records=boundary, description="boundary matrix")
    c = gp.Parameter(m, "c", e, description="given cycle")
    plus = gp.Variable(m, "plus", domain=e, type="positive")
    minus = gp.Variable(m, "minus", domain=e, type="positive")
    y = gp.Variable(m, "y", domain=f)
    homologous = gp.Equation(m, "homologous", domain=e)
    homologous[e] = plus[e] - minus[e] - c[e] == gp.Sum(f.where[D[e, f]], D[e, f] * y[f])
    model = gp.Model(
        m,
        "short",
        equations=[homologous],
        problem="LP",
        sense="MIN",
        objective=gp.Sum(e, length[e] * (plus[e] + minus[e])),
    )
    lengths = []
    for cycle in cycles:
        c.setRecords(np.array(cycle))
        model.solve(solver="CPLEX", solver_options={"threads": 2})
        lengths.append(model.objective_value)
    return lengths


def solve():
    data = load("cycles")
    out = {name: shortest(name, data[name]["cycles"]) for name in ("torus", "surface")}
    return {"objective": out["torus"][0]} | out


if __name__ == "__main__":
    print(solve())
