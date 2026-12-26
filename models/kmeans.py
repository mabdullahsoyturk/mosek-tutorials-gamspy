"""Optimal clustering of 21 points with squared and with plain distances (kmeans-clustering/kmeans.py).

The disjunctions of the tutorial (point i belongs to cluster k and pays the distance to its centroid) are written with
binary variables and big-M constraints.
"""

import gamspy as gp
import numpy as np
from _data import load


def cluster(points, clusters, squared):
    points = np.array(points)
    span = float(np.linalg.norm(points.max(0) - points.min(0)))
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(points)), description="points")
    k = gp.Set(m, "k", records=range(clusters), description="clusters")
    d = gp.Set(m, "d", records=["x", "y"], description="coordinates")
    P = gp.Parameter(m, "P", [i, d], records=points)
    farthest = gp.Parameter(m, "farthest", i, description="largest distance to a point, bounds the distance paid")
    distances = np.linalg.norm(points[:, None] - points, axis=2).max(1)
    farthest.setRecords(distances**2 if squared else distances)
    center = gp.Variable(m, "center", domain=[k, d])
    center.lo[k, d] = gp.Smin(i, P[i, d])
    center.up[k, d] = gp.Smax(i, P[i, d])
    paid = gp.Variable(m, "paid", domain=i, type="positive", description="distance to the own centroid")
    near = gp.Variable(m, "near", domain=[i, k], type="positive", description="bound on the distance to a centroid")
    near.up[i, k] = span**2 if squared else span
    member = gp.Variable(m, "member", domain=[i, k], type="binary")
    v = gp.Variable(m, "v", domain=[i, k, d])

    difference = gp.Equation(m, "difference", domain=[i, k, d])
    cone = gp.Equation(m, "cone", domain=[i, k])
    charge = gp.Equation(m, "charge", domain=[i, k])
    assign = gp.Equation(m, "assign", domain=i)
    order = gp.Equation(m, "order", domain=k, description="removes the symmetry of the clusters")
    difference[i, k, d] = v[i, k, d] == center[k, d] - P[i, d]
    cone[i, k] = gp.Sum(d, gp.math.sqr(v[i, k, d])) <= (near[i, k] if squared else gp.math.sqr(near[i, k]))
    charge[i, k] = paid[i] >= near[i, k] - near.up[i, k] * (1 - member[i, k])
    assign[i] = gp.Sum(k, member[i, k]) == 1
    order[k].where[gp.Ord(k) < gp.Card(k)] = center[k, "x"] <= center[k.lead(1), "x"]

    model = gp.Model(
        m, "clusters", equations=m.getEquations(), problem="MIQCP", sense="MIN", objective=gp.Sum(i, paid[i])
    )
    options = gp.Options(relative_optimality_gap=0, time_limit=600)
    model.solve(solver="CPLEX", options=options, solver_options={"threads": 2, "epint": 0})
    labels = member.toDense().argmax(axis=1)
    return {"objective": model.objective_value, "sizes": np.bincount(labels, minlength=clusters).tolist()}


def solve():
    points = load("clusters")["points"]
    out = {"squared": cluster(points, 3, True), "euclidean": cluster(points, 3, False)}
    return {"objective": out["squared"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
