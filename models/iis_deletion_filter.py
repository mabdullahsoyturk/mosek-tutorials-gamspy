"""Deletion filter that finds an irreducible infeasible set of an LP (iis-deletion-filter/DeletionFilter.py).

The bounds are dropped one after the other; a bound returns only if the rest becomes feasible without it. The notebook
uses a random order, here the bounds are tested in the order constraints, then variables.
"""

import gamspy as gp

ROWS = {  # coefficients, lower and upper bound
    "s0": ({"x11": 1, "x12": 1}, None, 200),
    "s1": ({"x23": 1, "x24": 1}, None, 1000),
    "s2": ({"x31": 1, "x33": 1, "x34": 1}, None, 1000),
    "d0": ({"x11": 1, "x31": 1}, 1100, 1100),
    "d1": ({"x12": 1}, 200, 200),
    "d2": ({"x23": 1, "x33": 1}, 500, 500),
    "d3": ({"x24": 1, "x34": 1}, 500, 500),
}
COLUMNS = ["x11", "x12", "x23", "x24", "x31", "x33", "x34"]


def solve():
    rows = ROWS | {f"{j} >= 0": ({j: 1}, 0, None) for j in COLUMNS}
    m = gp.Container()
    i = gp.Set(m, "i", records=list(rows), description="constraints and variable bounds")
    j = gp.Set(m, "j", records=COLUMNS)
    a = gp.Parameter(m, "a", [i, j], records=[(r, c, v) for r, (row, _, _) in rows.items() for c, v in row.items()])
    lower = gp.Parameter(m, "lower", i, records=[(r, v) for r, (_, v, _) in rows.items() if v is not None])
    upper = gp.Parameter(m, "upper", i, records=[(r, v) for r, (_, _, v) in rows.items() if v is not None])
    has_lower = gp.Set(m, "has_lower", i, records=[r for r, (_, v, _) in rows.items() if v is not None])
    has_upper = gp.Set(m, "has_upper", i, records=[r for r, (_, _, v) in rows.items() if v is not None])
    x = gp.Variable(m, "x", domain=j)
    above = gp.Equation(m, "above", domain=i)
    below = gp.Equation(m, "below", domain=i)
    above[has_lower[i]] = gp.Sum(j, a[i, j] * x[j]) >= lower[i]
    below[has_upper[i]] = gp.Sum(j, a[i, j] * x[j]) <= upper[i]
    model = gp.Model(m, "feasibility", equations=[above, below], problem="LP", sense="FEASIBILITY")

    def feasible():
        model.solve()
        return model.status == gp.ModelStatus.OptimalGlobal

    assert not feasible()
    bounds = [(has_upper, "<=", r) for r in rows if rows[r][2] is not None]
    bounds += [(has_lower, ">=", r) for r in rows if rows[r][1] is not None]
    irreducible = []
    for present, sign, r in bounds:
        present[r] = False
        if feasible():
            present[r] = True
            irreducible.append(r if r in {f"{j} >= 0" for j in COLUMNS} else f"{r} {sign}")
    assert not feasible()
    return {"size": len(irreducible), "irreducible": sorted(irreducible)}


if __name__ == "__main__":
    print(solve())
