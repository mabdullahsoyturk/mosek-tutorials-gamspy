"""Exact cover of a rectangle with bricks, or a certificate (exact-planar-cover/exactcover.py, rect.py)."""

from itertools import product

import gamspy as gp

TETRIS = [
    [(0, 0), (0, 1), (0, 2), (-1, 1)],
    [(0, 0), (0, 1), (0, 2), (1, 1)],
    [(0, 0), (0, 1), (-1, 1), (-2, 1)],
    [(0, 0), (0, 1), (1, 1), (1, 2)],
    [(0, 0), (0, 1), (-1, 1), (-1, 2)],
    [(0, 0), (1, 0), (1, 1), (1, 2)],
]
HOLES = [(0, 0), (1, 3), (9, 13), (8, 8), (7, 7), (5, 5), (4, 4), (3, 3), (3, 1), (8, 12)]


def brick(a, b):
    return list(product(range(a), range(b)))


INSTANCES = {  # rows, columns, shapes, removed fields, exact covering, most bricks of a shape
    "square_21": (21, 21, [brick(1, 8), brick(8, 1), brick(1, 9), brick(9, 1)], [], True, None),
    "rectangle_22_27": (22, 27, [brick(8, 2), brick(5, 2), brick(1, 7)], [], True, None),
    "tetris_once": (11, 3, TETRIS, [], False, 1),
    "tetris_holes": (11, 17, TETRIS, HOLES, False, None),
    "square_15": (15, 15, [brick(1, 8), brick(8, 1), brick(1, 11), brick(11, 1)], [], True, None),
    "defective_square": (12, 12, [brick(1, 3), brick(3, 1)], [(0, 0), (0, 11), (11, 0)], True, None),
}


class Board:
    def __init__(self, rows, columns, shapes, holes):
        fields = [f for f in product(range(rows), range(columns)) if f not in holes]
        free = set(fields)
        placements, covers = [], []
        for (p, q), (shape, squares) in product(product(range(rows), range(columns)), enumerate(shapes)):
            covered = [(p + a, q + b) for a, b in squares]
            if free.issuperset(covered):
                covers += [(len(placements), f"{a}_{b}") for a, b in covered]
                placements.append(shape)
        self.m = m = gp.Container()
        self.f = gp.Set(m, "f", records=[f"{a}_{b}" for a, b in fields], description="free fields")
        self.k = gp.Set(m, "k", records=range(len(placements)), description="placements of a shape")
        self.s = gp.Set(m, "s", records=range(len(shapes)), description="shapes")
        self.covers = gp.Set(m, "covers", [self.k, self.f], records=covers)
        self.shape = gp.Set(m, "shape", [self.k, self.s], records=list(enumerate(placements)))

    def cover(self, exact, most):
        """Largest covered area; None if there is no exact covering."""
        m, f, k, s = self.m, self.f, self.k, self.s
        x = gp.Variable(m, "x", domain=k, type="binary")
        field = gp.Equation(m, "field", domain=f, type="EQ" if exact else "LEQ")
        used = gp.Equation(m, "used", domain=s)
        bricks = gp.Sum(self.covers[k, f], x[k])
        field[f] = bricks == 1 if exact else bricks <= 1
        used[s] = gp.Sum(self.shape[k, s], x[k]) <= (gp.Card(k) if most is None else most)
        area = gp.Sum(self.covers[k, f], x[k])
        model = gp.Model(m, "covering", equations=[field, used], problem="MIP", sense="MAX", objective=area)
        options = gp.Options(relative_optimality_gap=0, time_limit=300)
        model.solve(solver="CPLEX", options=options, solver_options={"threads": 2})
        if model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.Integer):
            return round(model.objective_value)
        infeasible = (
            gp.ModelStatus.InfeasibleGlobal,
            gp.ModelStatus.IntegerInfeasible,
            gp.ModelStatus.InfeasibleNoSolution,
        )
        assert model.status in infeasible, model.status
        return None

    def certificate(self):
        """Weights of the fields such that every placement has a sum >= 0 but the board has a negative sum."""
        m, f, k = self.m, self.f, self.k
        y = gp.Variable(m, "y", domain=f)
        y.lo[f], y.up[f] = -1, 1
        placement = gp.Equation(m, "placement", domain=k)
        placement[k] = gp.Sum(self.covers[k, f], y[f]) >= 0
        model = gp.Model(m, "farkas", equations=[placement], problem="LP", sense="MIN", objective=gp.Sum(f, y[f]))
        model.solve()
        return model.objective_value


def solve():
    out = {}
    for name, (rows, columns, shapes, holes, exact, most) in INSTANCES.items():
        board = Board(rows, columns, shapes, holes)
        out[name] = {"area": rows * columns - len(holes), "covered": board.cover(exact, most)}
        if out[name]["covered"] is None:
            out[name]["certificate"] = board.certificate()
    return {"objective": out["tetris_holes"]["covered"]} | out


if __name__ == "__main__":
    print(solve())
