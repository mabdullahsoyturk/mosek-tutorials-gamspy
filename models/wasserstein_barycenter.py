"""Barycenter of five images of the digit 1 in the Wasserstein distance (wasserstein, wasserstein-julia).

The tutorial uses 20 images with 28 x 28 pixels from MNIST, which are not part of its repository. They are replaced by
8 x 8 images from scikit-learn.
"""

import gamspy as gp
from _data import load
from _wasserstein import Transport


def solve():
    transport = Transport(load("digits")["ones"])
    model = gp.Model(
        transport.m,
        "barycenter",
        equations=transport.m.getEquations(),
        problem="LP",
        sense="MIN",
        objective=transport.cost,
    )
    model.solve(solver="CPLEX", solver_options={"threads": 2})
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
