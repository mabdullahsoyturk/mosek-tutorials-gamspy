"""Problem 4: disks of the smallest total area cover all points (facility-location/small_disks.py and disks.py)."""

import gamspy as gp
from _data import load
from _disks import Disks

INSTANCES = {"uniform_7": 3, "uniform_12": 3, "uniform_20": 3}


def solve():
    out = {}
    for name, k in INSTANCES.items():
        disks = Disks(load("disks")[name], k)
        disks.cover_all()
        t = gp.Variable(disks.m, "t", type="positive", description="norm of the radii")
        norm = gp.Equation(disks.m, "norm")
        norm[...] = gp.Sum(disks.j, gp.math.sqr(disks.R[disks.j])) <= gp.math.sqr(t)
        out[name] = disks.solve("MIN", t)
    return {"objective": out["uniform_20"]} | out


if __name__ == "__main__":
    print(solve())
