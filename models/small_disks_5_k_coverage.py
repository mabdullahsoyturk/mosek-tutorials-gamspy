"""Problem 5: three disks of radius 0.1 that cover as many points as possible (facility-location, two scripts)."""

import gamspy as gp
from _data import load
from _disks import Disks

INSTANCES = ["uniform_7", "uniform_12", "uniform_20", "normal_7", "normal_12", "normal_20"]


def solve():
    out = {}
    for name in INSTANCES:
        disks = Disks(load("disks")[name], 3)
        m, i, j = disks.m, disks.i, disks.j
        disks.R.fx[j] = 0.1
        t = gp.Variable(m, "t", domain=i, type="binary", description="point is covered")
        covered = gp.Equation(m, "covered", domain=i)
        covered[i] = t[i] <= gp.Sum(j, disks.S[i, j])
        out[name] = round(disks.solve("MAX", gp.Sum(i, t[i])))
    return {"objective": out["uniform_20"]} | out


if __name__ == "__main__":
    print(solve())
