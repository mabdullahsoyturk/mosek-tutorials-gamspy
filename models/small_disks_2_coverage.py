"""Problem 2: position of a disk of radius 0.25 that covers as many of 100 points as possible (facility-location)."""

import gamspy as gp
from _data import load
from _disks import Disks


def solve():
    disks = Disks(load("disks")["uniform_100"], 1)
    disks.R.up[...] = 0.25
    covered = disks.solve("MAX", gp.Sum((disks.i, disks.j), disks.S[disks.i, disks.j]))
    return {"objective": round(covered)}


if __name__ == "__main__":
    print(solve())
