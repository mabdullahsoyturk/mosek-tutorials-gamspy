"""Problem 3: three disks that cover 20 points with the smallest sum of radii (facility-location/small_disks.py)."""

import gamspy as gp
from _data import load
from _disks import Disks


def solve():
    disks = Disks(load("disks")["uniform_20"], 3)
    disks.cover_all()
    return {"objective": disks.solve("MIN", gp.Sum(disks.j, disks.R[disks.j]))}


if __name__ == "__main__":
    print(solve())
