"""Problem 1: smallest disk that contains 1000 points (facility-location/small_disks.py)."""

from _data import load
from _disks import Disks


def solve():
    disks = Disks(load("disks")["normal_1000"], 1)
    disks.S.fx[...] = 1
    radius = disks.solve("MIN", 1 * disks.R["0"], "MIQCP")
    return {"objective": radius, "center": disks.X.toDense()[0].tolist()}


if __name__ == "__main__":
    print(solve())
