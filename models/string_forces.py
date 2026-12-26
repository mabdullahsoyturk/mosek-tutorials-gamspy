"""Dual of the string equilibrium: tensions that balance the weights (equilibrium/equilibrium.py and eq.py)."""

from _strings import INSTANCES, Strings


def solve():
    out = {name: Strings(*INSTANCES[name]).forces() for name in ("small", "network", "six_weights", "suspended")}
    out["suspended"].pop("tension")
    return {"objective": out["network"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
