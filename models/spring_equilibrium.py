"""Equilibrium of weights connected by springs that can be stretched (equilibrium/equilibrium.py and eq.py)."""

from _strings import INSTANCES, Strings


def solve():
    out = {
        "network": Strings(*INSTANCES["network"]).equilibrium(stiffness=80),
        "suspended": Strings(*INSTANCES["suspended"]).equilibrium(stiffness=800),
    }
    return {"objective": out["suspended"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
