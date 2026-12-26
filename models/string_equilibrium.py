"""Equilibrium of weights connected by strings of fixed length (equilibrium/equilibrium.py and eq.py).

Among the instances is a chain of 1000 weights, a discrete approximation of the catenary.
"""

from _strings import INSTANCES, Strings


def solve():
    out = {name: Strings(*data).equilibrium() for name, data in INSTANCES.items()}
    out["catenary"] = {"objective": out["catenary"]["objective"], "lowest": min(y for _, y in out["catenary"]["x"])}
    return {"objective": out["network"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
