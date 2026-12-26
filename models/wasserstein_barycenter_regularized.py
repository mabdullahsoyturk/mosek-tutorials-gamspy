"""Wasserstein barycenter of two digits with an entropy term (wasserstein-bary-reg.py, wasserstein-julia).

As in wasserstein_barycenter the MNIST images are replaced by 8 x 8 images from scikit-learn.
"""

import gamspy as gp
import numpy as np
from _data import load
from _wasserstein import Transport


def solve():
    transport = Transport(load("digits")["threes"])
    m, k, i, j, pi, v = (getattr(transport, name) for name in ("m", "k", "i", "j", "pi", "v"))
    weight = np.median(transport.distance) / 60  # 1 / lambda of the tutorial
    pi.lo[k, i, j] = 1e-30
    pi.l[k, i, j] = v[k, j] / gp.Card(i)
    transport.mu.l[i] = 1 / gp.Card(i)
    entropy = gp.Sum(gp.Domain(k, i, j).where[v[k, j] > 0], pi[k, i, j] * gp.math.log(pi[k, i, j]))
    model = gp.Model(
        m,
        "regularized",
        equations=m.getEquations(),
        problem="NLP",
        sense="MIN",
        objective=transport.cost + weight / transport.count * entropy,
    )
    model.solve(solver="IPOPT")
    return {"objective": model.objective_value, "barycenter": transport.mu.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
