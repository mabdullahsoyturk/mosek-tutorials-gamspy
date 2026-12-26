"""Transport model shared by the Wasserstein barycenter problems."""

import gamspy as gp
import numpy as np


class Transport:
    """pi[k, i, j] moves mass from pixel i of the barycenter mu to pixel j of image k."""

    def __init__(self, images):
        images = np.array(images, dtype=float)
        self.count, pixels = images.shape
        side = int(pixels**0.5)
        cells = np.array([(a, b) for a in range(side) for b in range(side)], dtype=float)
        self.distance = ((cells[:, None] - cells) ** 2).sum(axis=2)
        self.m = m = gp.Container()
        self.k = k = gp.Set(m, "k", records=range(self.count), description="images")
        self.i = i = gp.Set(m, "i", records=range(pixels), description="pixels")
        self.j = j = gp.Alias(m, "j", i)
        self.d = gp.Parameter(m, "d", [i, j], records=self.distance, description="squared distance")
        self.v = v = gp.Parameter(m, "v", [k, i], records=images / images.sum(axis=1, keepdims=True))
        self.mu = mu = gp.Variable(m, "mu", domain=i, type="positive", description="barycenter")
        self.pi = pi = gp.Variable(m, "pi", domain=[k, i, j], type="positive")
        ship = gp.Equation(m, "ship", domain=[k, i])
        receive = gp.Equation(m, "receive", domain=[k, j])
        used = v[k, j] > 0
        ship[k, i] = gp.Sum(j.where[used], pi[k, i, j]) == mu[i]
        receive[k, j].where[used] = gp.Sum(i, pi[k, i, j]) == v[k, j]
        self.cost = gp.Sum(gp.Domain(k, i, j).where[used], self.d[i, j] * pi[k, i, j]) / self.count
