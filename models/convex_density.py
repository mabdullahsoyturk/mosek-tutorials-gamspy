"""Maximum likelihood estimator of a convex density function (mle-convex-density-function/MLEConvexDensityFunction.py).

The exponential cones of the tutorial become the objective sum log(x), its power cone the geometric mean of x. The third
run merges samples that are closer than a given resolution and weights them. The resolution is 0.01 instead of 2e-4,
which merges nothing for 40 samples. The notebook loses the last cluster; it is kept here.
"""

import gamspy as gp
import numpy as np
from _data import load


def estimate(y, weight, geometric_mean=False):
    n = len(y)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(n), description="sorted samples")
    delta = gp.Parameter(m, "delta", i, records=np.append(np.diff(y), 0), description="distance to the next sample")
    c = gp.Parameter(m, "c", i, records=np.array(weight, dtype=float))
    x = gp.Variable(m, "x", domain=i, type="positive", description="density at the sample")
    x.lo[i] = 1e-9
    x.l[i] = 1 / (y[-1] - y[0])

    inner = (gp.Ord(i) > 1) & (gp.Ord(i) < gp.Card(i))
    slope = gp.Equation(m, "slope", domain=i, description="slopes must not decrease")
    area = gp.Equation(m, "area")
    slope[i].where[inner] = (delta[i.lag(1)] + delta[i]) * x[i] <= delta[i] * x[i.lag(1)] + delta[i.lag(1)] * x[
        i.lead(1)
    ]
    area[...] = gp.Sum(i.where[gp.Ord(i) < gp.Card(i)], delta[i] * (x[i] + x[i.lead(1)]) / 2) == 1

    likelihood = gp.Sum(i, c[i] * gp.math.log(x[i]))
    model = gp.Model(
        m,
        "density",
        equations=[slope, area],
        problem="NLP",
        sense="MAX",
        objective=gp.math.exp(likelihood / n) if geometric_mean else likelihood,
    )
    model.solve(solver="CONOPT")
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


def merge(y, resolution=0.01):
    clusters = [[y[0]]]
    for value in y[1:]:
        if value - clusters[-1][-1] <= resolution:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return [float(np.mean(cluster)) for cluster in clusters], [len(cluster) for cluster in clusters]


def solve():
    y = load("exponential_samples")["y"]
    exponential = estimate(y, np.ones(len(y)))
    power = estimate(y, np.ones(len(y)), geometric_mean=True)
    points, weight = merge(y)
    clustered = estimate(points, weight)
    return {
        "objective": exponential["objective"],
        "x": exponential["x"],
        "geometric_mean": power["objective"],
        "clusters": len(points),
        "clustered": clustered["objective"],
    }


if __name__ == "__main__":
    print(solve())
