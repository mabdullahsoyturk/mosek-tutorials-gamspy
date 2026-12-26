"""Power control for the signal-to-interference-plus-noise ratio s_i of five transmitters (sinr-optimization).

Four strategies: least total power for given s, largest worst s, largest best s, and the smallest sum of the inverse
ratios. The tutorial states the first one without code; it is solved here for s_i >= 2.
"""

import gamspy as gp
import numpy as np

GAIN = [
    [1.0, 0.1, 0.2, 0.1, 0.0],
    [0.1, 1.0, 0.1, 0.1, 0.0],
    [0.2, 0.1, 2.0, 0.2, 0.2],
    [0.1, 0.1, 0.2, 1.0, 0.1],
    [0.0, 0.0, 0.2, 0.1, 1.0],
]
NOISE = 0.01
MAX_POWER = 0.5


def ratios(p):
    G, p = np.array(GAIN), np.array(p)
    signal = np.diag(G) * p
    return (signal / (G @ p - signal + NOISE)).tolist()


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(5), description="receivers and transmitters")
    j = gp.Alias(m, "j", i)
    G = gp.Parameter(m, "G", [i, j], records=np.array(GAIN))
    p = gp.Variable(m, "p", domain=i, type="positive", description="power")
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(i, p[i]) <= MAX_POWER

    # least power for s_i >= 2: a linear program
    required = gp.Equation(m, "required", domain=i)
    required[i] = G[i, i] * p[i] >= 2 * (gp.Sum(j.where[~i.sameAs(j)], G[i, j] * p[j]) + NOISE)
    least = gp.Model(m, "least", equations=[total, required], problem="LP", sense="MIN", objective=gp.Sum(i, p[i]))
    least.solve()

    # largest best s: all power goes to one transmitter
    single = gp.Variable(m, "single", domain=i, type="positive")
    share = gp.Equation(m, "share")
    share[...] = gp.Sum(i, single[i]) <= MAX_POWER
    best = gp.Model(
        m, "best", equations=[share], problem="LP", sense="MAX", objective=gp.Sum(i, G[i, i] / NOISE * single[i])
    )
    best.solve()

    # geometric programs in q = log(p) and z = log(s)
    q = gp.Variable(m, "q", domain=i)
    z = gp.Variable(m, "z", domain=i)
    worst = gp.Variable(m, "worst")
    q.l[i] = np.log(MAX_POWER / 5)
    budget = gp.Equation(m, "budget")
    ratio = gp.Equation(m, "ratio", domain=i)
    common = gp.Equation(m, "common", domain=i)
    budget[...] = gp.Sum(i, gp.math.exp(q[i])) <= MAX_POWER
    interference = gp.Sum(j.where[(~i.sameAs(j)) & (G[i, j] > 0)], G[i, j] / G[i, i] * gp.math.exp(q[j] - q[i] + z[i]))
    ratio[i] = interference + NOISE / G[i, i] * gp.math.exp(z[i] - q[i]) <= 1
    common[i] = z[i] == worst
    max_min = gp.Model(m, "max_min", equations=[budget, ratio, common], problem="NLP", sense="MAX", objective=worst)
    max_min.solve(solver="CONOPT")
    fair = np.exp(q.toDense())

    # the tutorial minimizes sum exp(-log s_i), the sum of the inverse ratios
    inverse = gp.Model(
        m, "inverse", equations=[budget, ratio], problem="NLP", sense="MIN", objective=gp.Sum(i, gp.math.exp(-z[i]))
    )
    inverse.solve(solver="CONOPT")
    return {
        "objective": float(np.exp(max_min.objective_value)),
        "log_worst": max_min.objective_value,
        "ratios_max_worst": ratios(fair),
        "least_power": least.objective_value,
        "best_ratio": best.objective_value,
        "sum_of_inverses": inverse.objective_value,
        "ratios_sum_of_inverses": ratios(np.exp(q.toDense())),
    }


if __name__ == "__main__":
    print(solve())
