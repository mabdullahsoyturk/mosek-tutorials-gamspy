"""Low-pass filter as a nonnegative trigonometric polynomial (filterdesign/filterdesign.py).

H(w) = x0 + 2 sum x_k cos(k w) must be nonnegative, within 1 +- 0.05 on [0, pi/4], and as small as possible on
[3 pi/8, pi]. The tutorial writes the bounds on the three intervals with semidefinite matrices. Here the same bounds are
linear constraints in x, generated for the frequencies where they are violated until none is left.
"""

import gamspy as gp
import numpy as np

DEGREE = 10
DELTA = 0.05
PASS = np.pi / 4
STOP = PASS + np.pi / 8
# interval, sign and right-hand side of sign * H(w) <= rhs + with_t * t
BOUNDS = {
    "nonnegative": ((0, np.pi), -1, 0, 0),
    "pass_upper": ((0, PASS), 1, 1 + DELTA, 0),
    "pass_lower": ((0, PASS), -1, -(1 - DELTA), 0),
    "stop_upper": ((STOP, np.pi), 1, 0, 1),
}


def basis(w):
    return np.cos(np.outer(w, np.arange(DEGREE + 1))) * np.r_[1, np.full(DEGREE, 2)]


def violated(x, t, interval, sign, rhs, with_t):
    """Local maxima of the violation: a fine grid improved by Newton steps on the derivative."""
    k = np.arange(1, DEGREE + 1)
    grid = np.linspace(*interval, 2001)
    value = sign * basis(grid) @ x
    peak = np.r_[True, value[1:] >= value[:-1]] & np.r_[value[:-1] >= value[1:], True]
    points = grid[peak]
    for _ in range(5):
        slope = -2 * (np.sin(np.outer(points, k)) * k) @ x[1:]
        curve = -2 * (np.cos(np.outer(points, k)) * k**2) @ x[1:]
        points = np.clip(points - np.divide(slope, curve, out=np.zeros_like(slope), where=curve != 0), *interval)
    points = np.r_[points, grid[peak]]
    excess = sign * basis(points) @ x - rhs - with_t * t
    return [float(w) for w, e in zip(points, excess) if e > 1e-10]


def solve():
    frequencies = {name: np.linspace(*bound[0], 25).tolist() for name, bound in BOUNDS.items()}
    m = gp.Container()
    b = gp.Set(m, "b", records=list(BOUNDS), description="bounds")
    n = gp.Set(m, "n", records=range(1000), description="frequencies of a bound")
    k = gp.Set(m, "k", records=range(DEGREE + 1), description="coefficients")
    active = gp.Set(m, "active", [b, n])
    a = gp.Parameter(m, "a", [b, n, k])
    rhs = gp.Parameter(m, "rhs", b, records=[(name, bound[2]) for name, bound in BOUNDS.items()])
    with_t = gp.Parameter(m, "with_t", b, records=[(name, bound[3]) for name, bound in BOUNDS.items()])
    x = gp.Variable(m, "x", domain=k)
    t = gp.Variable(m, "t", type="positive")
    limit = gp.Equation(m, "limit", domain=[b, n])
    limit[active[b, n]] = gp.Sum(k, a[b, n, k] * x[k]) <= rhs[b] + with_t[b] * t
    model = gp.Model(m, "filter", equations=[limit], problem="LP", sense="MIN", objective=t)

    for _ in range(50):
        active.setRecords([(name, h) for name, ws in frequencies.items() for h in range(len(ws))])
        a.setRecords(
            [
                (name, h, c, BOUNDS[name][1] * v)
                for name, ws in frequencies.items()
                for h, row in enumerate(basis(ws))
                for c, v in enumerate(row)
            ]
        )
        model.solve(solver="CPLEX", solver_options={"eprhs": 1e-9, "epopt": 1e-9})
        new = {name: violated(x.toDense(), model.objective_value, *bound) for name, bound in BOUNDS.items()}
        if not any(new.values()):
            break
        for name, ws in new.items():
            frequencies[name] += ws
    return {"objective": model.objective_value, "x": x.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
