"""Compute the reference values in expected.json without GAMSPy.

    python oracle/run_reference.py [checkout of MOSEK_Tutorials] [model ...]

Published values are typed in below; with a checkout it is verified that they are in the HTML exports of the notebooks.
The other values are computed with CVXPY and CLARABEL, HiGHS, Gurobi (its size-limited licence is enough), NumPy or by
enumeration. MOSEK itself needs a licence and was not run.
"""

import csv
import html
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, islice, product
from pathlib import Path

import cvxpy as cp
import gurobipy as grb
import numpy as np
from scipy import sparse
from scipy.optimize import brentq, linprog, minimize_scalar

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "models"))
from _prices_file import fetch  # noqa: E402

DATA = ROOT / "data"
CASES = {}
ENV = grb.Env(params={"OutputFlag": 0, "Threads": 2, "MIPGap": 0})


def load(name):
    return json.loads((DATA / f"{name}.json").read_text())


def case(source, note=None, **options):
    """Register a function that returns the expected values; published is a list of strings to look up in the export."""

    def register(function):
        CASES[function.__name__] = (source, note, options, function)
        return function

    return register


def cone(objective, constraints=(), accuracy=1e-10, **options):
    problem = cp.Problem(objective, list(constraints))
    if options:
        return float(problem.solve(**options))
    problem.solve(solver=cp.CLARABEL, tol_gap_abs=accuracy, tol_gap_rel=accuracy, tol_feas=accuracy)
    assert problem.status in ("optimal", "optimal_inaccurate"), problem.status
    if problem.status == "optimal_inaccurate":
        print("  inaccurate", problem.value)
    return float(problem.value)


def lp(c, **data):
    result = linprog(c, method="highs", **data)
    assert result.status == 0, result.message
    return result


def powers(x, degree):
    return np.array(x)[:, None] ** np.arange(degree)


# ---------------------------------------------------------------------------------------------------- regression


@case("leastsquares/regression-leastsquares.py")
def least_squares():
    data = load("polynomials")["lse"]
    w, *_ = np.linalg.lstsq(powers(data["x"], 4), np.array(data["y"]), rcond=None)
    return {"objective": np.linalg.norm(powers(data["x"], 4) @ w - data["y"]), "w": w}


@case("leastsquares/regression-leastsquares.py")
def lasso():
    data = load("polynomials")["lasso"]
    X, y = powers(data["x"], 15), np.array(data["y"])
    w = cp.Variable(15)
    loss = cp.sum_squares(X @ w - y)
    values = [cone(cp.Minimize(loss + c * cp.norm1(w))) for c in (0.1, 0.01, 0.001, 0.0001, 0.00001)]
    best = np.linalg.solve(X.T @ X + 0.001 * np.eye(15), X.T @ y)
    return {"lasso": values, "ridge": np.sum((X @ best - y) ** 2) + 0.001 * best @ best}


@case("leastsquares/regression-leastsquares.py")
def huber_regression():
    data = load("polynomials")["huber"]
    X, y = powers(data["x"], 4), np.array(data["y"])
    w = cp.Variable(4)
    value = cone(cp.Minimize(cp.sum(cp.huber(X @ w - y, 0.025))))
    plain, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {
        "objective": value,
        "w": w.value,
        "least_squares": {"objective": np.linalg.norm(X @ plain - y), "w": plain},
    }


@case("regression/regression.py")
def linear_regression():
    data = load("regression")
    X, y = np.array(data["X"]), np.array(data["y"])
    w = cp.Variable(X.shape[1])
    r = X @ w - y
    plain, *_ = np.linalg.lstsq(X, y, rcond=None)
    return {
        "l2": {"objective": np.linalg.norm(X @ plain - y), "w": plain},
        "p=2": {"objective": np.linalg.norm(X @ plain - y)},
        "l1": {"objective": cone(cp.Minimize(cp.norm1(r)))},
        "p=3": {"objective": cone(cp.Minimize(cp.sum(cp.power(cp.abs(r), 3)))) ** (1 / 3)},
        "deadzone": {"objective": cone(cp.Minimize(cp.sum(cp.pos(cp.abs(r) - 0.05))))},
        "minmax": {"objective": cone(cp.Minimize(cp.norm_inf(r)))},
        "largest_20": {"objective": cone(cp.Minimize(cp.sum_largest(cp.abs(r), 20)))},
    }


@case(
    "rank-one-regression/RankOneConvexification.py",
    "The published value is the objective without predictors, the only point that satisfies the condition of the "
    "notebook. The value with predictors is computed with Gurobi and indicator "
    "constraints; both solvers stop at a gap of 1e-6.",
    rtol=5e-6,
    published=["2621009.1244"],
)
def rank_one_regression():
    data = load("diabetes")
    X, y = np.array(data["X"]), np.array(data["y"])
    n = X.shape[1]
    model = grb.Model(env=ENV)
    beta, u = model.addMVar(n, lb=-np.inf), model.addMVar(n)
    z = model.addMVar(n, vtype="B")
    model.addConstr(u >= beta)
    model.addConstr(u >= -beta)
    model.addConstr(z.sum() <= 0.8 * 64)
    for j in range(n):
        model.addGenConstrIndicator(z[j].item(), False, beta[j].item() == 0)
    model.setObjective(beta @ (X.T @ X + 5 * np.eye(n)) @ beta - 2 * (X.T @ y) @ beta + u.sum() + y @ y)
    model.Params.MIPGap, model.Params.TimeLimit = 1e-6, 300
    model.optimize()
    assert model.Status == 2, model.Status
    return {"objective": model.ObjVal, "without_predictors": 2621009.1244}


@case(
    "fusion-intro/fusion.py", "The notebook draws its data without a seed, so its printed objectives differ.", rtol=1e-5
)
def fusion_intro_regression():
    A, b, f, lamb = (np.array(load("fusion")[name]) for name in ("A", "b", "f", "lamb"))
    x = cp.Variable(6)
    norm, cut = cp.norm(A @ x + b), [f @ x >= 1]
    out = {}
    for name, objective, constraints in (
        ("regression", norm, []),
        ("restricted", norm, cut),
        ("exponential", norm + lamb @ cp.exp(x), cut),
    ):
        out[name] = {"objective": cone(cp.Minimize(objective), constraints), "x": x.value.copy()}
    return out


@case(
    "fusion-intro/fusion.py",
    "X is published with 8 decimals; the objective is the sum of its elements.",
    kind="published",
    published=["1.32537831 1.19684649 1.45107744 1.49298531", "1.88959517 1.94416765"],
)
def fusion_intro_semidefinite():
    X = [
        [1.14650871, 1.32537831, 1.19684649, 1.45107744, 1.49298531],
        [1.32537831, 1.53215379, 1.38356941, 1.67746355, 1.72590956],
        [1.19684649, 1.38356941, 1.24939437, 1.5147874, 1.55853525],
        [1.45107744, 1.67746355, 1.5147874, 1.83655452, 1.88959517],
        [1.49298531, 1.72590956, 1.55853525, 1.88959517, 1.94416765],
    ]
    return {"objective": np.sum(X), "X": X}


@case(
    "pwl-convex-approximation/pwl-convex-approximation.py",
    "The export prints 0.212510886. CLARABEL, CPLEX and COPT agree on 0.212507319 for the data drawn with the seed of "
    "the notebook, so this value is used.",
)
def convex_function_fit():
    data = load("convex_function")
    X, y = np.array(data["X"]), np.array(data["y"])
    n = len(y)
    at, on = (index.ravel() for index in np.meshgrid(range(n), range(n), indexing="ij"))
    t, s = cp.Variable(n), cp.Variable((n, 2))
    slope = sum(cp.multiply((X[at] - X[on])[:, c], s[:, c][on]) for c in range(2))
    return {"objective": cone(cp.Minimize(cp.sum_squares(t - y)), [t[on] + slope <= t[at]])}


# ---------------------------------------------------------------------------------------------------- published


@case("max-volume-cuboid/maxVolumeCuboid.py", kind="published", published=["5.316821124374397"])
def max_volume_cuboid():
    return {"objective": 5.316821124374397 ** (1 / 3), "volume": 5.316821124374397}


@case(
    "gp-toolbox/gptoolbox.py",
    "The first objective is published. The point printed with it is only accurate to 4e-5, so x is computed. The other "
    "values are closed forms or limits; x^2 and x^-3 have no minimum for x > 0.",
    published=["10.981643"],
)
def geometric_programs():

    def point(x):
        # both constraints are active because the objective increases in y and z
        y = 2 / (1 - 0.1 * x**0.5)
        return {"x": x, "y": y, "z": 1 / (1 - y / x**2)}

    def objective(x):
        return x + point(x)["y"] ** 2 * point(x)["z"]

    best = minimize_scalar(objective, bounds=(2, 6), method="bounded", options={"xatol": 1e-10})
    value = best.fun
    assert abs(value - 10.981643) < 1e-6, value
    root = 1.5**0.2
    return {
        "objective": value,
        "tutorial": {"x": point(best.x)},
        "both_signs": {"objective": root**2 + root**-3, "x": {"x": root}},
        "only_positive": {"status": "no optimal solution"},
        "only_negative": {"status": "no optimal solution"},
        "constrained": {"objective": 1},
    }


@case(
    "transformer-design/transformerdesign.py",
    "Published are the logarithm of the objective and a table with two decimals; the tolerance covers its rounding.",
    kind="published",
    rtol=3e-3,
    published=["1.5213951550e+00", "84.58", "99.53", "61.56", "108.93"],
)
def transformer_design():
    return {
        "objective": np.exp(1.5213951550),
        "flux_density_mT": 84.58,
        "current_density_A_per_mm2": 2.99,
        "core_loss_W": 1.33,
        "copper_loss_W": 3.25,
        "core_mass_g": 61.56,
        "copper_mass_g": 108.93,
        "efficiency_percent": 99.53,
    }


@case(
    "sinr-optimization/sinr-optimization.py",
    "Published are the logarithm of the largest worst ratio and the sum of inverses; the two linear programs, one of "
    "them without code in the tutorial, are computed.",
    published=["-7.7653439245e-01", "2.2330865542e+00"],
)
def sinr_optimization():
    gain = np.array(
        [
            [1, 0.1, 0.2, 0.1, 0],
            [0.1, 1, 0.1, 0.1, 0],
            [0.2, 0.1, 2, 0.2, 0.2],
            [0.1, 0.1, 0.2, 1, 0.1],
            [0, 0, 0.2, 0.1, 1],
        ]
    )
    signal = np.diag(np.diag(gain))
    least = lp(np.ones(5), A_ub=2 * (gain - signal) - signal, b_ub=-0.02 * np.ones(5))
    return {
        "objective": np.exp(0.77653439245),
        "log_worst": 0.77653439245,
        "ratios_max_worst": [np.exp(0.77653439245)] * 5,
        "least_power": least.fun,
        "best_ratio": 0.5 * gain.max() / 0.01,
        "sum_of_inverses": 2.2330865542,
    }


@case(
    "filterdesign/filterdesign.py",
    kind="published",
    published=["7.2731599680e-02", "-0.05156956, -0.01627207", "-0.00952669"],
)
def filter_design():
    return {"objective": 7.2731599680e-02}


@case(
    "kmeans-clustering/kmeans.py",
    kind="published",
    published=["2.990062629196e+01", "2.085286741329e+01"],
)
def kmeans():
    return {"squared": {"objective": 29.90062629196}, "euclidean": {"objective": 20.85286741329}}


@case(
    "hierarchical-model/hierarchical.py",
    kind="published",
    published=["133.695", "261.5297", "330.5364", "355.593", "379.2744", "381.6144", "397.053", "398.6881", "412.1193"],
)
def hierarchical_assignment():
    affinity = [261.5297, 330.5364, 355.593, 355.593, 355.593, 379.2744, 381.6144, 397.053, 397.053, 398.6881, 412.1193]
    return {"objective": 133.695, "affinity": affinity}


@case(
    "f-sparc/fsparc.py",
    "Published for the instance with 15 channels, solved with a gap of at most 1e-4 and a feasibility tolerance of "
    "4e-9; the MIP with tangents gives 20.886246523. The power is printed with three decimals. The instance with 10 "
    "channels has no reference.",
    kind="published",
    rtol=2e-5,
    published=["2.088624352860e+01", "used 14.422"],
)
def fsparc():
    return {"objective": 20.8862435286, "15_3_0.85": {"used_power": 14.422}}


# ---------------------------------------------------------------------------------------------------- convex models


@case("mle-convex-density-function/MLEConvexDensityFunction.py", "The notebook draws its samples without a seed.")
def convex_density():
    y = np.array(load("exponential_samples")["y"])

    def estimate(y, weight):
        gap = np.diff(y)
        x = cp.Variable(len(y))
        slopes = cp.multiply(1 / gap, x[1:] - x[:-1])
        limits = [slopes[1:] >= slopes[:-1], gap @ (x[1:] + x[:-1]) / 2 == 1]
        return cone(cp.Maximize(np.array(weight) @ cp.log(x)), limits), x.value

    objective, x = estimate(y, np.ones(len(y)))
    parts = np.split(y, np.flatnonzero(np.diff(y) > 0.01) + 1)
    return {
        "objective": objective,
        "geometric_mean": np.exp(objective / len(y)),
        "clusters": len(parts),
        "clustered": estimate(np.array([part.mean() for part in parts]), [len(part) for part in parts])[0],
    }


@case("truss-design/TrussTopology.py", "The export prints 0.5701.", published=["0.5701"])
def truss_topology():
    forces = np.array(
        [[0.0008, 1.0668, 0.2944], [0.0003, 0.0593, -1.3362], [-0.0006, -0.0956, 0.7143], [-1.0003, -0.8323, 1.6236]]
    )
    geometry = np.array([[1, 0, 0.5, 0, 0], [0, 0, -0.5, -1, 0], [0, 0.5, 0, 0, 1], [0, 0.5, 0, 1, 0]])
    t, s = cp.Variable(5), cp.Variable((5, 3))
    worst = [cp.sum([cp.quad_over_lin(s[i, k], 2 * t[i]) for i in range(5)]) for k in range(3)]
    value = cone(cp.Minimize(cp.max(cp.hstack(worst))), [cp.sum(t) <= 10, geometry @ s == forces])
    assert f"{value:.4f}" == "0.5701"
    return {"objective": value}


def strings():
    def chain(n, length):
        return {(i, i + 1): length for i in range(n - 1)}

    network = {(0, 1): 1, (1, 2): 1, (2, 3): 1, (1, 4): 1, (4, 5): 0.3, (5, 2): 1, (5, 6): 0.5, (1, 3): 8}
    return {
        "small": ([0, 1.1, 0], {(0, 1): 1, (1, 2): 2, (0, 2): 5}, {0: (0, 1), 2: (2, 1.3)}),
        "network": ([0, 1.1, 2.2, 0, 2.1, 2.2, 0.2], network, {0: (0, 1), 3: (2, 1)}),
        "six_weights": ([1] * 6, chain(6, 1), {0: (0, 10), 5: (3, 8)}),
        "suspended": ([1] * 20, chain(20, 0.09) | {(5, 14): 0.3}, {0: (0, 1), 13: (0.5, 0.9), 17: (0.7, 1.1)}),
    }


def equilibrium(name, stiffness=None):
    weights, lengths, fixed = strings()[name]
    x = cp.Variable((len(weights), 2))
    first, second = (np.array([pair[k] for pair in lengths]) for k in (0, 1))
    distance = cp.norm(x[first] - x[second], axis=1)
    length = np.array(list(lengths.values()), dtype=float)
    energy = 9.81 * np.array(weights) @ x[:, 1]
    limits = [x[k] == np.array(position) for k, position in fixed.items()]
    if stiffness:
        stretch = cp.Variable(len(lengths), nonneg=True)
        limits.append(distance <= length + stretch)
        energy += stiffness / 2 * cp.sum_squares(stretch)
    else:
        limits.append(distance <= length)
    return cone(cp.Minimize(energy), limits), x.value


@case("equilibrium/equilibrium.py", "Upstream shows only plots.")
def string_equilibrium():
    out = {name: {"objective": equilibrium(name)[0]} for name in ("small", "network", "six_weights", "suspended")}
    # chain of 1000 points: the slope of string k is proportional to k - 499
    steps = np.arange(999) - 499

    def width(scale):
        return np.sum(0.001 / np.sqrt(1 + (steps * scale) ** 2))

    slope = steps * brentq(lambda scale: width(scale) - 0.7, 1e-6, 1, xtol=1e-16)
    height = np.r_[1, 1 + np.cumsum(0.001 * slope / np.sqrt(1 + slope**2))]
    return out | {"catenary": {"objective": 9.81 * height.sum(), "lowest": height.min()}}


@case("equilibrium/equilibrium.py", "Equal to the energies of the primal problem.")
def string_forces():
    return {name: {"objective": equilibrium(name)[0]} for name in ("small", "network", "six_weights", "suspended")}


@case("equilibrium/equilibrium.py", "Upstream shows only plots.")
def spring_equilibrium():
    return {
        "network": {"objective": equilibrium("network", 80)[0]},
        "suspended": {"objective": equilibrium("suspended", 800)[0]},
    }


def enclosing(points):
    points = np.array(points)
    center = cp.Variable(points.shape[1])
    value = cone(cp.Minimize(cp.max(cp.norm(points - cp.reshape(center, (1, points.shape[1]), order="C"), axis=1))))
    # the exact circle through the outermost points; all others must be inside
    outer = points[np.argsort(-np.linalg.norm(points - center.value, axis=1))[:12]]
    for size in (2, 3):
        for first, *rest in combinations(outer, size):
            rest = np.array(rest)
            matrix, right = 2 * (rest - first), (rest**2).sum(axis=1) - first @ first
            exact = np.linalg.lstsq(matrix, right, rcond=None)[0] if size == 3 else (first + rest[0]) / 2
            radius = np.linalg.norm(first - exact)
            if np.linalg.norm(points - exact, axis=1).max() <= radius + 1e-9 and radius < value + 1e-6:
                return radius, exact
    raise AssertionError("no circle found")


@case("minimum-ellipsoid/minimum-ellipsoid.py", "The notebook draws its points without a seed.", rtol=1e-5)
def minimum_sphere():
    radius, center = enclosing(load("sphere")["points"])
    return {"objective": radius, "center": center, "dual": radius}


# ---------------------------------------------------------------------------------------------------- disks


def candidates(points):
    """Smallest disks that are determined by one, two or three points, and the points they contain."""
    points = np.array(points)
    disks = [(p, 0.0) for p in points]
    disks += [((p + q) / 2, np.linalg.norm(p - q) / 2) for p, q in combinations(points, 2)]
    for p, q, r in combinations(points, 3):
        matrix = 2 * np.array([q - p, r - p])
        center = np.linalg.solve(matrix, [q @ q - p @ p, r @ r - p @ p])
        disks.append((center, np.linalg.norm(center - p)))
    radius = np.array([r for _, r in disks])
    return radius, contains(points, np.array([c for c, _ in disks]), radius)


def contains(points, centers, radius):
    distance = np.linalg.norm(np.array(points)[:, None] - centers[None], axis=2)
    return distance <= radius + 1e-9


def cheapest_cover(points, k, power):
    """Optimal choice of k candidates: every optimal disk can be shrunk to a candidate."""
    radius, covers = candidates(points)
    # keep the smallest candidate for each covered set
    best = {}
    for d in np.argsort(radius, kind="stable"):
        best.setdefault(covers[:, d].tobytes(), d)
    kept = np.array(sorted(best.values()))
    x = cp.Variable(len(kept), boolean=True)
    limits = [covers[:, kept].astype(float) @ x >= 1, cp.sum(x) <= k]
    return cone(cp.Minimize(radius[kept] ** power @ x), limits, solver=cp.HIGHS, mip_rel_gap=0)


def most_covered(points, k, radius):
    """Every disk can be moved until two points are on its border or it is centred at a point."""
    points = np.array(points)
    centers = list(points)
    for p, q in combinations(points, 2):
        half = np.linalg.norm(q - p) / 2
        if half <= radius:
            normal = np.array([p[1] - q[1], q[0] - p[0]]) / (2 * half)
            height = np.sqrt(radius**2 - half**2)
            centers += [(p + q) / 2 + height * normal, (p + q) / 2 - height * normal]
    covers = np.unique(contains(points, np.array(centers), radius), axis=1)
    if k == 1:
        return int(covers.sum(axis=0).max())
    x, t = cp.Variable(covers.shape[1], boolean=True), cp.Variable(len(points), nonneg=True)
    limits = [t <= 1, t <= covers.astype(float) @ x, cp.sum(x) <= k]
    return round(cone(cp.Maximize(cp.sum(t)), limits, solver=cp.HIGHS, mip_rel_gap=0))


DISKS = "facility-location/small_disks.py"
RANDOM_DISKS = "The notebook draws its points without a seed."


@case(DISKS, RANDOM_DISKS)
def small_disks_1_enclosing():
    radius, center = enclosing(load("disks")["normal_1000"])
    return {"objective": radius, "center": center}


@case(DISKS, RANDOM_DISKS + " Reference by enumeration of the disks through two points.")
def small_disks_2_coverage():
    return {"objective": most_covered(load("disks")["uniform_100"], 1, 0.25)}


@case(DISKS, RANDOM_DISKS + " Reference by a choice among the disks determined by two or three points.")
def small_disks_3_radii():
    return {"objective": cheapest_cover(load("disks")["uniform_20"], 3, 1)}


@case(DISKS, RANDOM_DISKS + " Reference by a choice among the disks determined by two or three points.")
def small_disks_4_area():
    return {
        name: np.sqrt(cheapest_cover(load("disks")[name], 3, 2)) for name in ("uniform_7", "uniform_12", "uniform_20")
    }


@case("facility-location/disks.py", RANDOM_DISKS + " Reference by a choice among the disks through two points.")
def small_disks_5_k_coverage():
    names = [f"{kind}_{n}" for kind in ("uniform", "normal") for n in (7, 12, 20)]
    return {name: most_covered(load("disks")[name], 3, 0.1) for name in names}


# ---------------------------------------------------------------------------------------------------- discrete models


def binary_program(Q, P):
    model = grb.Model(env=ENV)
    x = model.addMVar(len(P), vtype="B")
    model.setObjective(x @ Q @ x + P @ x)
    model.optimize()
    assert model.Status == 2
    return model.ObjVal, np.rint(x.X).astype(int)


def biqmac(name):
    lines = [line.split() for line in (DATA / name).read_text().strip().splitlines()]
    Q = np.zeros((int(lines[0][0]),) * 2)
    for a, b, v in lines[1:]:
        Q[int(a) - 1, int(b) - 1] = Q[int(b) - 1, int(a) - 1] = int(v)
    return Q


@case("binary-quadratic/qp.py, example.py", "The notebook draws its matrix without a seed. Reference by Gurobi.")
def binary_quadratic():
    data = load("binary_quadratic")
    value, x = binary_program(np.array(data["Q"]), np.array(data["P"]))
    out = {"objective": value, "random_25": {"objective": value, "x": x}}
    for name in ("bqp50-1", "bqp100-1", "gka4a"):
        Q = biqmac(f"{name}.sparse")
        out[name] = {"objective": binary_program(Q, np.zeros(len(Q)))[0]}
    return out


@case(
    "binary-quadratic/binquad.py, branchbound.py",
    "The notebook draws its matrix without a seed. Reference by Gurobi, the root bound by the semidefinite relaxation "
    "in CVXPY.",
)
def binary_quadratic_branch_and_bound():
    data = load("binary_quadratic")
    Q, P = np.array(data["Q"]), np.array(data["P"])
    value, x = binary_program(Q, P)
    Z = cp.Variable((26, 26), PSD=True)
    limits = [Z[25, 25] == 1, cp.diag(Z)[:25] == Z[:25, 25]]
    return {
        "objective": value,
        "x": x,
        "root_bound": cone(cp.Minimize(cp.trace(Q @ Z[:25, :25]) + P @ Z[:25, 25]), limits),
    }


@case("binary-quadratic/bls.py", "Upstream draws its data at random. Reference by Gurobi.")
def binary_least_squares():
    data = load("binary_least_squares")
    A, b = np.array(data["A"]), np.array(data["b"])
    value, x = binary_program(A.T @ A, -2 * A.T @ b)
    return {"objective": np.sqrt(value + b @ b), "x": x}


@case(
    "exact-planar-cover/exactcover.py",
    "24 and 172 are published, as is the infeasibility of the defective square; the value of the certificate, which "
    "is scaled to weights in [-1, 1], is computed with HiGHS.",
    published=["Covered area 24, best bound found 24, total board area 33", "Covered area 172, best bound found 172"],
)
def exact_cover():
    fields = [f for f in product(range(12), range(12)) if f not in ((0, 0), (0, 11), (11, 0))]
    rows = []
    for a, b in fields:
        for covered in ([(a, b + k) for k in range(3)], [(a + k, b) for k in range(3)]):
            if set(covered) <= set(fields):
                rows.append([-float(f in covered) for f in fields])
    certificate = lp(np.ones(len(fields)), A_ub=np.array(rows), b_ub=np.zeros(len(rows)), bounds=(-1, 1)).fun
    return {
        "tetris_once": {"covered": 24},
        "tetris_holes": {"covered": 172},
        "defective_square": {"covered": None, "certificate": certificate},
        "square_21": {"covered": 441},
        "rectangle_22_27": {"covered": 594},
    }


@case(
    "iis-deletion-filter/DeletionFilter.py",
    "Reference by a MIP over the Farkas certificates: this is the only infeasible set of at most six bounds. The "
    "notebook finds another "
    "irreducible set, with seven bounds, because it tests them in a random order.",
)
def iis_deletion_filter():
    columns = ["x11", "x12", "x23", "x24", "x31", "x33", "x34"]
    supply = {"s0": ("x11 x12", 200), "s1": ("x23 x24", 1000), "s2": ("x31 x33 x34", 1000)}
    demand = {"d0": ("x11 x31", 1100), "d1": ("x12", 200), "d2": ("x23 x33", 500), "d3": ("x24 x34", 500)}

    def row(names, sign):
        return [sign * float(c in names.split()) for c in columns]

    bounds = {f"{n} <=": (row(v, 1), b) for n, (v, b) in (supply | demand).items()}
    bounds |= {f"{n} >=": (row(v, -1), -b) for n, (v, b) in demand.items()}
    bounds |= {f"{c} >= 0": (row(c, -1), 0) for c in columns}
    names = list(bounds)
    A, b = (np.array(part, dtype=float) for part in zip(*bounds.values()))
    # a set is infeasible if nonnegative multipliers of its bounds give 0 x <= -1; M = 1 is enough for these numbers
    weight, used = cp.Variable(len(names), nonneg=True), cp.Variable(len(names), boolean=True)
    limits = [A.T @ weight == 0, b @ weight == -1, weight <= used]
    found = []
    while True:
        size = cone(cp.Minimize(cp.sum(used)), limits, solver=cp.HIGHS)
        if found and size > len(found[0]) + 0.5:
            break
        found.append([name for name, chosen in zip(names, used.value) if chosen > 0.5])
        limits.append(cp.sum(used[[names.index(name) for name in found[-1]]]) <= len(found[-1]) - 1)
    print("  smallest infeasible sets:", found)
    assert len(found) == 1
    return {"size": len(found[0]), "irreducible": sorted(found[0])}


@case(
    "unitcommitment/ucpMarimo.py",
    "The day with 10 units is solved with a different formulation (sums over start-ups and shut-downs, tangents of "
    "the cost) in HiGHS. For "
    "the runs with 20 units it is tested that the cost lies between the published bound and the published solution.",
    published=["1.027162588214e+07", "1.019420094138e+07", "1.033170236397e+07", "1.023477931612e+07"],
)
def unit_commitment():
    lines = [line.split() for line in (DATA / "10_0_1_w.mod").read_text().splitlines()]
    units, demand = int(lines[2][1]), [float(v) for v in lines[10]]
    start = next(k for k, line in enumerate(lines) if line[0] == "ThermalSection") + 1
    hours = range(1, len(demand) + 1)
    shape = (units, len(demand) + 1)
    on, up, down = (cp.Variable(shape, boolean=True) for _ in range(3))
    p, square = cp.Variable(shape, nonneg=True), cp.Variable(shape, nonneg=True)
    limits, linear, quadratic = [cp.sum(p[:, 1:], axis=0) >= demand], 0, np.zeros(units)
    for i in range(units):
        row = [float(v) for v in lines[start + 2 * i][:16]]
        _, a, b, c, low, high, state, min_up, min_down, _, _, _, multiplier, charge, fixed, p0 = row
        ramp = [max(float(v), low) for v in lines[start + 2 * i + 1][1:]]
        state, min_up, min_down = int(state), int(min_up), int(min_down)
        remaining = (min_up if state > 0 else min_down) - abs(state)
        step = p[i, 1:] - p[i, :-1]
        limits += [p[i, 0] == p0, on[i, 0] == int(state > 0), step <= ramp[0], -step <= ramp[1]]
        limits += [on[i, t] == int(state > 0) for t in hours if t <= remaining]
        limits += [on[i, 1:] - on[i, :-1] == up[i, 1:] - down[i, 1:]]
        limits += [cp.sum(up[i, max(1, t - min_up + 1) : t + 1]) <= on[i, t] for t in hours]
        limits += [cp.sum(down[i, max(1, t - min_down + 1) : t + 1]) <= 1 - on[i, t] for t in hours]
        limits += [p[i] <= high * on[i], p[i, 1:] >= low * on[i, 1:]]
        limits += [square[i, 1:] >= 2 * g * p[i, 1:] - g**2 * on[i, 1:] for g in np.linspace(low, high, 6)]
        linear += b * cp.sum(p[i, 1:]) + c * len(demand) + fixed * cp.sum(on[i, 1:])
        linear += int(multiplier) * charge * cp.sum(up[i, 1:])
        quadratic[i] = a
    total = linear + quadratic @ cp.sum(square[:, 1:], axis=1)
    for _ in range(30):
        bound = cone(cp.Minimize(total), limits, solver=cp.HIGHS, mip_rel_gap=1e-9)
        cost = float(linear.value + quadratic @ (p.value[:, 1:] ** 2).sum(axis=1))
        print("  bound and cost", bound, cost, flush=True)
        if cost - bound < 1e-8 * cost:
            break
        limits.append(square >= 2 * cp.multiply(p.value, p) - cp.multiply(p.value**2, on))
    return {"objective": cost, "basic_within_published_bounds": True, "outages_within_published_bounds": True}


# ---------------------------------------------------------------------------------------------------- larger models


@case(
    "stochastic-risk/stochastic-risk-measures.py", "Upstream prints no values. The run with exponent 2 is an addition."
)
def cvar_portfolio():
    with open(fetch("allPrices.txt")) as f:
        prices = np.array([row[:2010] for row in islice(csv.reader(f), 100)], dtype=float)
    r = prices[:, 10:] / prices[:, :-10] - 1
    out = {}
    assets, scenarios = r.shape
    x, w, eta = cp.Variable(assets, nonneg=True), cp.Variable(scenarios, nonneg=True), cp.Variable()
    # losses are measured in percent where CLARABEL needs it
    for name, scale, risk in (
        ("cvar", 1, cp.sum(w) / scenarios),
        ("log_exp_cr", 1, cp.log_sum_exp(w - np.log(scenarios))),
        ("hmcr", 100, cp.pnorm(w, 5.9, approx=False) * scenarios ** (-1 / 5.9)),
        ("hmcr_q=2", 100, cp.norm(w, 2) * scenarios**-0.5),
    ):
        limits = [w + scale * r.T @ x + eta >= 0, scale * r.mean(axis=1) @ x >= scale * 0.005, cp.sum(x) <= 1]
        out[name] = cone(cp.Minimize(eta + risk / 0.1), limits, 1e-8) / scale
    return out


@case(
    "approx-uncertain-ineq/hard_uncertain.py",
    "Upstream shows only plots. The second approximation is computed as in the text of the notebook.",
)
def uncertain_inequalities():
    data = load("uncertain_inequalities")
    out = {"exact": [], "approximation_1": [], "approximation_2": []}
    for size in range(1, 5):
        B = np.zeros((2, 100, size, 100))
        for i, k, z, j, value in data[str(size)]:
            B[k, i, z, j] = value
        x = cp.Variable(100)
        slope = [cp.reshape(B[k].reshape(-1, 100) @ x, (100, size), order="C") for k in (0, 1)]
        shift, exp = -cp.sum(x), cp.constraints.ExpCone
        vertices = [cp.vstack([shift + s @ np.array(v) for s in slope]) for v in product((-1, 1), repeat=size)]
        out["exact"].append(cone(cp.Minimize(-shift), [cp.log_sum_exp(v, axis=0) <= 0 for v in vertices], 1e-9))

        u = [cp.Variable((100, size), nonneg=True) for _ in range(2)]
        V = [[cp.Variable((100, size), nonneg=True) for _ in range(2)] for _ in range(2)]
        bound = [cp.sum(v[0] + v[1] + u[0] + u[1], axis=1) + shift for v in V]
        rest = [s - (v[0] - v[1]) - (u[0] - u[1]) for s, v in zip(slope, V)]
        limits = [cp.log_sum_exp(cp.vstack(bound), axis=0) <= 0] + [r == 0 for r in rest]
        out["approximation_1"].append(cone(cp.Minimize(-shift), limits, 1e-9))

        r = [cp.Variable((100, size), nonneg=True) for _ in range(2)]
        scale, spare = 1 + cp.sum(r[0] + r[1], axis=1), cp.vec(r[1] - r[0], order="C")
        e, f = ([cp.Variable(n) for _ in range(2)] for n in (100, 100 * size))
        limits = [exp(b, scale, v) for b, v in zip(bound, e)] + [e[0] + e[1] <= scale]
        limits += [exp(cp.vec(g, order="C"), spare, v) for g, v in zip(rest, f)] + [f[0] + f[1] <= spare]
        out["approximation_2"].append(cone(cp.Minimize(-shift), limits, 1e-9))
    return out


@case(
    "surfacecycles/surfaceCycles.py",
    "Upstream shows only plots. Reference by HiGHS on the dual problem.",
)
def surface_cycles():
    out = {}
    for name, data in load("cycles").items():
        header, body = (DATA / f"{name}.ply").read_text().split("end_header\n")
        count = [int(line.split()[-1]) for line in header.splitlines() if line.startswith("element")]
        rows = [line.split() for line in body.splitlines()]
        points = np.array(rows[: count[0]], dtype=float)
        faces = [sorted(map(int, row[1:])) for row in rows[count[0] : sum(count)]]
        edges = sorted({pair for face in faces for pair in combinations(face, 2)})
        index = {edge: k for k, edge in enumerate(edges)}
        boundary = sparse.lil_matrix((len(faces), len(edges)))
        for k, (a, b, c) in enumerate(faces):
            boundary[k, index[b, c]], boundary[k, index[a, c]], boundary[k, index[a, b]] = 1, -1, 1
        length = np.array([np.linalg.norm(points[a] - points[b]) for a, b in edges])
        out[name] = [
            -lp(-np.array(cycle), A_eq=boundary.tocsr(), b_eq=np.zeros(len(faces)), bounds=np.c_[-length, length]).fun
            for cycle in data["cycles"]
        ]
    return out


def digits(name):
    images = np.array(load("digits")[name], dtype=float)
    side = int(images.shape[1] ** 0.5)
    cells = np.array(list(product(range(side), repeat=2)), dtype=float)
    return images / images.sum(axis=1, keepdims=True), ((cells[:, None] - cells) ** 2).sum(axis=2)


@case("wasserstein/wasserstein-bary.py", "Other images than upstream. Reference by HiGHS.")
def wasserstein_barycenter():
    images, distance = digits("ones")
    k, n = images.shape
    ship = sparse.kron(sparse.eye(k), sparse.kron(sparse.eye(n), np.ones((1, n))))
    receive = sparse.kron(sparse.eye(k), sparse.kron(np.ones((1, n)), sparse.eye(n)))
    same = sparse.vstack([-sparse.eye(n)] * k)
    A = sparse.bmat([[ship, same], [receive, None]]).tocsr()
    cost = np.r_[np.tile(distance.ravel(), k) / k, np.zeros(n)]
    return {"objective": lp(cost, A_eq=A, b_eq=np.r_[np.zeros(k * n), images.ravel()]).fun}


@case("wasserstein/wasserstein-bary-reg.py", "Other images than upstream. Reference by iterative Bregman projections.")
def wasserstein_barycenter_regularized():
    images, distance = digits("threes")
    weight = np.median(distance) / 60
    kernel = np.exp(-distance / weight)
    v = np.ones_like(images)
    for _ in range(200000):
        u = images / (v @ kernel)  # u scales the image, v the barycenter
        reached = u @ kernel
        mu = np.exp(np.log(v * reached).mean(axis=0))
        change, v = np.abs(np.log(mu / (v * reached))).max(), mu / reached
        if change < 1e-13:
            break
    plans = v[:, :, None] * kernel * (images / (v @ kernel))[:, None, :]
    used = plans > 0
    entropy = (plans[used] * np.log(plans[used])).sum()
    print("  last change", change)
    return {"objective": ((plans * distance).sum() + weight * entropy) / len(images), "barycenter": mu}


def option_tree(growth, costs, periods, horizon):
    """Rows of the budget and trading constraints A x <= b0 + bought * b1 with x = (hold, trade, bond, price)."""
    stocks = growth.shape[1]
    prices, parent, first = [np.ones(stocks)], [-1], 0
    for _ in range(periods):
        last = len(prices)
        for node in range(first, last):
            for factor in growth:
                prices.append(prices[node] * factor)
                parent.append(node)
        first = last
    nodes = len(prices)
    total = nodes * (2 * stocks + 1) + 1
    entries, b0, b1 = [], [], []

    def row(terms, right, option=0.0):
        entries.extend((len(b0), column, value) for column, value in terms)
        b0.append(right)
        b1.append(option)

    for n in range(nodes):
        budget = [(2 * nodes * stocks + n, 1.0)]
        for i in range(stocks):
            hold, trade, before = n * stocks + i, (nodes + n) * stocks + i, parent[n] * stocks + i
            for sign in (1, -1):
                row([(hold, sign), (trade, -1)] + ([(before, -sign)] if n else []), 0)
            budget += [(hold, prices[n][i]), (trade, prices[n][i] * costs[i])]
            budget += [(before, -prices[n][i])] if n else []
        if n:
            payoff = max(prices[n][0] - 1, 0) if n >= first else 0
            row([*budget, (2 * nodes * stocks + parent[n], -(1.06 ** (horizon / periods)))], 0, payoff)
        else:
            row([*budget, (total - 1, 1)], 1)
    rows, columns, values = zip(*entries)
    bounds = [(None, None)] * total
    for k in range(first * stocks, nodes * stocks):
        bounds[k] = (0, 0)
    matrix = sparse.csr_matrix((values, (rows, columns)), (len(b0), total))
    return matrix, np.array(b0), np.array(b1), bounds, np.arange(2 * nodes * stocks + first, total - 1)


def reservation(growth, costs, aversion, gamma=None, horizon=0.25, periods=5):
    """Two linear programs whose tangents of the concave utility are refined until they are exact."""
    A, b0, b1, bounds, leaves = option_tree(growth, costs, periods, horizon)
    size, count = A.shape[1], len(leaves)
    if gamma is None:
        lowest, floor = -np.inf, -8 / aversion

        def utility(w):
            return (1 - np.exp(-aversion * w)) / aversion, np.exp(-aversion * w)
    else:
        a = 1 / (1 / aversion + 1 / (gamma - 1))
        lowest = (gamma - 1) / a
        floor = lowest * 0.9 if gamma < 0 else lowest + 1e-6

        def utility(w):
            base = a / (1 - gamma) * w + 1
            return (1 - gamma) / gamma * base**gamma, a * base ** (gamma - 1)

    limited = gamma is None or gamma < 0
    if limited:
        # some of the first LPs are unbounded without limits on the holdings; it is checked that they are not reached
        for column in range((leaves[0] - 1) // 3):
            if bounds[column] == (None, None):
                bounds[column] = (-1000, 1000)

    points = [np.full(count, w) for w in (0.5, 0.8, 1, 1.2, 1.6, 2.5, 5)]
    for leaf in leaves:
        bounds[leaf] = (None if gamma is None else lowest, None)

    def tangents(w):
        value, slope = utility(w)
        rows = np.arange(count)
        block = sparse.csr_matrix((-slope, (rows, leaves)), (count, size))
        return sparse.hstack([block, sparse.eye(count)]), value - slope * w

    cuts = [tangents(w) for w in points]
    free = [(None, None)] * count
    mean = np.r_[np.zeros(size), np.full(count, 1 / count)]
    base = None

    def solve(cost, **data):
        for tolerance in (1e-10, 1e-9, 1e-8, 1e-7):  # HiGHS fails on some of the LPs with the tightest tolerance
            options = {"primal_feasibility_tolerance": tolerance, "dual_feasibility_tolerance": tolerance}
            result = linprog(cost, method="highs", options=options, **data)
            if result.status == 0:
                return result
        raise AssertionError(result.message)

    for bought in (0, 1):
        for _ in range(60):
            extra = [] if base is None else [(sparse.csr_matrix(-mean), [-base])]
            blocks = [sparse.hstack([A, sparse.csr_matrix((A.shape[0], count))]), *(c for c, _ in cuts + extra)]
            right = np.concatenate([b0 + bought * b1, *(b for _, b in cuts + extra)])
            cost = -mean if base is None else -np.eye(1, size + count, size - 1)[0]
            limits = [*bounds[:-1], (0, 0) if base is None else (None, None), *free]
            result = solve(cost, A_ub=sparse.vstack(blocks).tocsr(), b_ub=right, bounds=limits)
            wealth = np.maximum(result.x[leaves], lowest + 1e-9)
            excess = np.mean(result.x[size:] - utility(wealth)[0])
            if excess < 2e-10 * abs(base or result.fun):
                break
            cuts.append(tangents(np.maximum(wealth, floor)))  # below the floor the coefficients are huge
        else:
            print("  tangents not exact:", excess)
        assert not limited or np.abs(result.x[: (leaves[0] - 1) // 3]).max() < 999
        if base is None:
            base = -result.fun
    return -result.fun, base


def parallel(jobs):
    with ProcessPoolExecutor(3) as pool:
        return [run.result() for run in [pool.submit(reservation, *job) for job in jobs]]


def growth_factors(sigma, step):
    root = np.sqrt
    shocks = np.array([[root(2), 0], [-root(0.5), root(1.5)], [-root(0.5), -root(1.5)]])[:, : len(sigma)]
    factors = np.exp(shocks @ sigma * root(step))
    return np.exp(0.15 * step) * factors / factors.mean(axis=0)


@case(
    "option-pricing/utility-option-pricing.py",
    "The published prices differ from the computed ones by up to 7.4e-5, so the reference is computed. It "
    "uses linear programs in HiGHS with tangents of the utility.",
)
def option_pricing():
    published = {
        (0.25, 0.2): [0.0535762, 0.0536112, 0.0536810, 0.0537272, 0.0538682, 0.0541304, 0.0535267],
        (0.25, 1.0): [0.0533258, 0.0533598, 0.0534038, 0.0534565, 0.0532800],
        (9, 0.2): [0.4181738, 0.4182255, 0.4181908, 0.4181755, 0.4181516, 0.4128493, 0.4181519],
        (9, 1.0): [0.4181591, 0.4181625, 0.4182211, 0.4181503, 0.4176739],
    }
    gammas = (-4.0, -2.0, -0.9, -0.3, 0.3, 0.6)
    one, out = np.array([[0.2]]), {}
    for (years, aversion), prices in published.items():
        growth = growth_factors(one, years / 5)
        runs = parallel([(growth, [0.005], aversion, g, years) for g in (*gammas[: len(prices) - 1], None)])
        out[f"prices_{years}_years_aversion_{aversion}"] = [price for price, _ in runs]
        print("  largest difference to the published prices", max(abs(p - q) for (p, _), q in zip(runs, prices)))
        if (years, aversion) == (0.25, 0.2):
            out["utility"], out["exponential_utility"] = runs[4][1], runs[-1][1]
    # without costs the option can be replicated: the binomial price for all correlations
    up, down = np.unique(growth_factors(one, 0.05).round(12))[::-1]
    q = (1.06**0.05 - down) / (up - down)
    replication = sum(
        math.comb(5, k) * q**k * (1 - q) ** (5 - k) * max(up**k * down ** (5 - k) - 1, 0) for k in range(6)
    )
    out["two_stocks_no_cost"] = [replication / 1.06**0.25] * 5
    for name, costs in (("one", [0.005, 0]), ("two", [0.005, 0.005])):
        jobs = []
        for rho in (1, 0.5, 0, -0.5, -0.9):
            growth = growth_factors(0.2 * np.array([[1, rho], [0, np.sqrt(1 - rho**2)]]), 0.05)
            jobs.append((growth, costs, 0.2))
        out[f"two_stocks_{name}_cost"] = [price for price, _ in parallel(jobs)]
    return out


class RobustPortfolio:
    def __init__(self, returns):
        self.r = np.array(returns)
        n, m = self.r.shape
        # variables: x (m), tau, lam, s (n)
        one, eye = np.ones((n, 1)), np.eye(n)
        self.A = np.vstack(
            [np.hstack([a * self.r, b * one, 0 * one, -eye]) for a, b in ((-1, 10), (-51, -40))]
            + [np.hstack([51 * np.eye(m), np.zeros((m, 1)), -np.ones((m, 1)), np.zeros((m, n))])]
        )
        self.equal = np.r_[np.ones(m), np.zeros(n + 2)][None]
        self.bounds = [(0, None)] * m + [(None, None)] * (n + 2)

    def certificate(self, radius):
        n, m = self.r.shape
        c = np.r_[np.zeros(m + 1), radius, np.full(n, 1 / n)]
        result = lp(c, A_ub=self.A, b_ub=np.zeros(len(self.A)), A_eq=self.equal, b_eq=[1], bounds=self.bounds)
        self.x, self.tau = result.x[:m], result.x[m]
        return result.fun

    def average_cost(self, returns):
        gain = returns @ self.x
        return np.maximum(-gain + 10 * self.tau, -51 * gain - 40 * self.tau).mean()


@case("dist-robust-portfolio/SimSet1.py", "Upstream draws its samples without a seed. Reference by HiGHS.")
def distributionally_robust_portfolio():
    portfolio = RobustPortfolio(load("portfolio")["train_300"])
    return {"certificates": [portfolio.certificate(radius) for radius in np.logspace(-4, 0, 9)]}


@case(
    "dist-robust-portfolio/SimSet2.py, SimSet3.py",
    "Upstream draws its samples without a seed. Reference by HiGHS. Of several equally good "
    "radii the smallest is used.",
)
def distributionally_robust_portfolio_radius():
    data = load("portfolio")
    r = np.array(data["train_30"])
    radii = [n * 10.0**e for e in (-3, -2, -1) for n in range(1, 10)]
    chosen = []
    for fold in data["folds"]:
        part, costs = RobustPortfolio(r[fold["train"]]), []
        for radius in radii:
            part.certificate(radius)
            costs.append(part.average_cost(r[fold["test"]]))
        chosen.append(radii[int(np.argmax(np.array(costs) <= min(costs) + 1e-9))])
    reliable = np.zeros(len(radii))
    for resample in data["resamples"]:
        part = RobustPortfolio(r[resample["train"]])
        for n, radius in enumerate(radii):
            certificate = part.certificate(radius)
            reliable[n] += part.average_cost(r[resample["test"]]) <= certificate
    bootstrap = radii[int(np.argmax(reliable >= 0.9 * len(data["resamples"])))]
    full = RobustPortfolio(r)
    return {
        "holdout_radius": chosen[0],
        "holdout": RobustPortfolio(r[data["folds"][0]["train"]]).certificate(chosen[0]),
        "kfold_radius": np.mean(chosen),
        "kfold": full.certificate(np.mean(chosen)),
        "bootstrap_radius": bootstrap,
        "bootstrap": full.certificate(bootstrap),
    }


# ----------------------------------------------------------------------------------------------------


def plain(value):
    if isinstance(value, dict):
        return {key: plain(v) for key, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def check_published(checkout, source, strings):
    """The exports store the output of a cell as JSON inside the page, some of it with the quotes escaped."""
    folder = checkout / source.split("/")[0]
    text = " ".join(html.unescape(path.read_text(errors="replace")) for path in folder.glob("*.html"))
    text = re.sub(r"[\s\\]+", " ", re.sub(r"\\+n", " ", text))
    for value in strings:
        assert re.sub(r"\s+", " ", value) in text, f"{value!r} is not in the exports of {folder.name}"


def main():
    arguments = sys.argv[1:]
    checkout = Path(arguments.pop(0)) if arguments and Path(arguments[0]).is_dir() else None
    path = ROOT / "oracle" / "expected.json"
    expected = json.loads(path.read_text()) if path.exists() else {}
    for name in arguments or CASES:
        source, note, options, function = CASES[name]
        print(name, flush=True)
        published = options.get("published")
        if checkout and published:
            check_published(checkout, source, published)
        values = plain(function())
        entry = {"source": source, "kind": options.get("kind", "derived")}
        entry |= {"note": note} if note else {}
        entry |= {"rtol": options["rtol"]} if "rtol" in options else {}
        expected[f"models/{name}.py"] = entry | {"expected": values}
        path.write_text(json.dumps(dict(sorted(expected.items())), indent=1) + "\n")


if __name__ == "__main__":
    main()
