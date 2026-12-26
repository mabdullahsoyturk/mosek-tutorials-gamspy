# ruff: noqa: NPY002 - the notebooks use the legacy generator
"""Freeze the instances of the tutorials in data/.

    python oracle/make_data.py <checkout of MOSEK/Tutorials>

Where a tutorial sets a seed, the draws are repeated in the order of the notebook. The other tutorials draw random data
without a seed; one instance of each is drawn here with seed 0.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.datasets import load_diabetes, load_digits

SOURCE = Path(sys.argv[1])
DATA = Path(__file__).resolve().parent.parent / "data"


def write(name, **values):
    clean = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in values.items()}
    (DATA / f"{name}.json").write_text(json.dumps(clean) + "\n")


def cubic(t):
    return 1.5 * t**3 - 2 * t**2 + 0.5 * t - 1


def regression():
    np.random.seed(0)
    out = {}
    for name, n, sigma in (("lse", 100, 0.03), ("lasso", 25, 0.03), ("huber", 30, 0.005)):
        x = np.sort(np.random.uniform(0.0, 1.0, n))
        out[name] = {"x": x.tolist(), "y": (cubic(x) + np.random.normal(0.0, sigma, n)).tolist()}
    out["huber"]["x"].append(0.73)
    out["huber"]["y"].append(-0.99)
    write("polynomials", **out)
    np.random.seed(0)
    X = np.random.uniform(-1.0, 1.0, (1000, 10))
    write("regression", X=X, y=X @ np.ones(10) + np.random.normal(0.0, 0.2, 1000))


def small():
    np.random.seed(0)
    A, b = np.random.uniform(-1.0, 1.0, [10, 6]), np.random.uniform(-1.0, 1.0, [10])
    write("fusion", A=A, b=b, f=np.random.uniform(0.0, 1.0, [6]), lamb=np.random.uniform(0.0, 1.0, [6]))
    np.random.seed(5)
    cost = np.random.uniform(low=10, high=50, size=(10, 10))
    write("hierarchical", cost=cost, affinity=np.random.uniform(low=10, high=50, size=(10, 10)))
    np.random.seed(5)
    write("exponential_samples", y=np.sort(np.random.exponential(scale=1.0, size=40)))
    np.random.seed(0)
    write("sphere", points=np.random.normal(0.0, 10.0, (500, 2)))
    np.random.seed(0)
    points = [
        np.random.multivariate_normal(np.array(c) * 2, np.eye(2) * 0.7, size=7) for c in ([1, 1], [-1, -1], [-1, 3])
    ]
    write("clusters", points=np.vstack(points))
    disks = {}
    for n in (7, 12, 20, 30, 100):
        np.random.seed(1236)
        disks[f"uniform_{n}"] = [
            [x, y] for x, y in np.broadcast(np.random.uniform(0, 1, n), np.random.uniform(0, 0.3, n))
        ]
    for n in (7, 12, 20, 1000):
        np.random.seed(1236)
        disks[f"normal_{n}"] = [[x, y] for x, y in np.broadcast(np.random.normal(0, 1, n), np.random.normal(0, 1, n))]
    write("disks", **disks)


def binary_quadratic():
    np.random.seed(0)
    Q = np.random.normal(0.0, 1.0, (25, 25))
    write("binary_quadratic", Q=(Q + Q.T) / 2, P=np.random.uniform(-1.0, 3.0, 25))
    np.random.seed(1123)
    A = np.random.normal(0.0, 1.0, (30, 20))
    write("binary_least_squares", A=A, b=A @ np.random.uniform(0.0, 1.0, 20))


def convex_function():
    np.random.seed(0)
    x = np.random.uniform(-1, 1, 400).reshape(200, 2)
    response = np.sum(x * x, 1)
    y = response + np.random.normal(0, np.sqrt(np.var(response, ddof=1) / 3), 200)
    y, x = y - y.mean(), x - np.sum(x, axis=0) / 200
    write("convex_function", X=x / np.sqrt(np.sum(x**2, axis=0)), y=y / np.sqrt(np.sum(y**2)))


def uncertain_inequalities():
    out = {}
    for size in range(1, 5):
        entries = []
        for i in range(100):
            for k, seed in enumerate((i, i + 100)):
                matrix = sparse.random(size, 100, density=0.1, random_state=seed).tocoo()
                entries += [[i, k, int(z), int(j), float(v)] for z, j, v in zip(matrix.row, matrix.col, matrix.data)]
        out[str(size)] = entries
    write("uncertain_inequalities", **out)


def returns(m, n):
    return np.vstack([np.random.normal(i * 0.03, np.sqrt(0.02**2 + (i * 0.025) ** 2), n) for i in range(1, m + 1)]).T


def portfolio():
    np.random.seed(0)
    out = {"train_300": returns(10, 300)}
    data = returns(10, 30)
    folds = []
    for _ in range(5):
        order = np.random.permutation(30)
        folds.append({"train": order[:24].tolist(), "test": order[24:].tolist()})
    resamples = []
    for _ in range(10):
        order = np.random.permutation(30)
        resamples.append({"train": np.random.choice(order[:20], 30).tolist(), "test": order[20:].tolist()})
    write("portfolio", **out, train_30=data, folds=folds, resamples=resamples)


def diabetes():
    """The file downloaded by the notebook holds the diabetes data of Efron et al. with squares and products."""
    X = load_diabetes(scaled=False)
    names, main = ["age", "sex", "bmi", "map", "tc", "ldl", "hdl", "tch", "ltg", "glu"], X.data
    main = (main - main.mean(0)) / main.std(0)
    columns = [main[:, j] for j in range(10)] + [main[:, j] ** 2 for j in range(10) if j != 1]
    columns += [main[:, i] * main[:, j] for i in range(10) for j in range(i + 1, 10)]
    X_all = np.array(columns).T
    write(
        "diabetes",
        names=names,
        X=((X_all - X_all.mean(0)) / X_all.std(0)).round(10),
        y=(X.target - X.target.mean()).round(10),
    )


def digits():
    images, labels = load_digits(return_X_y=True)
    write("digits", ones=images[labels == 1][:5], threes=images[labels == 3][:2])


def read_ply(path):
    """Vertices and the sorted lists of triangles and edges of a triangulated surface."""
    lines = path.read_text().split("end_header\n")
    vertices, faces = (int(line.split()[-1]) for line in lines[0].splitlines() if line.startswith("element"))
    rows = [line.split() for line in lines[1].splitlines()]
    coordinates = np.array(rows[:vertices], dtype=float)
    triangles = [tuple(sorted(int(v) for v in row[1:])) for row in rows[vertices : vertices + faces]]
    edges = sorted({pair for a, b, c in triangles for pair in ((a, b), (a, c), (b, c))})
    return coordinates, triangles, edges


def cycles():
    """Generators of the first homology, computed as a null space like in the notebook."""
    out = {}
    for name, keep in (("torus", [0, 1]), ("surface", [2, 5])):
        coordinates, triangles, edges = read_ply(SOURCE / "surfacecycles" / f"{name}.ply")
        index = {edge: k for k, edge in enumerate(edges)}
        matrix = np.zeros((len(coordinates) + len(triangles), len(edges)))
        for k, (a, b) in enumerate(edges):
            matrix[b, k], matrix[a, k] = 1, -1
        for k, (a, b, c) in enumerate(triangles):
            for edge, sign in (((b, c), 1), ((a, c), -1), ((a, b), 1)):
                matrix[len(coordinates) + k, index[edge]] = sign
        values, vectors = np.linalg.eigh(matrix.T @ matrix)
        null = vectors[:, values < 1e-9]
        print(name, "features:", null.shape[1])
        out[name] = {
            "features": null.shape[1],
            "cycles": [(null[:, k] / np.abs(null[:, k]).max()).round(10).tolist() for k in keep],
        }
    write("cycles", **out)


def copies():
    for name in ("torus.ply", "surface.ply"):
        shutil.copy(SOURCE / "surfacecycles" / name, DATA / name)
    for name in ("10_0_1_w.mod", "20_0_3_w.mod"):
        shutil.copy(SOURCE / "unitcommitment" / "RCUC" / "T-Ramp" / name, DATA / name)
    for name in ("random_10_2_0.75.txt", "random_15_3_0.85.txt"):
        shutil.copy(SOURCE / "f-sparc" / "data" / "small-random" / name, DATA / name)
    for name in ("beasley/bqp50-1.sparse", "beasley/bqp100-1.sparse", "gka/gka4a.sparse"):
        shutil.copy(SOURCE / "binary-quadratic" / "biq" / name, DATA / Path(name).name)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for task in (
        regression,
        small,
        binary_quadratic,
        convex_function,
        uncertain_inequalities,
        portfolio,
        diabetes,
        digits,
        cycles,
        copies,
    ):
        task()
