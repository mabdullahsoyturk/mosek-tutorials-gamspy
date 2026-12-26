"""Choice of the Wasserstein radius by holdout, k-fold and bootstrap (dist-robust-portfolio, SimSet2.py and SimSet3.py).

The simulations are reduced to one data set with 30 samples and ten bootstrap resamples; all splits are in
data/portfolio.json.
"""

import numpy as np
from _data import load
from _robust_portfolio import RADII, RobustPortfolio

BETA = 0.1


def solve():
    data = load("portfolio")
    returns = np.array(data["train_30"])
    samples, assets = returns.shape
    full = RobustPortfolio(samples, assets)

    chosen = []
    part = RobustPortfolio(len(data["folds"][0]["train"]), assets)
    for fold in data["folds"]:
        part.set_data(returns[fold["train"]])
        costs = []
        for radius in RADII:
            part.certificate(radius)
            costs.append(part.average_cost(returns[fold["test"]]))
        # small radii often lead to the same portfolio: take the first of the best ones
        chosen.append(RADII[int(np.argmax(np.array(costs) <= min(costs) + 1e-9))])

    reliable = np.zeros(len(RADII))
    for resample in data["resamples"]:
        full.set_data(returns[resample["train"]])
        for n, radius in enumerate(RADII):
            certificate = full.certificate(radius)
            reliable[n] += full.average_cost(returns[resample["test"]]) <= certificate
    bootstrap = RADII[int(np.argmax(reliable >= len(data["resamples"]) * (1 - BETA)))]

    part.set_data(returns[data["folds"][0]["train"]])
    full.set_data(returns)
    out = {
        "holdout_radius": chosen[0],
        "holdout": part.certificate(chosen[0]),
        "kfold_radius": float(np.mean(chosen)),
        "kfold": full.certificate(float(np.mean(chosen))),
        "bootstrap_radius": bootstrap,
        "bootstrap": full.certificate(bootstrap),
    }
    return {"objective": out["holdout"]} | out


if __name__ == "__main__":
    print(solve())
