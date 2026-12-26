"""Distributionally robust portfolio for a range of radii of the Wasserstein ball (dist-robust-portfolio, SimSet1.py).

The notebook repeats this for 200 random data sets; one set with 300 samples is used here.
"""

import numpy as np
from _data import load
from _robust_portfolio import RobustPortfolio


def solve():
    returns = np.array(load("portfolio")["train_300"])
    portfolio = RobustPortfolio(*returns.shape)
    portfolio.set_data(returns)
    certificates = [portfolio.certificate(radius) for radius in np.logspace(-4, 0, 9)]
    return {
        "objective": certificates[0],
        "certificates": certificates,
        "largest_radius_weights": portfolio.x.toDense().tolist(),
    }


if __name__ == "__main__":
    print(solve())
