"""Reservation price of a call option with transaction costs (option-pricing/utility-option-pricing.py).

An investor trades along a tree with three branches in each period. The price is the largest amount the investor can pay
for the option without a loss of expected utility. The power and exponential cones become smooth constraints. Tables 3
and 10 of the notebook are repeated, the latter (two stocks) with five periods instead of nine.
"""

import gamspy as gp
import numpy as np

COST, STRIKE, WEALTH = 0.005, 1.0, 1.0
SHOCKS = np.array([[2**0.5, 0], [-(0.5**0.5), 1.5**0.5], [-(0.5**0.5), -(1.5**0.5)]])
GAMMAS = (-4.0, -2.0, -0.9, -0.3, 0.3, 0.6)


def growth_factors(sigma, step, drift=0.15):
    """Growth of the stocks in the three branches, scaled to the expected return exp(drift * step)."""
    factors = np.exp(SHOCKS[:, : len(sigma)] @ sigma * step**0.5)
    return np.exp(drift * step) * factors / factors.mean(axis=0)


class Tree:
    def __init__(self, growth, costs, periods, horizon):
        branches, stocks = growth.shape
        nodes = ["n"]
        prices = {"n": np.ones(stocks)}
        parents = []
        for node in nodes:
            if len(node) <= periods:
                for b in range(branches):
                    child = f"{node}{b}"
                    nodes.append(child)
                    parents.append((child, node))
                    prices[child] = prices[node] * growth[b]
        self.m = m = gp.Container()
        self.n = n = gp.Set(m, "n", records=nodes)
        self.p = p = gp.Alias(m, "p", n)
        self.i = i = gp.Set(m, "i", records=[f"stock{k + 1}" for k in range(stocks)])
        parent = gp.Set(m, "parent", [n, p], records=parents)
        self.leaf = gp.Set(m, "leaf", n, records=[node for node in nodes if len(node) == periods + 1])
        S = gp.Parameter(m, "S", [n, i], records=np.array([prices[node] for node in nodes]))
        theta = gp.Parameter(m, "theta", i, records=np.array(costs, dtype=float))
        payoff = gp.Parameter(m, "payoff", n, description="payoff of the option")
        payoff[n].where[self.leaf[n]] = gp.math.Max(S[n, "stock1"] - STRIKE, 0)
        self.option = gp.Parameter(m, "bought", description="1 if the option is bought")
        self.price = gp.Variable(m, "price", type="positive")
        self.price.up[...] = 1
        self.hold = hold = gp.Variable(m, "hold", domain=[n, i])
        self.trade = trade = gp.Variable(
            m, "trade", domain=[n, i], type="positive", description="absolute change of the holding"
        )
        self.bond = bond = gp.Variable(m, "bond", domain=n, description="bonds, final wealth in the leaves")
        hold.fx[n, i].where[self.leaf[n]] = 0
        change = hold[n, i] - gp.Sum(parent[n, p], hold[p, i])
        up, down = (gp.Equation(m, name, domain=[n, i]) for name in ("up", "down"))
        budget = gp.Equation(m, "budget", domain=n)
        up[n, i] = trade[n, i] >= change
        down[n, i] = trade[n, i] >= -change
        income = (WEALTH - self.option * self.price).where[gp.Ord(n) == 1]
        income = income + 1.06 ** (horizon / periods) * gp.Sum(parent[n, p], bond[p])
        budget[n] = bond[n] + gp.Sum(i, S[n, i] * (change + theta[i] * trade[n, i])) <= income + self.option * payoff[n]
        self.equations = [up, down, budget]
        self.paths = branches**periods

    def reservation_price(self, aversion, gamma=None):
        """aversion is the absolute risk aversion at the initial wealth; without gamma the utility is exponential."""
        m, n, leaf, bond = self.m, self.n, self.leaf, self.bond
        bond.l[n] = WEALTH
        bond.lo[n] = -gp.SpecialValues.POSINF
        if gamma is None:
            utility = (1 - gp.math.exp(-aversion * bond[leaf])) / aversion
        else:
            a = 1 / (1 / aversion + WEALTH / (gamma - 1))
            bond.lo[leaf] = (gamma - 1) / a + 1e-4
            utility = (1 - gamma) / gamma * gp.math.rpower(a / (1 - gamma) * bond[leaf] + 1, gamma)
        expected = gp.Sum(leaf, utility) / self.paths
        suffix = f"{len(m.getEquations())}"
        self.option[...] = 0
        self.price.l[...] = 0
        self.hold.l[n, self.i] = 0
        self.trade.l[n, self.i] = 0
        base = gp.Model(m, f"base{suffix}", equations=self.equations, problem="NLP", sense="MAX", objective=expected)
        base.solve(solver="CONOPT", solver_options=OPTIONS)
        enough = gp.Equation(m, f"enough{suffix}")
        enough[...] = expected >= base.objective_value
        self.option[...] = 1
        priced = gp.Model(
            m,
            f"priced{suffix}",
            equations=[*self.equations, enough],
            problem="NLP",
            sense="MAX",
            objective=1 * self.price,
        )
        priced.solve(solver="CONOPT", solver_options=OPTIONS)
        return base.objective_value, priced.objective_value


OPTIONS = {"Tol_Optimality": 1e-9, "Tol_Feas_Max": 1e-9}


def solve():
    out = {}
    one = np.array([[0.2]])
    for years in (0.25, 9):
        tree = Tree(growth_factors(one, years / 5), [COST], 5, years)
        for aversion, gammas in ((0.2, (*GAMMAS, None)), (1.0, (*GAMMAS[:4], None))):
            results = [tree.reservation_price(aversion, gamma) for gamma in gammas]
            out[f"prices_{years}_years_aversion_{aversion}"] = [price for _, price in results]
            if (years, aversion) == (0.25, 0.2):
                out["utility"], out["exponential_utility"] = results[4][0], results[-1][0]
    for name, costs in (("no", [0, 0]), ("one", [COST, 0]), ("two", [COST, COST])):
        prices = []
        for rho in (1, 0.5, 0, -0.5, -0.9):
            sigma = 0.2 * np.array([[1, rho], [0, (1 - rho**2) ** 0.5]])
            prices.append(Tree(growth_factors(sigma, 0.05), costs, 5, 0.25).reservation_price(0.2)[1])
        out[f"two_stocks_{name}_cost"] = prices
    return {"objective": out["prices_0.25_years_aversion_0.2"][4]} | out


if __name__ == "__main__":
    print(solve())
