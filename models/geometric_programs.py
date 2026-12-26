"""Five small geometric programs, two of them unbounded in log-space (gp-toolbox/gptoolbox.py).

The infimum 1 of the last program is not attained either: x tends to 0. MOSEK and CONOPT stop close to it.
"""

from _geometric_program import solve_gp

PROGRAMS = {  # variables, objective, posynomials that must be at most 1
    "tutorial": (
        "xyz",
        [(1, {"x": 1}), (1, {"y": 2, "z": 1})],
        [[(0.1, {"x": 0.5}), (2, {"y": -1})], [(1, {"z": -1}), (1, {"x": -2, "y": 1})]],
    ),
    "both_signs": ("x", [(1, {"x": 2}), (1, {"x": -3})], []),
    "only_positive": ("x", [(1, {"x": 2})], []),
    "only_negative": ("x", [(1, {"x": -3})], []),
    "constrained": ("xy", [(1, {"x": 2}), (1, {"y": -1})], [[(1, {"x": 1}), (1, {"y": 1})]]),
}


def solve():
    out = {name: solve_gp(*program) for name, program in PROGRAMS.items()}
    out["constrained"].pop("x")
    return {"objective": out["tutorial"]["objective"]} | out


if __name__ == "__main__":
    print(solve())
