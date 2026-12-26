"""Transformer with minimal power loss as a geometric program (transformer-design/transformerdesign.py)."""

from math import pi, sqrt

from _geometric_program import solve_gp

NAMES = ["c", "t", "bw", "hw", "Np", "Ns", "Nls", "B", "J", "Pc", "Pcu", "VRr", "VRx", "Im", "h"]
CORE = {"c": 0.005, "t": 0.015, "bw": 0.010, "hw": 0.025}  # fixed core dimensions in m
POWER, PRIMARY, SECONDARY, FREQUENCY, POWER_FACTOR = 1200.0, 300.0, 75.0, 100e3, 0.80
REGULATION, NO_LOAD, TEMPERATURE_RISE = 0.03, 0.02, 65.0
LAYERS, FOIL, COPPER_FILL, LAYER_FILL, CORE_FILL = 2, 0.238e-3, 0.6, 0.9, 0.95
CORE_DENSITY, LOSS, ALPHA, BETA, SATURATION = 4800.0, 1.9e-3, 1.24, 2.0, 0.4
COPPER_DENSITY, RESISTIVITY, RESISTANCE_FACTOR = 8920.0, 2.26e-8, 1.32
MU0 = 4e-7 * pi
MU = 2000 * MU0
CONVECTION = 8 * 100**1.75


def equation(coefficient, powers):
    """A monomial equal to 1 as two inequalities."""
    return [[(coefficient, powers)], [(1 / coefficient, {v: -e for v, e in powers.items()})]]


def solve():
    current = POWER / PRIMARY
    constraints = []
    for name, value in CORE.items():
        constraints += equation(1 / value, {name: 1})
    constraints += equation(2**1.5 * pi * FREQUENCY * CORE_FILL / PRIMARY, {"Np": 1, "B": 1, "c": 1, "t": 1})
    constraints += equation(SECONDARY / PRIMARY, {"Np": 1, "Ns": -1})
    constraints += equation(2 / COPPER_FILL * current, {"Np": 1, "J": -1, "bw": -1, "hw": -1})
    constraints += equation(current / LAYER_FILL / FOIL, {"J": -1, "Np": 1, "Ns": -1, "Nls": 1, "hw": -1})

    heat = 1 / (1.42 * sqrt(2) * CONVECTION * TEMPERATURE_RISE**1.25)
    surface = {"h": 0.25, "c": -0.5, "t": -0.5, "bw": -0.5, "hw": -0.5}
    constraints.append([(heat, {"Pc": 1, **surface}), (heat, {"Pcu": 1, **surface})])
    constraints.append([(1, {"hw": 1, "h": -1}), (2, {"c": 1, "h": -1})])

    core = CORE_FILL * LOSS * CORE_DENSITY * FREQUENCY**ALPHA
    constraints.append(
        [
            (4 * core, {"B": BETA, "c": 1, "t": 1, "hw": 1, "Pc": -1}),
            (8 * core, {"B": BETA, "c": 2, "t": 1, "Pc": -1}),
            (4 * core, {"B": BETA, "c": 1, "t": 1, "bw": 1, "Pc": -1}),
        ]
    )
    copper = COPPER_FILL * RESISTANCE_FACTOR * RESISTIVITY
    constraints.append(
        [
            (4 * copper, {"c": 1, "bw": 1, "hw": 1, "J": 2, "Pcu": -1}),
            (2 * copper, {"t": 1, "bw": 1, "hw": 1, "J": 2, "Pcu": -1}),
            (pi * copper, {"bw": 2, "hw": 1, "J": 2, "Pcu": -1}),
        ]
    )
    magnetizing = sqrt(2) / MU
    constraints.append(
        [
            (magnetizing, {"B": 1, "Np": -1, "hw": 1, "Im": -1}),
            (magnetizing, {"B": 1, "Np": -1, "bw": 1, "Im": -1}),
            (2 * magnetizing, {"B": 1, "Np": -1, "c": 1, "Im": -1}),
        ]
    )
    constraints.append([(1 / SATURATION, {"B": 1})])
    idle = 1 / (NO_LOAD * current) ** 2
    constraints.append([(idle, {"Im": 2}), (idle / PRIMARY**2, {"Pc": 2})])

    drop = RESISTANCE_FACTOR * RESISTIVITY * POWER_FACTOR
    constraints.append(
        [
            (8 * drop, {"Np": 1, "c": 1, "J": 1, "VRr": -1}),
            (4 * drop, {"Np": 1, "t": 1, "J": 1, "VRr": -1}),
            (2 * pi * drop, {"Np": 1, "bw": 1, "J": 1, "VRr": -1}),
        ]
    )
    leakage = current * sqrt(1 - POWER_FACTOR**2) * FREQUENCY * MU0 * LAYERS**2 / 4
    winding = {"Np": 2, "bw": 1, "hw": -1, "VRx": -1, "Nls": 2, "Ns": -2}
    constraints.append(
        [
            (8 * pi / 3 * leakage, {**winding, "c": 1}),
            (4 * pi / 3 * leakage, {**winding, "t": 1}),
            (2 * pi**2 / 3 * leakage, {**winding, "bw": 2}),
        ]
    )
    constraints.append([(1, {"Nls": -1})])
    constraints.append([(LAYERS, {"Nls": 1, "Ns": -1})])
    constraints.append([(1 / PRIMARY / REGULATION, {"VRr": 1}), (1 / PRIMARY / REGULATION, {"VRx": 1})])

    out = solve_gp(NAMES, [(1, {"Pc": 1}), (1, {"Pcu": 1})], constraints)
    x = out["x"]
    c, t, bw, hw = CORE.values()
    core_mass = 4 * CORE_FILL * CORE_DENSITY * (c * t * hw + 2 * c**2 * t + c * t * bw)
    copper_mass = COPPER_FILL * COPPER_DENSITY * (4 * c * bw * hw + 2 * t * bw * hw + pi * bw**2 * hw)
    output = POWER * POWER_FACTOR
    return {
        "objective": out["objective"],
        "primary_turns": x["Np"],
        "secondary_turns": x["Ns"],
        "layers": x["Nls"],
        "flux_density_mT": 1000 * x["B"],
        "current_density_A_per_mm2": x["J"] / 1e6,
        "core_loss_W": x["Pc"],
        "copper_loss_W": x["Pcu"],
        "core_mass_g": 1000 * core_mass,
        "copper_mass_g": 1000 * copper_mass,
        "efficiency_percent": 100 * output / (output + out["objective"]),
    }


if __name__ == "__main__":
    print(solve())
