"""Illustrative heat-sink sizing with synthetic measurements and prices.

Run from the project root with python -m examples.cooling.
"""

import json
from dataclasses import asdict

from inverse_design import Constraint, Observation, Problem, Variable, solve


def model(x):
    fins = x["fins"]
    speed = x["fan_fraction"]
    h = x["heat_transfer"]
    area = 0.01 + 0.004 * fins

    # A simple surrogate for thermal resistance in K/W at a given fan setting.
    def resistance(fraction):
        return 0.04 + 1 / (area * h * fraction**0.7)

    return {
        "coupon_half_speed": h * 0.5**0.7,
        "coupon_full_speed": h,
        "gap_mm": (100 - 1.2 * fins) / (fins - 1),
        "temperature_C": 25 + 180 * resistance(speed),
        "part_USD": 4 + 0.62 * fins,
        "fan_kWh": (15 * speed**3) * 12000 / 1000,
    }


def design_cooler(seed=7):
    # Calibrate the material parameter once. An optimizer must not improve a
    # product by changing a measured property to make its prediction cheaper.
    calibration = Problem(
        variables=[Variable("h", 20, 100)],
        model=lambda x: model({"fins": 20, "fan_fraction": 1, "heat_transfer": x["h"]}),
        objectives={},
        observations=[
            Observation("coupon_half_speed", 36.4, 1.5),
            Observation("coupon_full_speed", 60.5, 1.5),
        ],
    )
    fit = solve(calibration, seed=seed)
    problem = Problem(
        variables=[Variable("fins", 8, 44, step=1), Variable("fan_fraction", 0.2, 1)],
        model=lambda x: model(dict(**x, heat_transfer=fit.design["h"])),
        objectives={"part_USD": 1, "fan_kWh": 0.15},
        constraints=[
            Constraint("temperature_C", high=72, scale=10),
            Constraint("gap_mm", low=1.5),
        ],
    )
    return fit, solve(problem, seed=seed, generations=100)


if __name__ == "__main__":
    calibration, design = design_cooler()
    print(
        json.dumps(
            {"calibration": asdict(calibration), "solution": asdict(design)}, indent=2
        )
    )
