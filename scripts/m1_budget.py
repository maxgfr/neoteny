"""Step budgets of M2–M5 from the M1 smoke measurements (docs/M1.md, SPEC §4 M1).

The rule: the planned M1–M5 total stays ≤ $8; if it does not, gestation steps are cut (to a
multiple of the 400-step checkpoint interval) before the pre-registration is hashed. Prints the
largest gestation that fits, with the cost of every item, for the plan as hashed and for the
changes listed in docs/M1.md. Seconds only, $0.

    uv run python scripts/m1_budget.py
"""

from __future__ import annotations

import math

PRICE = {"a10g-small": 1.00, "l40sx1": 1.80, "cpu-upgrade": 0.03}
CAP = 8.0
SPENT_M1 = 0.58  # docs/M1.md, "Jobs and cost"
SETUP = 90  # s per job: environment, data, memmap copy, base export
PREFETCHED_L40S = 0.917  # s per spec step on l40sx1 with prefetch (round 3, docs/M1.md)
NIGHT_JOB_SETUP = 150  # s per night job of the split pilot: environment, data, base, 4 workers' context

# Measured (docs/M1.md). Gestation: one spec step of 256 x 256 tokens, bf16.
# `prefetched`: seconds per step with the batches built ahead in a forked process (neoteny.prefetch).
GEST = {
    "l40sx1": {"gpu": 0.725, "build": 0.273, "prefetched": PREFETCHED_L40S},  # full batch fits (33.5 GB)
    "a10g-small": {"gpu": 2 * 0.622, "build": 0.29, "prefetched": None},  # two half batches; needs accumulation (not implemented)
}
TWIN_GPU_FACTOR = 0.7  # 256 human sequences, no port and no store encoding
EVAL_G0_PER_CKPT = 120  # s on a10g-small, all 67k BLiMP pairs included
THRESHOLDS_CPU = 600  # s on cpu-upgrade: 1,758 day events x 0.13 s, reads, readout fit
G1_GRID = 1300  # s on a10g-small: 6,000 fold steps, 58k cached views, 25 readings, teaching

# M5: 20 lineages (14 trained, 4 store-only, A and B' on the control stream) x 10 dev nights.
DAY_EVENTS = 74_000
NIGHTS = 160  # trained lineage-nights
EVALS = 20 * 5  # lineage-evaluations at nights 1, 2, 4, 8, 10
GPU_SHARE = 1.5  # 4 processes on one GPU
OVERLAP = 1.2  # wall = OVERLAP x max(CPU days, GPU work)


def night_seconds(flavor: str, steps: int, views: int = 24, M: int = 48) -> float:
    """One arm-night: teacher cache of the fold views and of the replay views (capped at
    16 x steps, mean over 10 nights), fold steps (+15% for the 16 replay sequences), suite."""
    view_s, step_s, suite_s = {"a10g-small": (0.0071, 0.108, 5.0), "l40sx1": (0.0047, 0.0595, 4.0)}[flavor]
    replay = sum(min(16 * steps, M * views * (k - 1)) for k in range(1, 11)) / 10
    return (M * views + replay) * view_s + steps * step_s * 1.15 + suite_s


def m5(mode: str, steps: int) -> list[tuple[str, str, float]]:
    if mode == "split":  # days on cpu-upgrade (the driver job), each night and its evaluation in an a10g-small job
        gpu = (NIGHTS * night_seconds("a10g-small", steps) + EVALS * 30) / GPU_SHARE + 10 * NIGHT_JOB_SETUP
        cpu = DAY_EVENTS / 10.7 + SETUP + gpu  # the driver waits for each night job
        return [("M5 pilot nights and evaluations (10 jobs)", "a10g-small", gpu), ("M5 pilot days (driver)", "cpu-upgrade", cpu)]
    flavor = {"l40s": "l40sx1", "a10g": "a10g-small"}[mode]
    rate = {"l40sx1": 14.0, "a10g-small": 5.0}[flavor]  # day events per second, 4 processes
    gpu = (NIGHTS * night_seconds(flavor, steps) + EVALS * (20 if flavor == "l40sx1" else 30)) / GPU_SHARE
    return [("M5 pilot", flavor, OVERLAP * max(DAY_EVENTS / rate, gpu))]


def plan(steps: int, gest: str = "l40sx1", prefetch: bool = True, pilot: str = "split", night_steps: int = 400):
    g = GEST[gest]
    step_s = g["prefetched"] if prefetch else g["gpu"] + g["build"]
    twin_steps = round(steps * 0.25 * 154 / 256)
    items = [
        ("M2 gestation", gest, steps * step_s + math.ceil(steps / 400) * 6 + SETUP),
        ("M2 twin", gest, twin_steps * (g["gpu"] * TWIN_GPU_FACTOR + 0.05) + SETUP + 120),
        ("M2 G0 evaluations (4 checkpoints)", "a10g-small", 4 * EVAL_G0_PER_CKPT + SETUP),
        ("M3 thresholds", "cpu-upgrade", THRESHOLDS_CPU + SETUP),
        ("M3 G1 grid", "a10g-small", G1_GRID + SETUP),
    ] + m5(pilot, night_steps)
    costs = [(name, fl, s, PRICE[fl] * s / 3600) for name, fl, s in items]
    return costs, SPENT_M1 + sum(c for *_, c in costs), twin_steps


def largest(**kw) -> int:
    best = 0
    for steps in range(400, 12801, 400):
        if plan(steps, **kw)[1] <= CAP:
            best = steps
    return best


def main() -> None:
    steps = largest()
    costs, total, twin = plan(steps)
    print(f"as hashed: gestation {steps} steps (twin {twin}), M1-M5 ${total:.2f}")
    for name, fl, s, c in costs:
        print(f"  {name:36s} {fl:12s} {s / 60:7.1f} min  ${c:.2f}")
    print(f"  {'M1 (spent)':36s} {'':12s} {'':7s}      ${SPENT_M1:.2f}")
    print(f"  with 100 night steps in M5: ${plan(steps, night_steps=100)[1]:.2f}")
    print(f"spec plan (12,800 steps): ${plan(12800)[1]:.2f}")
    for label, kw in [("without prefetch and split (v1 draft)", {"prefetch": False, "pilot": "l40s"}),
                      ("prefetch only", {"pilot": "l40s"}), ("split only", {"prefetch": False}),
                      ("ideal prefetch (step = GPU time)", {}), ]:
        if label.startswith("ideal"):
            GEST["l40sx1"]["prefetched"], keep = GEST["l40sx1"]["gpu"], GEST["l40sx1"]["prefetched"]
            print(f"{label}: {largest(**kw)} steps")
            GEST["l40sx1"]["prefetched"] = keep
        else:
            print(f"{label}: {largest(**kw)} steps")


if __name__ == "__main__":
    main()
