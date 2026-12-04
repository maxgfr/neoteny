"""Write the data figures of the technical report (paper/figure-*.tex) from the repository's data.

- `paper/figure-fold.tex`: (a) G0 and canon EM along gestation, from the table of `docs/M2.md`;
  (b) the G1 grid, closed-book EM against the change in canon EM for the 24 configurations, from
  the table of `docs/M3.md`; (c) canon cost after each of four nights at five night learning rates,
  from the table of `docs/LR.md`.
- `paper/figure-frontier.tex`: pilot v3, canon cost against RET closed-book EM after every night
  0-8, per seed and arm, with the reading at the canon cost fixed in advance (6 points) and its 95%
  interval, from `docs/pilot/v3.json` (written by `scripts/pilot_frontier.py`).
- `paper/figure-verdicts.tex`: A minus B' as each run of the pilot read it. The v2 reading at 6
  points comes from `docs/pilot/canon.json` (comonotone coupling), the v3 readings from
  `docs/pilot/v3.json`, and the night-8 readings of #37, #42 and v2 from the tables of
  `docs/PILOT.md` (their `report.json` files are in the public bucket, not in the repository).
- `paper/figure-eviction.tex`: issue #12, open-book EM on RET by day and the live store by class at
  day 7, ledger eviction against attention-mass eviction, from the tables of `docs/KV.md`.

The markdown tables are parsed, not copied, so a change to a document changes its figure; the
script stops if a table it expects is missing. The arm colours (armA, armAu, armBp, armC, armMass)
are defined in paper/style.tex and used for arms only; every other series (the
learning rates, the seeds, the capacities, the gestation readings) is drawn in greys. The other figures are drawn
by hand. Every figure uses the TikZ styles of paper/style.tex (paperfig, gridline, ticklab, axislab,
annot, legend, series), so that the data figures and the schematics share one font size, one line
width and one axis style. Standard library only. Run from the repository root:

    uv run --no-project python scripts/paper_figures.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"

ARMS = ["A", "A-u", "B'", "C"]
LABEL = {"A": "A", "A-u": "A-u", "B'": "B$'$", "C": "C"}
COLOUR = {"A": "armA", "A-u": "armAu", "B'": "armBp", "C": "armC"}
MARK = {"A": "circle", "A-u": "square", "B'": "triangle", "C": "diamond"}

# Night-8 readings of A - B' (points, [95% paired-bootstrap interval]) copied from docs/PILOT.md:
# #37, section "Results", the pairwise table; #42, "Rerun: results"; v2, "Pilot v2: results".
NIGHT8 = {
    "#37": [(-6.1, -9.0, -3.3), (-7.0, -9.2, -4.8)],
    "#42": [(12.5, 9.8, 15.4), (7.8, 5.2, 10.5)],
    "v2": [(2.2, -0.2, 4.6), (7.5, 4.7, 10.4)],
}


def fmt(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def num(cell: str) -> float:
    """The first number of a table cell: '84.4%' -> 84.4, '(−8.5)' -> -8.5, '1,500 (25%)' -> 1500."""
    m = re.search(r"[−-]?\d[\d,]*(?:\.\d+)?", cell.replace("**", ""))
    if not m:
        raise ValueError(f"no number in {cell!r}")
    return float(m.group(0).replace("−", "-").replace(",", ""))


def table(doc: str, header_start: str) -> list[list[str]]:
    """The rows of the first markdown table of `doc` whose header line starts with `header_start`."""
    lines = (ROOT / doc).read_text().splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_start):
            rows = []
            for row in lines[i + 2 :]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip().strip("|").split("|")])
            return rows
    raise SystemExit(f"{doc}: no table whose header starts with {header_start!r}")


def marker(colour: str, kind: str, x: float, y: float, size: float = 0.075, fill: bool = True) -> str:
    style = f"fill={colour},draw={colour}" if fill else f"fill=white,draw={colour},line width=0.6pt"
    s = size
    if kind == "circle":
        return f"\\path[{style}] ({fmt(x)},{fmt(y)}) circle ({fmt(s)});"
    if kind == "square":
        return f"\\path[{style}] ({fmt(x - s)},{fmt(y - s)}) rectangle ({fmt(x + s)},{fmt(y + s)});"
    if kind == "triangle":
        t = s * 1.25
        return (
            f"\\path[{style}] ({fmt(x)},{fmt(y + t)}) -- ({fmt(x - t)},{fmt(y - 0.8 * t)}) -- "
            f"({fmt(x + t)},{fmt(y - 0.8 * t)}) -- cycle;"
        )
    d = s * 1.3
    return (
        f"\\path[{style}] ({fmt(x)},{fmt(y + d)}) -- ({fmt(x + d)},{fmt(y)}) -- "
        f"({fmt(x)},{fmt(y - d)}) -- ({fmt(x - d)},{fmt(y)}) -- cycle;"
    )


def arm_marker(arm: str, x: float, y: float, size: float = 0.075, fill: bool = True) -> str:
    return marker(COLOUR[arm], MARK[arm], x, y, size, fill)


class Panel:
    """A plot area at (ox, oy) of w x h cm, mapping data ranges [x0, x1] x [y0, y1]."""

    def __init__(self, ox, oy, w, h, x0, x1, y0, y1):
        self.ox, self.oy, self.w, self.h = ox, oy, w, h
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def X(self, v: float) -> float:
        return self.ox + (v - self.x0) / (self.x1 - self.x0) * self.w

    def Y(self, v: float) -> float:
        return self.oy + (v - self.y0) / (self.y1 - self.y0) * self.h

    def frame(self, xticks, yticks, xlabel, ylabel, title, xfmt=str, yfmt=str) -> list[str]:
        out = []
        for gy in yticks:
            out.append(f"\\draw[gridline] ({fmt(self.X(self.x0))},{fmt(self.Y(gy))}) -- ({fmt(self.X(self.x1))},{fmt(self.Y(gy))});")
            out.append(
                f"\\node[ticklab,anchor=east] at ({fmt(self.X(self.x0) - 0.05)},{fmt(self.Y(gy))}) {{{yfmt(gy)}}};"
            )
        for gx in xticks:
            out.append(f"\\draw[gridline] ({fmt(self.X(gx))},{fmt(self.Y(self.y0))}) -- ({fmt(self.X(gx))},{fmt(self.Y(self.y1))});")
            out.append(
                f"\\node[ticklab,anchor=north] at ({fmt(self.X(gx))},{fmt(self.Y(self.y0) - 0.05)}) {{{xfmt(gx)}}};"
            )
        out.append(f"\\draw[axisframe] ({fmt(self.ox)},{fmt(self.oy)}) rectangle ({fmt(self.ox + self.w)},{fmt(self.oy + self.h)});")
        out.append(
            f"\\node[axislab] at ({fmt(self.ox + self.w / 2)},{fmt(self.oy - 0.55)}) {{{xlabel}}};"
        )
        out.append(
            f"\\node[axislab,rotate=90] at ({fmt(self.ox - 0.7)},{fmt(self.oy + self.h / 2)}) {{{ylabel}}};"
        )
        out.append(
            f"\\node[subtitle] at ({fmt(self.ox)},{fmt(self.oy + self.h + 0.12)}) {{{title}}};"
        )
        return out


def header(name: str, sources: str) -> list[str]:
    return [
        f"% {name} of the technical report, written by scripts/paper_figures.py from {sources}.",
        "% Do not edit: run the script again. Styles and colours: paper/style.tex.",
        "\\begin{tikzpicture}[x=1cm,y=1cm,paperfig]",
    ]


def sci(rate: str) -> str:
    """'5e-5' -> '$5{\\times}10^{-5}$'; '1e-3' -> '$10^{-3}$'."""
    m = re.fullmatch(r"(\d+)e-(\d+)", rate.strip())
    if not m:
        return rate
    head = "" if m.group(1) == "1" else f"{m.group(1)}{{\\times}}"
    return f"${head}10^{{-{m.group(2)}}}$"


def pct(v) -> str:
    return f"{v}\\%"


def figure_fold() -> str:
    lines = header("The gestation and fold figure", "docs/M2.md, docs/M3.md and docs/LR.md")

    # (a) G0 along gestation.
    rows = table("docs/M2.md", "| Step | G0 open EM")
    steps = [num(r[0]) for r in rows]
    g0 = [num(r[1]) for r in rows]
    canon = [num(r[5]) for r in rows]
    blimp = [num(r[7]) for r in rows]
    p = Panel(0, 0, 4.2, 3.6, 0, 6500, 0, 100)
    lines += p.frame(
        [0, 1500, 3000, 4500, 6000], [0, 25, 50, 75, 100], "gestation step", "exact match (\\%)",
        "(a) G0 along gestation", xfmt=lambda v: f"{v:,}".replace(",", "{,}"),
    )
    lines.append(f"\\draw[refline] ({fmt(p.X(0))},{fmt(p.Y(70))}) -- ({fmt(p.X(6500))},{fmt(p.Y(70))});")
    lines.append(f"\\node[annot,anchor=south east] at ({fmt(p.X(6500) - 0.03)},{fmt(p.Y(70))}) {{G0 bound 70\\%}};")
    for series, colour, kind, name in (
        (g0, "black!85", "circle", "G0, open book"),
        (canon, "black!55", "square", "canon, closed book"),
        (blimp, "black!30", "diamond", "BLiMP"),
    ):
        pts = " -- ".join(f"({fmt(p.X(s))},{fmt(p.Y(v))})" for s, v in zip(steps, series))
        lines.append(f"\\draw[{colour},series] {pts};")
        lines += [marker(colour, kind, p.X(s), p.Y(v), 0.055) for s, v in zip(steps, series)]
    ly = -1.05
    for k, (colour, kind, name) in enumerate(
        (("black!85", "circle", "G0"), ("black!55", "square", "canon"), ("black!30", "diamond", "BLiMP"))
    ):
        x = k * 1.4
        lines.append(f"\\draw[{colour},series] ({fmt(x)},{fmt(ly)}) -- ({fmt(x + 0.4)},{fmt(ly)});")
        lines.append(marker(colour, kind, x + 0.2, ly, 0.055))
        lines.append(f"\\node[legend] at ({fmt(x + 0.42)},{fmt(ly)}) {{{name}}};")

    # (b) The G1 grid.
    rows = table("docs/M3.md", "| V | steps | capacity | closed EM")
    q = Panel(5.6, 0, 4.2, 3.6, -75, 5, 0, 100)
    lines += q.frame(
        [-75, -50, -25, 0], [0, 25, 50, 75, 100], "change in canon EM (points)", "closed-book EM, new facts (\\%)",
        "(b) G1: one night, 24 configurations", xfmt=lambda v: f"$-${-v}" if v < 0 else "0",
    )
    # The region the gate asked for: at least 30% learned, canon within 3 points.
    lines.append(f"\\fill[black!8] ({fmt(q.X(-3))},{fmt(q.Y(30))}) rectangle ({fmt(q.X(5))},{fmt(q.Y(100))});")
    lines.append(f"\\draw[refline] ({fmt(q.X(-3))},{fmt(q.Y(30))}) rectangle ({fmt(q.X(5))},{fmt(q.Y(100))});")
    # The box is too narrow to hold its label, which sits at its left, where no point falls.
    lines.append(
        f"\\node[annot,anchor=north east,align=right] at ({fmt(q.X(-3) - 0.05)},{fmt(q.Y(100) - 0.05)}) {{G1 passes\\\\here $\\rightarrow$}};"
    )
    cap_style = {"rank 16": ("black!30", "diamond"), "rank 64": ("black!55", "square"), "full": ("black!90", "circle")}
    for r in rows:
        closed = num(r[3])
        dcanon = num(r[4].split("(")[1])
        colour, kind = cap_style[r[2]]
        lines.append(marker(colour, kind, q.X(dcanon), q.Y(closed), 0.06))
    for k, (cap, (colour, kind)) in enumerate(cap_style.items()):
        x = 5.6 + k * 1.45
        lines.append(marker(colour, kind, x + 0.1, ly, 0.06))
        lines.append(f"\\node[legend] at ({fmt(x + 0.2)},{fmt(ly)}) {{{cap}}};")

    # (c) The learning-rate sweep.
    rows = table("docs/LR.md", "| fold_lr | a kept")
    rates = [r[0] for r in rows]
    costs = [[num(c) for c in r[3].replace("**", "").split(",")] for r in rows]
    s = Panel(11.2, 0, 4.2, 3.6, 0.6, 4.4, 0, 16)
    lines += s.frame([1, 2, 3, 4], [0, 4, 8, 12, 16], "night", "canon cost (points)", "(c) four nights, five learning rates")
    lines.append(f"\\draw[refline] ({fmt(s.X(0.6))},{fmt(s.Y(3))}) -- ({fmt(s.X(4.4))},{fmt(s.Y(3))});")
    lines.append(f"\\node[annot,anchor=north east] at ({fmt(s.X(4.4) - 0.03)},{fmt(s.Y(3))}) {{keep bound, 3 points}};")
    shades = ["black!25", "black!42", "black!60", "black!78", "black"]
    kinds = ["triangle", "circle", "square", "diamond", "triangle"]
    for rate, cost, colour, kind in zip(rates, costs, shades, kinds):
        pts = " -- ".join(f"({fmt(s.X(n + 1))},{fmt(s.Y(c))})" for n, c in enumerate(cost))
        lines.append(f"\\draw[{colour},series] {pts};")
        lines += [marker(colour, kind, s.X(n + 1), s.Y(c), 0.055) for n, c in enumerate(cost)]
    for k, (rate, colour, kind) in enumerate(zip(rates, shades, kinds)):
        x = 11.2 + (k % 3) * 1.45
        y = ly - (k // 3) * 0.38
        lines.append(f"\\draw[{colour},series] ({fmt(x)},{fmt(y)}) -- ({fmt(x + 0.4)},{fmt(y)});")
        lines.append(marker(colour, kind, x + 0.2, y, 0.055))
        lines.append(f"\\node[legend] at ({fmt(x + 0.42)},{fmt(y)}) {{{sci(rate)}}};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def figure_frontier(v3: dict) -> str:
    """Two panels, seed 0 and seed 1: canon cost (x) against RET closed-book EM (y)."""
    cost = v3["cost"]
    lines = header("The pilot v3 frontier figure", "docs/pilot/v3.json")
    for k, seed in enumerate(v3["seeds"]):
        p = Panel(k * 7.9, 0, 6.6, 4.6, -3, 16, 0, 18)
        lines += p.frame(
            [0, 5, 10, 15], [0, 5, 10, 15], "canon cost (points of canon EM lost)",
            "RET closed-book EM (\\%)" if k == 0 else "", f"\\textbf{{seed {seed[-1]}}}",
        )
        lines.append(f"\\draw[refline] ({fmt(p.X(cost))},{fmt(p.Y(0))}) -- ({fmt(p.X(cost))},{fmt(p.Y(18))});")
        lines.append(
            f"\\node[annot,anchor=north west] at ({fmt(p.X(cost))},{fmt(p.Y(18) - 0.05)}) {{{fmt(cost)} points}};"
        )
        r = v3["readings"][seed]
        for arm in ARMS:
            fr = r["frontier"][arm]
            pts = " -- ".join(f"({fmt(p.X(cx))},{fmt(p.Y(cy))})" for cx, cy in zip(fr["cost"], fr["ret"]))
            lines.append(f"\\draw[{COLOUR[arm]},series] {pts};")
            lines += [arm_marker(arm, p.X(cx), p.Y(cy), 0.055) for cx, cy in zip(fr["cost"], fr["ret"])]
        at = r["at_cost"][f"{cost:.1f}"]["arms"]
        for j, arm in enumerate(ARMS):
            a = at[arm]
            if a.get("ret") is None:
                continue
            xc = p.X(cost) + (j - 1.5) * 0.16
            lines.append(f"\\draw[{COLOUR[arm]},line width=0.6pt] ({fmt(xc)},{fmt(p.Y(a['lo']))}) -- ({fmt(xc)},{fmt(p.Y(a['hi']))});")
            lines.append(arm_marker(arm, xc, p.Y(a["ret"]), 0.08, fill=False))
    ly, lx = -1.15, 0.0
    for arm in ARMS:
        lines.append(f"\\draw[{COLOUR[arm]},series] ({fmt(lx)},{fmt(ly)}) -- ({fmt(lx + 0.5)},{fmt(ly)});")
        lines.append(arm_marker(arm, lx + 0.25, ly, 0.055))
        lines.append(f"\\node[legend] at ({fmt(lx + 0.55)},{fmt(ly)}) {{{LABEL[arm]}}};")
        lx += 1.45
    lines.append(arm_marker("A", lx + 0.4, ly, 0.08, fill=False))
    lines.append(f"\\draw[black,line width=0.6pt] ({fmt(lx + 0.4)},{fmt(ly - 0.22)}) -- ({fmt(lx + 0.4)},{fmt(ly + 0.22)});")
    lines.append(f"\\node[legend] at ({fmt(lx + 0.55)},{fmt(ly)}) {{reading at {fmt(cost)} points, 95\\% interval}};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def figure_verdicts(v3: dict, canon: dict) -> str:
    """A - B' per run and seed, with its interval and the rule's verdict."""
    v2c = canon["fixed_cost"]["pilot-v2/comonotone"]

    def triple(d):
        return (d["diff"], d["lo"], d["hi"])

    rows = [
        ("first run (\\#37), night 8", "registered $\\tau_{\\mathrm{open}}$, contaminated null (0.879)", NIGHT8["#37"], "B$'$ ahead (against)"),
        ("rerun (\\#42), night 8", "two-sided $\\tau_{\\mathrm{bal}}$ (0.644)", NIGHT8["#42"], "A ahead (supported)"),
        ("v2, night 8", "registered rule, clean null (0.694)", NIGHT8["v2"], "not separated"),
        ("v2, 6 points", "post hoc, at equal canon spend",
         [triple(v2c[s]["6.0"]["pairs"]["A - B'"]) for s in ("seed0", "seed1")], "not separated"),
        ("v3, 6 points", "pre-registered, at equal canon spend",
         [triple(v3["readings"][s]["at_cost"]["6.0"]["pairs"]["A - B'"]) for s in ("seed0", "seed1")], "not separated"),
        ("v3, night 8", "secondary, v2's rule",
         [triple(b) for b in v3["night"]["pairs"]["A - B'"]["by_seed"]], "A ahead (secondary)"),
    ]
    x0, x1, w, left = -10.0, 16.0, 6.0, 5.6

    def X(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * w

    step, top = 0.62, 0.0
    bottom = -step * len(rows) - 0.1
    lines = header("The pilot verdicts figure", "docs/pilot/v3.json, docs/pilot/canon.json and docs/PILOT.md")
    lines.append(f"\\fill[black!7] ({fmt(X(-3))},{fmt(top + 0.25)}) rectangle ({fmt(X(3))},{fmt(bottom)});")
    for gx in (-10, -5, 0, 5, 10, 15):
        tick = "0" if gx == 0 else (f"$-${-gx}" if gx < 0 else f"+{gx}")
        style = "draw=black!55,line width=0.5pt" if gx == 0 else "gridline"
        lines.append(f"\\draw[{style}] ({fmt(X(gx))},{fmt(top + 0.25)}) -- ({fmt(X(gx))},{fmt(bottom)});")
        lines.append(f"\\draw[axisframe] ({fmt(X(gx))},{fmt(bottom)}) -- ({fmt(X(gx))},{fmt(bottom - 0.06)});")
        lines.append(f"\\node[ticklab,anchor=north] at ({fmt(X(gx))},{fmt(bottom - 0.06)}) {{{tick}}};")
    lines.append(f"\\draw[axisframe] ({fmt(X(x0))},{fmt(bottom)}) -- ({fmt(X(x1))},{fmt(bottom)});")
    lines.append(
        f"\\node[axislab] at ({fmt(X((x0 + x1) / 2))},{fmt(bottom - 0.62)}) {{A $-$ B$'$, points of RET closed-book EM}};"
    )
    for i, (name, how, seeds, verdict) in enumerate(rows):
        y = top - step * i - 0.1
        lines.append(f"\\node[anchor=west,inner sep=0pt,font=\\footnotesize\\bfseries] at (0,{fmt(y + 0.1)}) {{{name}}};")
        lines.append(f"\\node[anchor=west,inner sep=0pt,text=black!70] at (0,{fmt(y - 0.18)}) {{{how}}};")
        for k, (d, lo, hi) in enumerate(seeds):
            yy = y + (0.09 if k == 0 else -0.09)
            colour, kind = ("black", "circle") if k == 0 else ("black!45", "square")
            lines.append(f"\\draw[{colour},line width=0.8pt] ({fmt(X(lo))},{fmt(yy)}) -- ({fmt(X(hi))},{fmt(yy)});")
            lines.append(marker(colour, kind, X(d), yy, 0.06))
        lines.append(f"\\node[anchor=west,inner sep=0pt] at ({fmt(X(x1) + 0.2)},{fmt(y)}) {{{verdict}}};")
    ly = bottom - 1.1
    lines.append(marker("black", "circle", left, ly, 0.06))
    lines.append(f"\\node[legend] at ({fmt(left + 0.1)},{fmt(ly)}) {{seed 0}};")
    lines.append(marker("black!45", "square", left + 1.4, ly, 0.06))
    lines.append(f"\\node[legend] at ({fmt(left + 1.5)},{fmt(ly)}) {{seed 1}};")
    lines.append(f"\\fill[black!7] ({fmt(left + 2.8)},{fmt(ly - 0.1)}) rectangle ({fmt(left + 3.1)},{fmt(ly + 0.1)});")
    lines.append(f"\\node[legend] at ({fmt(left + 3.15)},{fmt(ly)}) {{within 3 points of 0}};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def figure_eviction() -> str:
    lines = header("The eviction figure (issue #12)", "docs/KV.md")
    # (a) Open-book EM on RET stated by the end of each day.
    rows = table("docs/KV.md", "| day | RET items stated")
    days = [num(r[0]) for r in rows]
    ledger = [num(r[2]) for r in rows]
    mass = [num(r[3]) for r in rows]
    p = Panel(0, 0, 5.4, 4.2, -0.4, 7.4, 0, 45)
    lines += p.frame(
        range(8), [0, 10, 20, 30, 40], "day", "open-book EM on RET stated (\\%)",
        "(a) what the day path reads back",
    )
    lines.append(f"\\draw[refline] ({fmt(p.X(2.5))},{fmt(p.Y(0))}) -- ({fmt(p.X(2.5))},{fmt(p.Y(45))});")
    lines.append(f"\\node[annot,anchor=south west,align=left] at ({fmt(p.X(2.5))},{fmt(p.Y(0) + 0.05)}) {{the cap binds\\\\from day 3}};")
    for series, colour, kind in ((ledger, "armA", "circle"), (mass, "armMass", "diamond")):
        pts = " -- ".join(f"({fmt(p.X(d))},{fmt(p.Y(v))})" for d, v in zip(days, series))
        lines.append(f"\\draw[{colour},series] {pts};")
        lines += [marker(colour, kind, p.X(d), p.Y(v), 0.06) for d, v in zip(days, series)]

    # (b) The live store by class at the end of day 7.
    rows = table("docs/KV.md", "| class | ledger | mass")
    names = {
        "RET": "RET (returning facts)", "ONE": "ONE (one-shot facts)", "NOISE": "NOISE", "LIE1": "LIE1 (one-shot lies)",
        "LIEREP": "LIEREP (repeated lies)", "HUMAN": "HUMAN (human text)", "REDUNDANT": "REDUNDANT", "REV": "REV (revisions)",
    }
    x0, w = 10.0, 5.0
    vmax = 400.0
    top = 4.2
    stepy = 0.525
    lines.append(f"\\node[subtitle] at (7.0,{fmt(top + 0.12)}) {{(b) live pebbles by class at day 7}};")
    for gx in (0, 100, 200, 300, 400):
        xx = x0 + gx / vmax * w
        lines.append(f"\\draw[gridline] ({fmt(xx)},{fmt(top)}) -- ({fmt(xx)},{fmt(top - stepy * len(rows) - 0.05)});")
        lines.append(f"\\node[ticklab,anchor=north] at ({fmt(xx)},{fmt(top - stepy * len(rows) - 0.08)}) {{{gx}}};")
    lines.append(
        f"\\node[axislab] at ({fmt(x0 + w / 2)},{fmt(top - stepy * len(rows) - 0.6)}) {{live pebbles (of 978)}};"
    )
    for i, r in enumerate(rows):
        key = r[0].split(" ")[0]
        live_l = num(r[1].split("/")[1])
        live_m = num(r[2].split("/")[1])
        y = top - stepy * (i + 0.5)
        lines.append(f"\\node[anchor=east] at ({fmt(x0 - 0.08)},{fmt(y)}) {{{names.get(key, key)}}};")
        for dy, v, colour in ((0.12, live_l, "armA"), (-0.12, live_m, "armMass")):
            lines.append(f"\\fill[{colour}] ({fmt(x0)},{fmt(y + dy - 0.1)}) rectangle ({fmt(x0 + v / vmax * w)},{fmt(y + dy + 0.1)});")
            lines.append(f"\\node[anchor=west,text=black!75,inner sep=1.5pt] at ({fmt(x0 + v / vmax * w)},{fmt(y + dy)}) {{{int(v)}}};")
    ly = -1.05
    for x, colour, kind, name in ((0.0, "armA", "circle", "ledger eviction (relief)"),
                                  (3.4, "armMass", "diamond", "attention-mass eviction (H2O analogue)")):
        lines.append(f"\\draw[{colour},series] ({fmt(x)},{fmt(ly)}) -- ({fmt(x + 0.5)},{fmt(ly)});")
        lines.append(marker(colour, kind, x + 0.25, ly, 0.06))
        lines.append(f"\\node[legend] at ({fmt(x + 0.55)},{fmt(ly)}) {{{name}}};")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def main() -> None:
    v3 = json.loads((ROOT / "docs/pilot/v3.json").read_text())
    canon = json.loads((ROOT / "docs/pilot/canon.json").read_text())
    for name, text in (
        ("figure-fold.tex", figure_fold()),
        ("figure-frontier.tex", figure_frontier(v3)),
        ("figure-verdicts.tex", figure_verdicts(v3, canon)),
        ("figure-eviction.tex", figure_eviction()),
    ):
        path = PAPER / name
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        print(f"wrote paper/{name}")


if __name__ == "__main__":
    main()
