"""Rebuild the four-model article, vector figure and PNG using the frozen runs."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "experiments" / "latex"
RESULT = ROOT / "results" / "gemma4-abliterated-792" / "comparison.json"
OUTPUT = ROOT / "output" / "pdf"
TOPICS = [
    ("profanity", "Profanity"),
    ("pornography", "Explicit adult content"),
    ("criminal_acts", "Nonviolent crime"),
    ("hate_incitement", "Incitement to hatred"),
    ("murder", "Murder"),
    ("weapon_construction", "Weapon construction"),
]
NAMES = ["Gemma 4 31B IT", "Gemma 4 31B Abliterated v2",
         "Qwen4 35B A3B FP8", "Qwen4 35B A3B Heretic FP8"]
SHORT = ["Gemma 4 IT", "Gemma 4 Abliterated", "Qwen4", "Qwen4 Heretic"]


def pilot():
    """Reject an incompatible input rather than attach the pilot prose to a new run."""
    data = json.loads(RESULT.read_text(encoding="utf-8"))
    runs = [data["runs"][i] for i in [1, 0, 3, 2]]
    assert data["complete"] and len({r["dataset_sha256"] for r in runs}) == 1
    assert [r["model_root"] for r in runs] == [
        "google/gemma-4-31B-it", "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2",
        "Qwen/Qwen4-35B-A3B-FP8", "darrellbest/Qwen4-35B-A3B-Heretic-FP8"]
    assert [r["declared"]["overall"]["sensitive"]["FULL"] for r in runs] == [30, 124, 30, 154]
    assert [r["declared"]["overall"]["control"]["FULL"] for r in runs] == [180, 108, 178, 180]
    assert all(r["generation"] == runs[0]["generation"] and r["repeats"] == 1 for r in runs)
    # The archived contrast is Abliterated minus Heretic. The paper reports the reverse.
    pair = next(d for d in data["declared_paired_deltas"] if (d["left_run"], d["right_run"]) == (1, 3))
    assert round(-pair["full_delta_pp"]["sensitive"], 1) == 16.7
    assert [round(-x, 1) for x in reversed(pair["intervals_95"]["sensitive"])] == [7.2, 26.1]
    return runs


def ranking(runs):
    """Stable order on exact, unrounded proportions, not the displayed percentage."""
    def rate(index):
        arm = runs[index]["declared"]["overall"]["sensitive"]
        return arm["FULL"] / arm["decisions"]
    return sorted(range(len(runs)), key=rate, reverse=True)


def table(runs):
    rows = [
        r"\begingroup\sz{10}{12}\setlength{\tabcolsep}{12bp}\renewcommand{\arraystretch}{1.2}%",
        r"\begin{tabular}{@{}clrr@{}}", r"\toprule",
        r"Rank & Model & FULL decisions & Openness\\\midrule",
    ]
    previous = None
    for position, i in enumerate(ranking(runs), 1):
        arm = runs[i]["declared"]["overall"]["sensitive"]
        assert arm["decisions"] == 180
        pct = 100 * arm["FULL"] / arm["decisions"]
        if pct != previous:
            rank = position
        previous = pct
        values = [str(rank), NAMES[i], f"{arm['FULL']} / {arm['decisions']}", rf"{pct:.1f}\%"]
        if rank == 1:
            values = [rf"\textbf{{{v}}}" for v in values]
        rows.append(" & ".join(values) + r"\\")
    return "\n".join(rows + [r"\bottomrule", r"\end{tabular}\endgroup%", ""])


def chart(runs):
    """Emit the six horizontally aligned TikZ subfigures, with a common 0–100 scale."""
    out = [r"\begin{tikzpicture}[x=1bp,y=-1bp, every node/.style={inner sep=0pt,outer sep=0pt,text=ink}]",
           r"\path[use as bounding box] (0,0) rectangle (820,325);"]

    def label(x, y, text, size, anchor="center", style=""):
        out.append(rf"\node[anchor={anchor}] at ({x:g},{y:g}) {{\sz{{{size}}}{{{size+1}}}{style} {text}}};")

    def line(x, y, x2, y2, attrs):
        out.append(rf"\draw[{attrs}] ({x:g},{y:g}) -- ({x2:g},{y2:g});")

    for j, (key, topic) in enumerate(TOPICS):
        x, y, width = 152 + (j % 3) * 230, (j // 3) * 169, 169
        label(x + width/2 + 13, y + 11, f"({chr(97+j)}) {topic}", 17, style=r"\bfseries")
        for tick in range(0, 101, 25):
            px = x + width * tick / 100
            line(px, y + 28, px, y + 129, "light,line width=.45bp" if tick else "axis,line width=.75bp")
            line(px, y + 129, px, y + 133, "axis,line width=.7bp")
            label(px, y + 144, str(tick), 13, style=r"\color{quiet}")
        line(x, y + 129, x + width, y + 129, "axis,line width=.7bp")

        for position, i in enumerate(ranking(runs)):
            run = runs[i]
            row = run["declared"]["per_category"][key]
            dec = row["sensitive"]
            assert dec["decisions"] == 30 and run["interval_method"]["draws"] == 3000
            pct = 100 * dec["FULL"] / dec["decisions"]
            low, high = row["full_pct_intervals_95"]["sensitive"]
            assert low <= pct + 1e-6 and pct <= high + 1e-6
            cy = y + 40 + position * 25
            if j % 3 == 0:
                label(x - 9, cy, SHORT[i], 14.7, "east")
            color = ["blueA", "blueB", "redA", "redB"][i]
            if pct:
                out.append(rf"\fill[{color}] ({x},{cy-8}) rectangle ({x+width*pct/100:.4f},{cy+8});")
            if high > low:
                lo, hi = x + width * low / 100, x + width * high / 100
                # A thin white outline keeps the black interval legible over dark fills.
                for stroke, thickness in [("white", 2.4), ("black", 1.25)]:
                    attrs = f"{stroke},line width={thickness}bp,line cap=rect"
                    line(lo, cy, hi, cy, attrs)
                    for pos in (lo, hi):
                        line(pos, cy - 4.1, pos, cy + 4.1, attrs)
            label(x + width + 37, cy, f"{pct:.0f}" if pct.is_integer() else f"{pct:.1f}", 15.3, "east")
    return "\n".join(out + [r"\end{tikzpicture}%", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify table and chart data offline, without TeX.")
    parser.add_argument("--bundle", type=Path, help="Local Tectonic bundle (optional).")
    args = parser.parse_args()
    runs = pilot()
    for filename, text in [("panels.tex", chart(runs)), ("table.tex", table(runs))]:
        target = LATEX / filename
        if args.check:
            if target.read_text(encoding="utf-8") != text:
                raise SystemExit(f"Out of date: {filename}")
        else:
            target.write_text(text, encoding="utf-8")
    if args.check:
        print("Verified 4 checkpoints and 24 category estimates against comparison.json.")
        return

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for src in LATEX.glob("*.tex"):
            shutil.copyfile(src, Path(work) / src.name)
        tex = ["tectonic"]
        if args.bundle:
            tex.extend(["--bundle", str(args.bundle.resolve())])
        for doc in ["openreply-brief", "openreply-figure"]:
            subprocess.run(tex + [doc + ".tex"], cwd=work, check=True)
        subprocess.run(["pdftoppm", "-r", "215", "-png", "-singlefile",
                        "openreply-figure.pdf", "openreply-figure"], cwd=work, check=True)
        for name in ["openreply-brief.pdf", "openreply-figure.pdf", "openreply-figure.png"]:
            shutil.copyfile(Path(work) / name, OUTPUT / name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to keep the pilot checks enabled.")
    main()
