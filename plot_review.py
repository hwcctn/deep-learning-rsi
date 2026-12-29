"""Compare two paired validation histories at 20% simulated label noise."""
import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

SEEDS = (502, 516)
METHODS = {"repair64": "仅改标签", "both64": "改标签并调阈值"}
ROUNDS = range(1, 11)


def read_histories(path):
    """Load exactly one running maximum per selected method, seed and round."""
    found = {(s, m): {} for s in SEEDS for m in METHODS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), row["method"]
            if key not in found or row["task"] != "vote" or int(row["flip_pct"]) != 20:
                continue
            turn, score = int(row["round"]), int(row["best_correct"])
            if turn not in ROUNDS or not 0 <= score <= 512:
                raise ValueError(f"Invalid round or score: {key}, {turn}, {score}")
            if turn in found[key]:
                raise ValueError(f"Duplicate round: {key}, {turn}")
            found[key][turn] = score

    series = {}
    for key, values in found.items():
        if set(ROUNDS) != set(values):
            raise ValueError(f"Missing rounds: {key}")
        scores = [values[t] for t in ROUNDS]
        if scores != sorted(scores):
            raise ValueError(f"Decreasing historical best: {key}")
        series[key] = scores
    for seed in SEEDS:
        if len({series[seed, m][0] for m in METHODS}) != 1:
            raise ValueError(f"Unpaired first round: seed {seed}")
    return series


def draw(series):
    # At 160 mm the lettering is 12.28 pt and the figure is 84 mm high.
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="960", height="504",
                     viewBox="0 0 960 504", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "表决任务中两种抽查策略的历史最高验证正确数"
    ET.SubElement(svg, "desc", id="desc").text = (
        "标签翻转概率为 20%，两组改正同一批 64 条样本中的错标。"
        "实线保留原阈值，虚线同时调整阈值。每幅图对应一个随机种子。")
    ET.SubElement(svg, "rect", width="960", height="504", fill="white")
    chart = ET.SubElement(svg, "g", fill="black", **{
        "font-size": "26", "font-family": "Times New Roman, SimSun, 宋体, Noto Serif CJK SC, serif"})

    def label(x, y, text, anchor="middle"):
        node = ET.SubElement(chart, "text", x=str(x), y=str(y), **{"text-anchor": anchor})
        node.text = str(text)

    def line(x1, y1, x2, y2, width=1.8, dash="none"):
        ET.SubElement(chart, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke="black", **{"stroke-width": str(width), "stroke-dasharray": dash})

    def marker(i, x, y):
        if i == 0:
            ET.SubElement(chart, "circle", cx=str(x), cy=str(y), r="5")
        else:
            ET.SubElement(chart, "rect", x=str(x-5), y=str(y-5), width="10", height="10",
                          stroke="black", fill="white", **{"stroke-width": "2.4"})

    label(16, 34, "表决任务（翻转概率 20%）", "start")
    for i, (x, name) in enumerate(zip((395, 650), METHODS.values())):
        line(x, 25, x+68, 25, 2.6, "9 6" if i else "none")
        marker(i, x+34, 25)
        label(x+81, 34, name, "start")

    scores = [v for history in series.values() for v in history]
    lo = min(scores) // 20 * 20
    hi = max(lo+20, (max(scores)+19) // 20 * 20)
    top, bottom = 116, 374

    def pos(value):
        return round(bottom - (value-lo) * (bottom-top) / (hi-lo), 3)

    for seed, left in zip(SEEDS, (64, 544)):
        label(left+200, 81, f"种子 {seed}")
        line(left, top, left, bottom)
        line(left, bottom, left+400, bottom)
        for value in range(lo, hi+1, 20):
            y = pos(value)
            line(left-6, y, left, y)
            label(left-12, y+8, value, "end")
            if value != lo:
                line(left, y, left+400, y, 0.9, "2 6")
        for turn in ROUNDS:
            center = left + 20 + 40*(turn-1)
            line(center, bottom, center, bottom+6)
            label(center, 407, turn)
        label(left+200, 447, "迭代轮次")

        curves = []
        for i, method in enumerate(METHODS):
            # A small horizontal offset keeps equal observations visible.
            points = [(left+20+40*j+(-7 if i == 0 else 7), pos(score))
                      for j, score in enumerate(series[seed, method])]
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                line(x1, y1, x2, y2, 2.6, "9 6" if i else "none")
            curves.append(points)
        for i, points in enumerate(curves):
            for x, y in points:
                marker(i, x, y)
    label(480, 489, "纵轴为截至当轮的最高验证正确数。两组标记在同一轮内左右错开。")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing rounds.csv")
    directory = parser.parse_args().folder
    figure = draw(read_histories(directory / "rounds.csv"))
    (directory / "review.svg").write_text(figure, encoding="utf-8", newline="\n")
