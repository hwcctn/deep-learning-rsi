"""Plot per-seed changes in test accuracy under two initial distributions."""
import argparse
import csv
import math
from pathlib import Path
from xml.etree import ElementTree as ET

SEEDS = range(10)
STARTS = ("uniform", "prior")
LABELS = ("均匀初值", "先验初值")


def feedback_gains(path):
    """Pair adaptive and frozen scores within each seed and initialization."""
    methods = {f"{start}_{mode}" for start in STARTS for mode in ("frozen", "adaptive")}
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in methods:
                continue
            key = row["method"], int(row["seed"])
            if key in scores:
                raise ValueError(f"Duplicate measurement: {key}")
            score = float(row["test_acc"])
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid test accuracy for {key}: {score}")
            scores[key] = score
    expected = {(method, seed) for method in methods for seed in SEEDS}
    if scores.keys() != expected:
        raise ValueError(f"Missing or unexpected measurements: {sorted(expected ^ scores.keys())}")
    return [[100 * (scores[f"{start}_adaptive", s] - scores[f"{start}_frozen", s])
             for s in SEEDS] for start in STARTS]


def ticks(values):
    """Include zero and at least one tick on either side of the baseline."""
    lo, hi = min(0, min(values)), max(0, max(values))
    target = max((hi - lo) / 5, 0.01)
    unit = 10 ** math.floor(math.log10(target))
    step = next(scale * unit for scale in (1, 2, 2.5, 5, 10) if scale * unit >= target)
    start = min(-1, math.floor(lo / step))
    end = max(1, math.ceil(hi / step))
    return [round(i * step, 6) for i in range(start, end + 1)]


def draw(gains):
    # The 26-unit labels print at 12.28 pt when the figure is 160 mm wide.
    doc = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="960", height="492",
                     viewBox="0 0 960 492", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(doc, "title", id="title").text = "两种初值下各随机种子的反馈增益"
    ET.SubElement(doc, "desc", id="desc").text = (
        "比较相同初值和种子下自适应组与冻结组的测试准确率差。"
        "圆点表示均匀初值，方块表示训练集 ANOVA 排名给出的先验初值。正值表示自适应组更高。")
    ET.SubElement(doc, "rect", width="960", height="492", fill="white")
    chart = ET.SubElement(doc, "g", fill="black", **{
        "font-size": "26", "font-family": "Times New Roman, SimSun, 宋体, Noto Serif CJK SC, serif"})

    def label(x, y, value, anchor="middle"):
        node = ET.SubElement(chart, "text", x=str(x), y=str(y), **{"text-anchor": anchor})
        node.text = str(value).replace("-", "−")

    def line(x1, y1, x2, y2, width=2):
        ET.SubElement(chart, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke="black", **{"stroke-width": str(width)})

    def marker(i, x, y):
        if i == 0:
            ET.SubElement(chart, "circle", cx=str(x), cy=str(y), r="7")
        else:
            ET.SubElement(chart, "rect", x=str(x-7), y=str(y-7), width="14", height="14",
                          fill="white", stroke="black", **{"stroke-width": "2.5"})

    scale = ticks([value for group in gains for value in group])

    def height(v):
        return round(308 - (v - scale[0]) * 230 / (scale[-1] - scale[0]), 3)

    label(480, 34, "反馈增益（百分点）= 自适应组测试准确率 − 同初值冻结组测试准确率")
    left, right = 146, 946
    line(left, 59, left, 327)
    for value in scale:
        y = height(value)
        line(left-7, y, left, y)
        label(left-16, y+8, f"{value:g}", "end")
    zero = height(0)
    line(left, zero, right, zero, 2.5)

    label(130, 358, "随机种子", "end")
    line(10, 374, right, 374, 1.5)
    for i, name in enumerate(LABELS):
        marker(i, 18, 399 + 47*i)
        label(138, 408 + 47*i, name, "end")
    for seed in SEEDS:
        center = left + 40 + 80 * seed
        label(center, 358, seed)
        for i, group in enumerate(gains):
            gain = group[seed]
            x, y = center + (-13, 13)[i], height(gain)
            line(x, zero, x, y, 2.5)
            marker(i, x, y)
            label(center, 408 + 47*i, f"{gain:+.2f}" if abs(gain) >= 0.005 else "0.00")
    line(10, 473, right, 473)
    ET.indent(doc)
    return ET.tostring(doc, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing summary.csv")
    directory = parser.parse_args().folder
    chart = draw(feedback_gains(directory / "summary.csv"))
    (directory / "feedback_gain.svg").write_text(chart, encoding="utf-8", newline="\n")
