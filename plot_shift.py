"""Plot paired test accuracy changes as validation size and label noise vary."""
import argparse
import csv
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

SIZES = (128, 512, 1024)
TASKS = ("xor", "vote")
CONDITIONS = {0: "干净验证标签", 20: "验证标签以 20% 概率翻转"}
METHODS = {"raw": "原计数", "rate": "按比例", "refit": "重新学习"}


def paired_gains(path):
    """Subtract fixed4 within each task and seed, then average tasks before seeds."""
    scores, seeds = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            task, seed = row["task"], int(row["seed"])
            size, noise = int(row["n_val"]), int(row["flip_pct"])
            method = row["method"]
            key = size, noise, seed, task, method
            if (task not in TASKS or size not in SIZES or noise not in CONDITIONS
                    or method not in (*METHODS, "fixed4")):
                raise ValueError(f"Unexpected condition: {key}")
            if key in scores:
                raise ValueError(f"Duplicate result: {key}")
            hits, total = int(row["test_correct"]), int(row["n_test"])
            if not 0 <= hits <= total or total == 0:
                raise ValueError(f"Invalid test counts: {key}")
            scores[key] = Fraction(hits, total)
            seeds.add(seed)
    if not seeds:
        raise ValueError("No results in summary.csv")

    def delta(task, seed, size, noise, method):
        prefix = size, noise, seed, task
        try:
            return scores[(*prefix, method)] - scores[(*prefix, "fixed4")]
        except KeyError as exc:
            raise ValueError(f"Missing result: {exc}") from exc

    gains = {}
    for noise in CONDITIONS:
        for size in SIZES:
            for method in METHODS:
                paired = [mean(delta(t, s, size, noise, method) for t in TASKS)
                          for s in seeds]
                gains[noise, size, method] = float(100 * mean(paired))
    return gains


def ticks(values):
    """Choose a shared scale, with at least one tick above and below zero."""
    low, high = min(0, min(values)), max(0, max(values))
    target = max((high - low) / 5, 0.01)
    unit = 10 ** math.floor(math.log10(target))
    step = next(k * unit for k in (1, 2, 2.5, 5, 10) if k * unit >= target)
    first, last = min(-1, math.floor(low / step)), max(1, math.ceil(high / step))
    return [round(i * step, 7) for i in range(first, last + 1)]


def signed(v):
    if v == 0:
        return "0.00"
    # Keep the sign and first significant digit even for differences below 0.005 pp.
    return f"{v:+.2f}" if abs(v) >= .005 else f"{v:+.1g}"


def draw(gains):
    # A 26-unit label in a 960-unit viewBox prints at 12.28 pt at 160 mm wide.
    doc = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="960", height="554",
                     viewBox="0 0 960 554", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(doc, "title", id="title").text = "验证反馈变化对测试准确率的影响"
    ET.SubElement(doc, "desc", id="desc").text = (
        "每个验证集大小下，从左至右分别是原计数、按比例和重新学习。"
        "同一种子下异或与九列多数表决等权平均，再对种子求均值。正值表示超过固定 4 次组。")
    ET.SubElement(doc, "rect", width="960", height="554", fill="white")
    chart = ET.SubElement(doc, "g", fill="black", **{
        "font-size": "26", "font-family": "Times New Roman, SimSun, 宋体, Noto Serif CJK SC, serif"})

    def label(x, y, value, anchor="middle"):
        node = ET.SubElement(chart, "text", x=str(x), y=str(y), **{"text-anchor": anchor})
        node.text = str(value).replace("-", "−")

    def line(x1, y1, x2, y2, width=1.8, dash="none"):
        ET.SubElement(chart, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke="black", **{"stroke-width": str(width), "stroke-dasharray": dash})

    def mark(i, x, y):
        if i == 0:
            ET.SubElement(chart, "circle", cx=str(x), cy=str(y), r="7.5")
        elif i == 1:
            ET.SubElement(chart, "rect", x=str(x-7), y=str(y-7), width="14", height="14",
                          stroke="black", fill="white", **{"stroke-width": "2.5"})
        else:
            ET.SubElement(chart, "polygon", points=f"{x},{y-9} {x+9},{y+7} {x-9},{y+7}")

    scale = ticks(gains.values())

    def pos(v):
        return round(336 - (v - scale[0]) * 224 / (scale[-1] - scale[0]), 3)

    label(480, 33, "相对固定 4 次均匀抽样的测试准确率差（百分点）")
    label(86, 389, "验证集样本数")
    line(6, 405, 950, 405)
    for i, name in enumerate(METHODS.values()):
        mark(i, 24, 429 + i*43)
        label(47, 438 + i*43, name, "start")
    line(6, 542, 950, 542)

    for (noise, name), left in zip(CONDITIONS.items(), (177, 590)):
        label(left+180, 79, name)
        line(left, 97, left, 352)
        for value in scale:
            y = pos(value)
            line(left-7, y, left, y)
            if value == 0:
                line(left, y, left+360, y, 2.3)
            else:
                line(left, y, left+360, y, 0.9, "2 6")
            if noise == 0:
                label(left-14, y+8, f"{value:g}", "end")
        for j, size in enumerate(SIZES):
            center = left + 60 + 120*j
            label(center, 389, size)
            for i, method in enumerate(METHODS):
                gain = gains[noise, size, method]
                x, y = center + (i-1)*25, pos(gain)
                line(x, pos(0), x, y, 2.4)
                mark(i, x, y)
                label(center, 438 + i*43, signed(gain))
    ET.indent(doc)
    return ET.tostring(doc, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing summary.csv")
    directory = parser.parse_args().folder
    figure = draw(paired_gains(directory / "summary.csv"))
    (directory / "shift.svg").write_text(figure, encoding="utf-8", newline="\n")
