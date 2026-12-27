"""Draw the learned policy's exploration quotas on the two evaluation tasks."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

TASKS = {"xor": "异或", "vote": "九列多数表决"}
QUOTAS = (0, 4, 8)
ROUNDS = range(1, 11)


def read_counts(path):
    """Each task and round must have one learned action for every paired seed."""
    counts = {(task, r): Counter() for task in TASKS for r in ROUNDS}
    seeds, seen = set(), set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] != "learned":
                continue
            task, seed = row["task"], int(row["seed"])
            r, q = int(row["round"]), int(row["quota"])
            key = task, seed, r
            if task not in TASKS or r not in ROUNDS or q not in QUOTAS or (r == 1 and q != 4):
                raise ValueError(f"Invalid learned action: {key}, quota={q}")
            if key in seen:
                raise ValueError(f"Duplicate learned action: {key}")
            seen.add(key)
            seeds.add(seed)
            counts[task, r][q] += 1
    if not seeds:
        raise ValueError("No learned actions found")
    for task, r in counts:
        missing = sorted(s for s in seeds if (task, s, r) not in seen)
        if missing:
            raise ValueError(f"Missing {task} round {r} for seeds {missing}")
    return counts, len(seeds)


def draw(counts, n):
    # A 26-unit font across a 960-unit viewBox prints at 12.28 pt at 160 mm.
    svg = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="960", height="488",
                     viewBox="0 0 960 488", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(svg, "title", id="title").text = "学得的策略在两类任务中选择的均匀抽样次数"
    ET.SubElement(svg, "desc", id="desc").text = (
        "每轮每个种子有 8 个候选。每根柱从下至上分别表示均匀抽样 0、4、8 次的种子占比。")
    ET.SubElement(svg, "rect", width="960", height="488", fill="white")
    chart = ET.SubElement(svg, "g", fill="black", **{
        "font-size": "26", "font-family": "Times New Roman, SimSun, 宋体, Noto Serif CJK SC, serif"})

    def label(x, y, value, anchor="middle"):
        item = ET.SubElement(chart, "text", x=str(x), y=str(y), **{"text-anchor": anchor})
        item.text = str(value)

    def line(x1, y1, x2, y2, width=1.8):
        ET.SubElement(chart, "line", x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2),
                      stroke="black", **{"stroke-width": str(width)})

    def bar(x, top, width, height, freq):
        # Draw each section at its exact share. A single outline keeps tiny shares visible.
        total = sum(freq.values())
        lower = round(top + height * (total - freq[0]) / total, 3)
        upper = round(top + height * freq[8] / total, 3)
        if freq[8]:
            ET.SubElement(chart, "rect", x=str(x), y=str(top), width=str(width),
                          height=str(round(upper-top, 3)))
        if freq[4]:
            # Clip diagonal lines analytically so the SVG does not need a pattern renderer.
            for offset in range(5, int(width + lower - upper) + 1, 10):
                a, b = max(0, offset - (lower - upper)), min(width, offset)
                line(x+a, upper+offset-a, x+b, upper+offset-b, 1.6)
            if freq[0]:
                line(x, lower, x+width, lower, 1.6)
        return ET.SubElement(chart, "rect", x=str(x), y=str(top), width=str(width),
                             height=str(height), fill="none", stroke="black",
                             **{"stroke-width": "1.6", "pointer-events": "all"})

    label(120, 34, "每轮均匀抽样次数", "start")
    for x, q in zip((395, 554, 713), QUOTAS):
        bar(x, 12, 35, 23, Counter({q: 1}))
        label(x+47, 33, f"{q} 次", "start")

    top, bottom = 110, 360
    for (task, name), left in zip(TASKS.items(), (85, 565)):
        label(left+190, 81, name)
        line(left, top, left, bottom)
        line(left, bottom, left+380, bottom)
        for pct in range(0, 101, 20):
            y = bottom - (bottom - top) * pct // 100
            line(left-7, y, left, y)
            label(left-12, y+8, f"{pct}%", "end")
        for r in ROUNDS:
            center = left + 23 + 37 * (r-1)
            freq = counts[task, r]
            border = bar(center-13, top, 26, bottom-top, freq)
            detail = "，".join(f"{q} 次占 {100*freq[q]/n:g}%" for q in QUOTAS)
            ET.SubElement(border, "title").text = f"{name}第 {r} 轮，{detail}"
            label(center, bottom+33, r)
        label(left+190, 431, "迭代轮次")
    label(480, 475, f"每类任务按 {n} 个种子统计占比。首轮固定 4 次，第 2 轮起由策略选择。")
    ET.indent(svg)
    return ET.tostring(svg, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing rounds.csv")
    directory = parser.parse_args().folder
    figure = draw(*read_counts(directory / "rounds.csv"))
    (directory / "quota.svg").write_text(figure, encoding="utf-8", newline="\n")
