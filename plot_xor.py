"""Draw the cumulative discovery and per-round hit rates of the XOR experiment."""
import argparse
import csv
from pathlib import Path
from xml.etree import ElementTree as ET

MODES = ("frozen", "adaptive", "mixed")
LABELS = ("冻结", "自适应", "混合")
ROUNDS = range(1, 11)
POPULATION = 8


def rates(path):
    """Each seed contributes once per round on the left, eight candidates on the right."""
    counts = {}
    seeds = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            mode, seed, r = row["mode"], int(row["seed"]), int(row["round"])
            key = mode, seed, r
            hits = int(row["hits"])
            if mode not in MODES or r not in ROUNDS or not 0 <= hits <= POPULATION:
                raise ValueError(f"Invalid round: {key}, hits={hits}")
            if key in counts:
                raise ValueError(f"Duplicate round: {key}")
            counts[key] = hits
            seeds.add(seed)
    if not seeds:
        raise ValueError("Empty rounds.csv")
    discovery, per_round = [], []
    for mode in MODES:
        discovered = set()
        cumulative, fraction = [], []
        for r in ROUNDS:
            total = 0
            for seed in seeds:
                key = mode, seed, r
                if key not in counts:
                    raise ValueError(f"Missing round: {key}")
                hits = counts[key]
                total += hits
                if hits:
                    discovered.add(seed)
            cumulative.append(100 * len(discovered) / len(seeds))
            fraction.append(100 * total / (len(seeds) * POPULATION))
        discovery.append(cumulative)
        per_round.append(fraction)
    return discovery, per_round


def offsets(ys):
    """Separate only colliding markers. Lines and all vertical coordinates stay exact."""
    pairs = [(a, b) for a, b in ((0, 1), (0, 2), (1, 2)) if abs(ys[a] - ys[b]) < 14]
    if len(pairs) > 1:
        return (-12, 0, 12)
    result = [0, 0, 0]
    if pairs:
        a, b = pairs[0]
        result[a], result[b] = -7, 7
    return result


def draw(discovery, per_round):
    # At 160 mm width the 26-unit lettering prints at 12.28 points.
    doc = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", width="960", height="488",
                     viewBox="0 0 960 488", role="img", **{"aria-labelledby": "title desc"})
    ET.SubElement(doc, "title", id="title").text = "三种采样策略发现异或信号对的过程"
    ET.SubElement(doc, "desc", id="desc").text = (
        "左图按种子统计至当轮至少命中过一次的比例。右图以当轮全部新候选为分母。"
        "方块虚线表示冻结，圆点实线表示自适应，三角点线表示混合。")
    ET.SubElement(doc, "rect", width="960", height="488", fill="white")
    chart = ET.SubElement(doc, "g", fill="black", **{
        "font-size": "26", "font-family": "Times New Roman, SimSun, 宋体, Noto Serif CJK SC, serif"})

    def label(x, y, value, anchor="middle"):
        node = ET.SubElement(chart, "text", x=str(x), y=str(y), **{"text-anchor": anchor})
        node.text = str(value)

    def line(points, width=1.8, dash="none"):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        ET.SubElement(chart, "polyline", points=coords, stroke="black", fill="none", **{
            "stroke-width": str(width), "stroke-dasharray": dash,
            "stroke-linecap": "round", "stroke-linejoin": "round"})

    def marker(i, x, y):
        if i == 0:
            ET.SubElement(chart, "rect", x=str(x-4.5), y=str(y-4.5), width="9", height="9",
                          fill="white", stroke="black", **{"stroke-width": "2.2"})
        elif i == 1:
            ET.SubElement(chart, "circle", cx=str(x), cy=str(y), r="5")
        else:
            ET.SubElement(chart, "polygon", points=f"{x},{y-6} {x+5},{y+4} {x-5},{y+4}",
                          fill="white", stroke="black",
                          **{"stroke-width": "2", "stroke-linejoin": "round"})

    styles = ("9 6", "none", "0.7 6")
    for i, x in enumerate((160, 395, 656)):
        line([(x, 24), (x+70, 24)], 2.6, styles[i])
        marker(i, x+35, 24)
        label(x + 83, 33, LABELS[i], "start")

    def panel(left, title, series, step):
        top, bottom, width = 110, 352, 370
        center = left + width / 2
        label(center, 79, title)
        line([(left, top-5), (left, bottom+14), (left+width, bottom+14)])
        for t in range(6):
            y = round(bottom - t * (bottom-top) / 5, 2)
            line([(left-7, y), (left, y)])
            label(left-12, y+8, f"{t*step}%", "end")
        xs = [left + 22 + (width-44) * (r-1) / 9 for r in ROUNDS]
        for x, r in zip(xs, ROUNDS):
            line([(x, bottom+14), (x, bottom+20)])
            label(round(x, 2), bottom+45, r)
        label(center, 433, "迭代轮次")
        heights = [[round(bottom - value * (bottom-top) / (5*step), 2) for value in values]
                   for values in series]
        for i, row in enumerate(heights):
            line(zip(xs, row), 2.5, styles[i])
        for x, ys in zip(xs, zip(*heights)):
            for i, (y, dx) in enumerate(zip(ys, offsets(ys))):
                if dx:
                    line([(x, y), (x+dx, y)])
                marker(i, round(x+dx, 2), y)

    panel(85, "截至当轮已命中的种子占比", discovery, 20)
    peak = max(max(row) for row in per_round)
    step = next(t for t in (1, 2, 3, 4, 5, 6, 8, 10, 15, 20) if peak <= 5*t)
    panel(567, "当轮新候选的命中比例", per_round, step)
    label(480, 475, "命中指同时选中两个目标特征。相近标记横向错开，纵坐标保持原值。")
    ET.indent(doc)
    return ET.tostring(doc, encoding="unicode") + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing rounds.csv")
    directory = parser.parse_args().folder
    svg = draw(*rates(directory / "rounds.csv"))
    (directory / "discovery.svg").write_text(svg, encoding="utf-8", newline="\n")
