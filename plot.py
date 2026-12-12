"""Render experiment CSVs as stand-alone SVGs using only the standard library."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

MODES = ("adaptive", "frozen")
LABELS = ("自适应采样", "冻结采样")
INK, TEAL, GRID = "#1c3042", "#00796d", "#cbd5df"
WIDTH = 1100


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def label(x, y, text, size=20, anchor="middle", color=INK, bold=False):
    weight = 700 if bold else 400
    return (f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{text}</text>')


def save(path, title, height, items):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
           f'viewBox="0 0 {WIDTH} {height}" role="img">',
           f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
           *items, '</g>', '</svg>']
    path.write_text("\n".join(svg) + "\n", encoding="utf-8", newline="\n")


def curve(points, index):
    """Also used for the legend. Distinct marker shapes survive grayscale printing."""
    color = (TEAL, INK)[index]
    dash = ('', ' stroke-dasharray="10 6"')[index]
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    yield f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3.5"{dash}/>'
    for x, y in points:
        if index:
            yield (f'<rect x="{x-5:.2f}" y="{y-5:.2f}" width="10" height="10" '
                   f'fill="white" stroke="{color}" stroke-width="3"/>')
        else:
            yield f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="{color}"/>'


def axis_limits(values):
    """One percentage scale for both panels, with round tick intervals."""
    low, high = min(values), max(values)
    target = max(high - low, 0.1) / 5
    unit = 10 ** math.floor(math.log10(target))
    step = next(n * unit for n in (1, 2, 2.5, 5, 10) if n * unit >= target)
    lower = max(0, math.floor(low / step - 0.1))
    upper = min(round(100 / step), math.ceil(high / step + 0.1))
    return [round(i * step, 6) for i in range(lower, upper + 1)]


def learning(folder):
    groups = defaultdict(dict)
    for row in records(folder / "rounds.csv"):
        key = row["mode"], int(row["round"])
        if row["seed"] in groups[key]:
            raise ValueError(f"Duplicate seed for {key}")
        values = [float(row[field]) for field in ("mean_val", "best_val")]
        if not all(0 <= value <= 1 for value in values):
            raise ValueError("Expected validation accuracies between 0 and 1")
        groups[key][row["seed"]] = values
    rounds = sorted({r for _, r in groups})
    seeds = next(iter(groups.values()), {}).keys()
    if not seeds or any(groups[mode, r].keys() != seeds for mode in MODES for r in rounds):
        raise ValueError("Both modes require the same seeds in each round")
    scores = {key: [100 * mean(column) for column in zip(*group.values())]
              for key, group in groups.items()}
    ticks = axis_limits([val for pair in scores.values() for val in pair])
    items = [label(20, 33, f"验证准确率（{len(seeds)} 个种子的均值）", 21, "start")]
    for i, x in enumerate((660, 875)):
        items.extend(curve([(x, 25), (x + 52, 25)], i))
        items.append(label(x + 70, 32, LABELS[i], 21, "start"))

    def y(value):
        return 376 - (value - ticks[0]) * 270 / (ticks[-1] - ticks[0])

    for field, name in enumerate(("当轮候选的平均准确率", "截至当轮的最高准确率")):
        left = 92 + 550 * field
        center = left + 210
        items.append(label(center, 79, name, 24, bold=True))
        for tick in ticks:
            pos = y(tick)
            items.append(f'<path d="M{left},{pos:.2f}h420" stroke="{GRID}" stroke-width="1.5"/>')
            items.append(label(left - 14, round(pos + 7, 2), f"{tick:g}%", 19, "end"))
        xs = [left + 420 * i / (len(rounds) - 1) for i in range(len(rounds))] if len(rounds) > 1 else [center]
        for x, r in zip(xs, rounds):
            items.append(label(round(x, 2), 406, r))
        items.append(label(center, 441, "迭代轮次"))
        for i, mode in enumerate(MODES):
            points = [(x, y(scores[mode, r][field])) for x, r in zip(xs, rounds)]
            items.extend(curve(points, i))
    save(folder / "learning.svg", "验证准确率随迭代轮次的变化", 456, items)
    return seeds


def selection(folder, seeds):
    selected = {mode: {} for mode in MODES}
    for row in records(folder / "summary.csv"):
        mode, seed = row["method"], row["seed"]
        if mode not in selected:
            continue
        features = list(map(int, row["features"].split()))
        if (seed in selected[mode] or len(features) != len(set(features))
                or not features or min(features) < 0 or max(features) >= 64):
            raise ValueError(f"Invalid subset or duplicate seed for {mode}, seed {seed}")
        selected[mode][seed] = features
    items = []
    for i, mode in enumerate(MODES):
        if selected[mode].keys() != seeds:
            raise ValueError(f"Inconsistent seeds for {mode} between CSV files")
        counts = Counter(f for subset in selected[mode].values() for f in subset)
        left, top, step = 90 + 550 * i, 94, 50
        items.append(label(left + 200, 38, LABELS[i], 26, bold=True))
        for j in range(8):
            items.append(label(left + step * j + 25, top - 13, j))
            items.append(label(left - 21, top + step * j + 32, j))
        for f in range(64):
            row, col = divmod(f, 8)
            x, y = left + step * col, top + step * row
            ratio = counts[f] / len(seeds)
            rgb = [round(a + (b - a) * ratio) for a, b in zip((242, 246, 249), (8, 64, 74))]
            fill = "#%02x%02x%02x" % tuple(rgb)
            items.append(f'<rect x="{x}" y="{y}" width="49" height="49" fill="{fill}"/>')
            items.append(label(x + 25, y + 32, counts[f], 22, color="white" if ratio >= 0.57 else "#101820"))
    items.append(label(550, 539, f"格内数字为 {len(seeds)} 个种子中该特征入选最终子集的次数，颜色越深表示次数越多。"))
    items.append(label(550, 574, "行号和列号均从 0 开始，特征编号 = 8 × 行号 + 列号。"))
    save(folder / "selection.svg", "不同采样策略的最终特征入选次数", 594, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing rounds.csv and summary.csv")
    directory = parser.parse_args().folder
    selection(directory, learning(directory))
