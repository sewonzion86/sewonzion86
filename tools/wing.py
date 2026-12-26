import base64
import json
import math
import os
import re
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, os.environ.get("SOLVER", str(ROOT / "solver")))
from panel_method import critical_mach, laminar_layer, naca4, solve, upper_surface, velocity

REPO = "https://github.com/sewonzion86/sewonzion86"
FORM = f"{REPO}/issues/new?template=wing.yml"
WIDTH, HEIGHT = 800, 340
LIGHT = {"card": "#f6f8fa", "edge": "#d1d9e0", "air": "#ffffff", "ink": "#1f2328", "soft": "#59636e", "button": "#1747c4", "pull": (21, 78, 190), "push": (205, 62, 28)}
DARK = {"card": "#151b23", "edge": "#3d444d", "air": "#0d1117", "ink": "#f0f6fc", "soft": "#9198a1", "button": "#2f62e0", "pull": (64, 128, 255), "push": (255, 104, 62)}


class Refused(Exception):
    pass


def field(body, name):
    found = re.search(rf"^### {name}[ \t]*\r?\n(.*?)(?=^### |\Z)", body, re.M | re.S)
    return found.group(1).strip() if found else None


def read(body):
    wing, angle = field(body, "Wing number"), field(body, "Angle to the wind")
    if wing is None:
        raise Refused("I could not find a wing number in this request. Please use the form.")
    code = re.fullmatch(r"(?:naca)?[\s-]*([0-9]{4})\.?", wing, re.I)
    if not code or int(code[1][2:]) < 4:
        raise Refused("I can only do the NACA wings with four digits, such as 2412 or 0012. The last two digits are the thickness and go from 04 to 99.")
    if angle in (None, "", "_No response_"):
        return code[1], 4.0
    number = re.fullmatch(r"([+\-−–]?)\s*([0-9]{1,2}(?:[.,][0-9]{1,2})?)\s*(?:°|deg|degrees?)?\.?", angle, re.I)
    value = float(number[2].replace(",", ".")) * (-1 if number[1] and number[1] != "+" else 1) if number else math.nan
    if not -8 <= value <= 14:
        raise Refused("Please choose an angle from −8 to 14 degrees. A real wing stalls somewhere beyond that, and this method has no friction to show it.")
    return code[1], round(value, 1)


def lets_go(solution):
    return laminar_layer(*upper_surface(solution))[2]


def calculate(code, angle):
    contour = naca4(code)
    solution = solve(contour, angle)
    upper = lets_go(solution)
    lower = lets_go(solve((contour * [1, -1])[::-1], -angle))
    side = "lower" if lower is not None and (upper is None or lower < upper - 1e-6) else "upper"
    separation = lower if side == "lower" else upper
    low = int(solution.cp.argmin())
    height = max(0.935, int(code[2:]) / 100 + 0.55)
    return {
        "code": code, "angle": angle, "lift": float(solution.cl), "check": float(solution.cl_from_circulation),
        "fastest": math.sqrt(1 - float(solution.cp[low])), "at": float(solution.middle.real[low]),
        "mach": float(critical_mach(float(solution.cp[low]))), "separation": None if separation is None else float(separation), "side": side,
        "solution": solution, "shape": (solution.z - 0.5) * np.exp(-1j * math.radians(angle)), "view": (height * WIDTH / HEIGHT, height),
    }


def wind(result, points):
    turn = np.exp(-1j * math.radians(result["angle"]))
    return velocity(result["solution"], points / turn + 0.5, result["angle"]) * turn


def inside(points, shape):
    points = np.atleast_1d(points)[:, None]
    return np.abs(np.angle((shape[None, 1:] - points) / (shape[None, :-1] - points)).sum(axis=1)) > math.pi


def thin(rows, tolerance):
    if len(rows) < 3:
        return [0, len(rows) - 1]
    way = rows[-1] - rows[0]
    along = np.clip((rows - rows[0]) @ way / (way @ way), 0, 1)
    off = np.linalg.norm(rows - rows[0] - along[:, None] * way, axis=1)
    k = int(off.argmax())
    if off[k] <= tolerance:
        return [0, len(rows) - 1]
    return thin(rows[:k + 1], tolerance) + [k + i for i in thin(rows[k:], tolerance)[1:]]


def streamlines(result, count=14, step=0.02):
    wide, high = result["view"]
    points = -wide / 2 - 0.04 + 1j * high * (np.linspace(-0.5, 0.5, count) + 0.013)
    path = [points]
    for _ in range(600):
        a = wind(result, points)
        b = wind(result, points + step / 2 * a)
        c = wind(result, points + step / 2 * b)
        points = points + step / 6 * (a + 2 * b + 2 * c + wind(result, points + step * c))
        path.append(points)
        if (points.real > wide / 2 + 0.03).all():
            break
    lines = []
    for line in np.array(path).T:
        out = np.flatnonzero(line.real > wide / 2 + 0.03)
        if len(out) == 0:
            continue
        line = line[:out[0] + 1]
        time = np.arange(len(line)) * step
        keep = thin(np.c_[line.real, line.imag, 0.6 * time], 0.004 * high)
        if not inside(line, result["shape"]).any() and not inside(line[keep], result["shape"]).any():
            lines.append((time[keep], line[keep]))
    return lines


def pressure(result, columns=92):
    wide, high = result["view"]
    rows = round(columns * HEIGHT / WIDTH)
    x, y = (np.arange(columns) + 0.5) / columns * wide - wide / 2, high / 2 - (np.arange(rows) + 0.5) / rows * high
    points = x[None, :] + 1j * y[:, None]
    cp = 1 - np.abs(wind(result, points)) ** 2
    colour = np.sign(cp) * np.clip(np.where(cp < 0, -cp / 1.6, cp), 0, 1) ** 0.75
    colour[inside(points.ravel(), result["shape"]).reshape(colour.shape)] = np.nan
    while np.isnan(colour).any():
        around = np.pad(colour, 1, constant_values=np.nan)
        near = np.stack([around[1 + j:rows + 1 + j, 1 + i:columns + 1 + i] for j, i in ((-1, 0), (1, 0), (0, -1), (0, 1))])
        known = ~np.isnan(near)
        colour = np.where(np.isnan(colour) & known.any(axis=0), np.where(known, near, 0).sum(axis=0) / np.maximum(known.sum(axis=0), 1), colour)
    return x, y, colour


def png(colour, tone):
    pixels = np.where(colour[..., None] < 0, tone["pull"], tone["push"]).astype(np.uint8)
    pixels = np.dstack([pixels, (np.round(np.abs(colour) * 25) * 9).astype(np.uint8)])
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", colour.shape[1], colour.shape[0], 8, 6, 0, 0, 0)
    body = zlib.compress(b"".join(b"\0" + row.tobytes() for row in pixels), 9)
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", body) + chunk(b"IEND", b"")).decode()


def signed(value, places):
    return f"{value:.{places}f}".replace("-", "−") if round(value, places) else f"{0:.{places}f}"


def name(result):
    return f"NACA {result['code']} at {result['angle']:g}°".replace("-", "−")


def draw(result, lines, dark=False, card=False):
    tone = DARK if dark else LIGHT
    wide, high = result["view"]
    scale = HEIGHT / high
    place = lambda p: (round((p.real + wide / 2) * scale, 1), round((high / 2 - p.imag) * scale, 1))
    trace = lambda points: "M" + "L".join("{:g} {:g}".format(*place(p)) for p in points)
    style, dots, paths = [], [], []
    for i, (times, points) in enumerate(lines):
        steps = "".join("{:.4g}%{{transform:translate({:g}px,{:g}px)}}".format(100 * t / times[-1], *place(p)) for t, p in zip(times, points))
        span = 1.7 * times[-1]
        style.append(f"@keyframes f{i}{{{steps}}}.f{i}{{animation:f{i} {span:.2f}s linear infinite}}")
        paths.append(trace(points))
        many = max(3, round(times[-1] / 0.36))
        dots += [f'<circle class="f{i}" r="4.5" style="animation-delay:{-span * (k + 0.61803 * i % 1) / many:.2f}s"/>' for k in range(many)]
    flow = (
        f'<g clip-path="url(#air)"><rect width="{WIDTH}" height="{HEIGHT}" fill="{tone["air"]}"/>'
        f'<image width="{WIDTH}" height="{HEIGHT}" preserveAspectRatio="none" href="data:image/png;base64,{png(pressure(result)[2], tone)}"/>'
        f'<path d="{"".join(paths)}" fill="none" stroke="{tone["ink"]}" stroke-opacity=".2" stroke-width="2"/>'
        f'<g fill="{tone["ink"]}" fill-opacity=".8">{"".join(dots)}</g><path d="{trace(result["shape"][:-1:2])}Z" fill="{tone["ink"]}"/></g>'
        f'<rect x=".75" y=".75" width="{WIDTH - 1.5}" height="{HEIGHT - 1.5}" rx="12" fill="none" stroke="{tone["edge"]}" stroke-width="1.5"/>'
    )
    style.append("text{font-family:-apple-system,BlinkMacSystemFont,\"Segoe UI\",\"Noto Sans\",Helvetica,Arial,sans-serif}")
    style.append("@media (prefers-reduced-motion:reduce){circle{animation-play-state:paused!important}}")
    head = f'<title>Air flowing around the wing {name(result)}</title><style>{"".join(style)}</style><defs><clipPath id="air"><rect width="{WIDTH}" height="{HEIGHT}" rx="12"/></clipPath></defs>'
    if not card:
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}">{head}{flow}</svg>\n'
    text = lambda x, y, size, words, fill, weight=400, anchor="start": f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{words}</text>'
    leaves = "nowhere" if result["separation"] is None else f"{result['separation']:.0%}"
    facts = [("Lift coefficient", signed(result["lift"], 2)), ("Fastest air", f"{result['fastest']:.2f} × wind"), ("Flow lets go at", leaves)]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 720">{head}'
        f'<rect x="1" y="1" width="878" height="718" rx="20" fill="{tone["card"]}" stroke="{tone["edge"]}" stroke-width="2"/>'
        f'{text(40, 68, 42, "Ask my wing solver", tone["ink"], 600)}<g transform="translate(40 100)">{flow}'
        f'<rect x="14" y="14" width="{15.6 * len(name(result)) + 24:.0f}" height="48" rx="8" fill="{tone["card"]}" fill-opacity=".88"/>{text(26, 48, 31, name(result), tone["ink"], 600)}</g>'
        + "".join(text(40 + 285 * i, 496, 29, a, tone["soft"]) + text(40 + 285 * i, 542, 38, b, tone["ink"], 600) for i, (a, b) in enumerate(facts))
        + f'<rect x="40" y="590" width="800" height="84" rx="14" fill="{tone["button"]}"/>{text(440, 643, 34, "Try your own wing", "#ffffff", 600, "middle")}</svg>\n'
    )


def answer(result, pictures):
    leaves = "stays on the wing to the end" if result["separation"] is None else f"lets go first on the {result['side']} side, at {result['separation']:.0%} of the wing, counted from the front"
    lines = [
        f"### {name(result)}", "",
        f'<picture><source media="(prefers-color-scheme: dark)" srcset="{pictures}/answer-dark.svg"><img src="{pictures}/answer-light.svg" alt="Air flowing around the wing {name(result)}" width="640"></picture>', "",
        "Blue air pulls on the wing and red air pushes. The dots move as fast as the air does.", "",
        "| | |", "|---|---:|",
        f"| Lift coefficient, from the pressure | {signed(result['lift'], 3)} |",
        f"| The same from the circulation, as a check | {signed(result['check'], 3)} |",
        f"| Fastest air | {result['fastest']:.2f} times the wind |",
        f"| Air first reaches the speed of sound at | Mach {result['mach']:.2f} |", "",
        f"A laminar layer of air {leaves}.", "",
    ]
    if abs(result["angle"]) >= 11:
        lines += ["A real wing would soon stall at this angle. This method has no friction, so it cannot show that.", ""]
    if int(result["code"][2:]) > 24:
        lines += ["This is a very thick wing. Real air would leave its surface early, so expect much less lift than this.", ""]
    return "\n".join(lines + [f"The [solver](https://github.com/sewonzion86/airfoil-panel-method) only knows the shape and the wind. [Try another wing]({FORM})"]) + "\n"


def remember(seen, entry):
    same = lambda e: (e["code"], e["angle"]) == (entry["code"], entry["angle"])
    return [entry, *(e for e in seen if not same(e))][:5]


def page(text, result, seen):
    card = (
        f'<a href="{FORM}"><picture><source media="(prefers-color-scheme: dark)" srcset="images/wing-dark.svg">'
        f'<img src="images/wing-light.svg" alt="Ask my wing solver. The last wing was {name(result)}, with a lift coefficient of {signed(result["lift"], 2)}. Try your own wing." width="400"></picture></a>'
    )
    latest = " · ".join(f"[{name(e)}]({REPO}/issues/{e['issue']}) for [{e['user']}](https://github.com/{e['user']})" for e in seen)
    for mark, part in (("wing", card), ("latest", f"Latest wings: {latest}" if seen else "")):
        text, found = re.subn(rf"(<!-- {mark} -->).*?(<!-- /{mark} -->)", lambda m: "\n".join(filter(None, (m[1], part, m[2]))), text, flags=re.S)
        if found != 1:
            raise ValueError(f"The page needs one place marked {mark}")
    return text


def main():
    readme, memory, images = ROOT / "README.md", ROOT / "data" / "wings.json", ROOT / "images"
    asked = len(sys.argv) == 1
    try:
        code, angle = read(os.environ["BODY"]) if asked else (sys.argv[1], float(sys.argv[2]))
    except Refused as reason:
        (ROOT / "answer.md").write_text(f"{reason}\n", encoding="utf-8")
        return
    result = calculate(code, angle)
    lines = streamlines(result)
    seen = json.loads(memory.read_text(encoding="utf-8")) if memory.exists() else []
    if asked and re.fullmatch(r"[A-Za-z0-9_-]{1,39}", os.environ["VISITOR"]):
        seen = remember(seen, {"code": code, "angle": angle, "user": os.environ["VISITOR"], "issue": int(os.environ["NUMBER"])})
    for kind in ("wing", "answer"):
        for dark in (False, True):
            (images / f"{kind}-{'dark' if dark else 'light'}.svg").write_text(draw(result, lines, dark, kind == "wing"), encoding="utf-8", newline="\n")
    memory.write_text(json.dumps(seen, indent=1) + "\n", encoding="utf-8", newline="\n")
    readme.write_text(page(readme.read_text(encoding="utf-8"), result, seen), encoding="utf-8", newline="\n")
    (ROOT / "answer.md").write_text(answer(result, "PICTURES"), encoding="utf-8", newline="\n")
    (ROOT / "title.txt").write_text(name(result) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
