import json
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USER = "sewonzion86"
NOT_PROJECTS = {USER, f"{USER}.github.io"}
LIGHT = {"good": "#1a7f37", "bad": "#cf222e", "mark": "#ffffff"}
DARK = {"good": "#238636", "bad": "#da3633", "mark": "#ffffff"}


def get(address):
    headers = {"User-Agent": "profile-checks"}
    if address.startswith("https://api.github.com/") and os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    with urllib.request.urlopen(urllib.request.Request(address, headers=headers), timeout=30) as answer:
        return answer.read().decode()


def passing(badge):
    found = re.search(r"<title>[^<]* - (passing|failing|no status)</title>", badge)
    if not found:
        raise ValueError("This is not the badge of a workflow")
    return found.group(1) == "passing"


def projects(repositories):
    return sorted((r["name"] for r in repositories if not r["fork"] and not r["archived"] and r["name"] not in NOT_PROJECTS), key=str.lower)


def workflows(name):
    tree = json.loads(get(f"https://api.github.com/repos/{USER}/{name}/git/trees/HEAD?recursive=1"))["tree"]
    return [f["path"].split("/")[-1] for f in tree if re.fullmatch(r"\.github/workflows/[^/]+\.ya?ml", f["path"])]


def collect():
    names = projects(json.loads(get(f"https://api.github.com/users/{USER}/repos?per_page=100")))
    with ThreadPoolExecutor(8) as pool:
        files = dict(zip(names, pool.map(workflows, names)))
        pairs = [(name, file) for name in names for file in files[name]]
        answers = list(pool.map(lambda p: passing(get(f"https://github.com/{USER}/{p[0]}/actions/workflows/{p[1]}/badge.svg")), pairs))
    states = {name: {} for name in names if files[name]}
    for (name, file), good in zip(pairs, answers):
        states[name][file] = good
    return states


def sentence(states):
    results = [good for files in states.values() for good in files.values()]
    if all(results):
        return f"{len(states)} projects, {len(results)} automatic checks, all passing."
    failing = [name for name, files in states.items() if not all(files.values())]
    return f"{len(states)} projects, {sum(results)} of {len(results)} automatic checks passing. Not passing: {', '.join(failing)}."


def draw(states, dark):
    tone = DARK if dark else LIGHT
    step = 50
    marks = ""
    for i, files in enumerate(states.values()):
        good = all(files.values())
        sign = "M-8.5 .5L-2.5 6.5L9-6" if good else "M-6.5-6.5L6.5 6.5M6.5-6.5L-6.5 6.5"
        marks += (
            f'<g transform="translate({step * i + 25} 28)"><g class="m {"good" if good else "bad"}" style="animation-delay:{0.11 * i:.2f}s">'
            f'<circle r="19" fill="{tone["good" if good else "bad"]}"/><path d="{sign}" fill="none" stroke="{tone["mark"]}" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/></g></g>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {step * len(states)} 56"><title>{sentence(states)}</title>'
        "<style>.m{animation:m 7s ease-in-out infinite}@keyframes m{0%,9%,100%{transform:scale(1)}4%{transform:scale(1.24)}}@media (prefers-reduced-motion:reduce){.m{animation:none!important}}</style>"
        f"{marks}</svg>\n"
    )


def main():
    states = collect()
    if not states:
        raise OSError("GitHub named no projects")
    readme = ROOT / "README.md"
    part = (
        f'<a href="https://github.com/{USER}/aerospace-portfolio"><picture><source media="(prefers-color-scheme: dark)" srcset="images/checks-dark.svg">'
        f'<img src="images/checks-light.svg" alt="{sentence(states)}" width="100%"></picture></a>\n\n**{sentence(states)}** '
        "GitHub runs a check again whenever a file it depends on changes."
    )
    text, found = re.subn(r"(<!-- checks -->).*?(<!-- /checks -->)", lambda m: f"{m[1]}\n{part}\n{m[2]}", readme.read_text(encoding="utf-8"), flags=re.S)
    if found != 1:
        raise ValueError("The page needs one place marked checks")
    readme.write_text(text, encoding="utf-8", newline="\n")
    for dark in (False, True):
        (ROOT / "images" / f"checks-{'dark' if dark else 'light'}.svg").write_text(draw(states, dark), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
