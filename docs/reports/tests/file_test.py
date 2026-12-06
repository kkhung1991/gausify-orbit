"""Files a test's pictures in this folder, named, stamped and with notes.

    python docs/reports/tests/file_test.py <tests.json>

tests.json is a list of tests, each
    {"number": 16, "when": "2026-12-05 05:58", "title": "gradient and claim",
     "commit": "c3bb5c3", "cost": "$0.20", "where": "L40S, Hugging Face Jobs",
     "tested": "...", "settings": "...", "result": "...", "verdict": "better",
     "files": "hf://buckets/.../run16", "pictures": [["/path/sheet.jpg", "close-up", "what it shows"], ...]}

Each becomes T16_2026-12-05_0558_gradient-and-claim/ with
    T16-1_close-up.jpg ...   the pictures, no wider than 2,560 pixels (a long
                             strip of close-ups folded in two, its right half
                             under its left), with a strip along the bottom:
                             test, time (UTC), title, picture, commit
    notes.md                 what was tested, with what, and what came of it
    test.json                the entry itself, the pictures by their new names
and README.md here lists every test filed. A test filed again is replaced.
"""

import json
import os
import re
import shutil
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WIDEST = 2560


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def stamped(path, line, to):
    picture = Image.open(path).convert("RGB")
    tile = picture.height // 2
    if picture.width > 3 * picture.height and tile and picture.width % tile == 0:
        # A long strip of square tiles in two rows (the close-ups): its right half goes under its left one.
        across = -(-(picture.width // tile) // 2)
        folded = Image.new("RGB", (across * tile, 2 * picture.height), (128, 128, 128))
        folded.paste(picture.crop((0, 0, across * tile, picture.height)), (0, 0))
        folded.paste(picture.crop((across * tile, 0, picture.width, picture.height)), (0, picture.height))
        picture = folded
    if picture.width > WIDEST:
        picture = picture.resize((WIDEST, round(picture.height * WIDEST / picture.width)), Image.LANCZOS)
    size = max(16, picture.width // 90)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    strip = size * 2
    out = Image.new("RGB", (picture.width, picture.height + strip), (24, 24, 24))
    out.paste(picture, (0, 0))
    ImageDraw.Draw(out).text((size // 2, picture.height + size // 2), line, fill=(235, 235, 235), font=font)
    out.save(to, quality=80, optimize=True)


def file_test(test):
    name = f"T{test['number']:02d}"
    when = test["when"]
    folder = os.path.join(HERE, f"{name}_{when[:10]}_{when[11:13]}{when[14:16]}_{slug(test['title'])}")
    for old in os.listdir(HERE):
        if old.startswith(name + "_") and os.path.isdir(os.path.join(HERE, old)):
            shutil.rmtree(os.path.join(HERE, old))
    os.makedirs(folder)
    pictures = []
    for i, (path, what, shows) in enumerate(test.get("pictures", []), 1):
        file = f"{name}-{i}_{slug(what)}.jpg"
        stamped(path, f"{name} · {when} UTC · {test['title']} · {what} · code at {test.get('commit', '?')}", os.path.join(folder, file))
        pictures.append([file, what, shows])
    kept = dict(test, pictures=pictures)
    with open(os.path.join(folder, "test.json"), "w") as f:
        json.dump(kept, f, indent=1, ensure_ascii=False)
    lines = [f"# {name} · {test['title']}", "", f"- **When:** {when} UTC", f"- **Where:** {test.get('where', '?')}", f"- **Code at:** `{test.get('commit', '?')}`", f"- **Cost:** {test.get('cost', '?')}", f"- **Verdict:** {test.get('verdict', '?')}"]
    if test.get("files"):
        lines.append(f"- **Files, full size:** `{test['files']}`")
    for heading in ("tested", "settings", "result"):
        if test.get(heading):
            lines += ["", f"## {heading.capitalize()}", "", test[heading]]
    if pictures:
        lines += ["", "## Pictures", ""]
        for file, what, shows in pictures:
            lines += [f"**{file}** · {shows}", "", f"![{what}]({file})", ""]
    with open(os.path.join(folder, "notes.md"), "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    return folder


def index():
    tests = []
    for folder in sorted(os.listdir(HERE)):
        entry = os.path.join(HERE, folder, "test.json")
        if os.path.isfile(entry):
            tests.append((folder, json.load(open(entry))))
    lines = [
        "# Tests",
        "",
        "Every GPU test with pictures, one folder each: `T<number>_<date>_<time UTC>_<what>`.",
        "In a folder, `notes.md` says what was tested and what came of it, and each picture",
        "carries the same stamp along its bottom edge. The number is the run's: the files of",
        "test 16 are under `run16/` in the bucket named in its notes. `file_test.py` files a test.",
        "",
        "The pictures here are no wider than 2,560 pixels, and a long strip of close-ups is folded",
        "in two, its right half under its left; the full-size sheets are in the bucket. The model",
        "files are listed in [MODELS.md](MODELS.md), and the whole of it is told in",
        "[the research PDF](../gausify-orbit-rs2-sharp-fusion-research.pdf) (tests after 28 in [its second part](../gausify-orbit-rs2-sharp-fusion-research-part-2.pdf)). What is still to do is",
        "kept in [NEXT.md](NEXT.md). A training host shows all of it as a gallery, each picture",
        "with its note and each model with the pictures of its tests (`gallery.py`, `docs/host.md`).",
        "Tests with SHARP in them are research only: its model's licence allows nothing else.",
        "",
        "| Test | When (UTC) | What | Verdict | Cost | Pictures |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for folder, test in tests:
        lines.append(f"| [T{test['number']:02d}]({folder}/notes.md) | {test['when']} | {test['title']} | {test.get('verdict', '')} | {test.get('cost', '')} | {len(test.get('pictures', []))} |")
    with open(os.path.join(HERE, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # The gallery's index (gallery.py): the same tests, for the host to show.
    sys.path.insert(0, HERE)
    import gallery

    gallery.build()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for test in json.load(open(sys.argv[1])):
        print(file_test(test))
    index()
