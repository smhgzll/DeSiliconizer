#!/usr/bin/env python3
"""Copy the browser page of an analysed project into a folder that can be put on a web server.

    python scripts/build_demo.py projects/um66t-19l site

The die photograph is left out: it is not ours to publish. The page then shows only what was extracted from it.
"""
import json
import shutil
import sys
from pathlib import Path

REPO = "https://github.com/smhgzll/DeSiliconizer"
ARTICLE = "https://www.righto.com/2021/12/reverse-engineering-tiny-1980s-chip.html"
FILES = ["index.html", "viewer.js", "editor.js", "roll.js", "shapes.js", "circuit.js", "melody.js", "player.js", "sim.js", "views.js", "blocks.js", "schematic.js", "boardview.js", "sheets.js", "board.js",
         "sound.js", "program.js", "layout.js", "chip.js", "segdefs.js", "transdefs.js", "nodenames.js"]
ABOUT = f"""<p class="dim">A melody chip of the 1980s, rebuilt from die photographs. Press <b>Listen</b> to hear its transistors play and see which part works when. <b>Melody</b> writes another tune into it.
  <a href="{REPO}" style="color:#ffb62e">About this project</a> &middot; <a href="{ARTICLE}" style="color:#ffb62e">About the chip</a></p>"""

ICON = """<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Crect x='3' y='3' width='10' height='10' rx='1.5' fill='%23ffb62e'/%3E%3Cpath d='M0 5.5h3M0 10.5h3M13 5.5h3M13 10.5h3M5.5 0v3M10.5 0v3M5.5 13v3M10.5 13v3' stroke='%23888' stroke-width='1.4'/%3E%3C/svg%3E">"""


def main(project, out):
    page, out = Path(project) / "output" / "chipsim", Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy(page / f, out / f)
    head, chip = (out / "chip.js").read_text().split("var chip = ", 1)
    chip, end = json.JSONDecoder().raw_decode(chip)
    chip["photo"] = None
    (out / "chip.js").write_text(head + "var chip = " + json.dumps(chip, separators=(",", ":")) + ";\n")
    html, mark = (out / "index.html").read_text(), '<p class="dim" id="size"></p>'
    assert html.count(mark) == 1
    (out / "index.html").write_text(html.replace(mark, mark + "\n  " + ABOUT).replace("</head>", ICON + "\n</head>", 1))
    (out / ".nojekyll").touch()                    # GitHub Pages: serve the files as they are
    print(*sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
