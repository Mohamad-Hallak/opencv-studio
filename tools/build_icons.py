"""Build opencv_studio/static/icons.svg from the Tabler Icons package (MIT licence).

Usage:
    npm pack @tabler/icons && tar xzf tabler-icons-*.tgz
    python tools/build_icons.py package/icons/outline

Only the icons listed in opencv_studio/icons.py are bundled.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from opencv_studio.icons import all_icon_names  # noqa: E402


def main(icon_dir: str) -> None:
    src = Path(icon_dir)
    symbols, missing = [], []
    for name in all_icon_names():
        path = src / f"{name}.svg"
        if not path.exists():
            missing.append(name)
            continue
        svg = path.read_text()
        inner = svg[svg.index(">", svg.index("<svg")) + 1: svg.rindex("</svg>")]
        inner = re.sub(r'<path stroke="none" d="M0 0h24v24H0z" fill="none"\s*/>', "", inner)
        inner = re.sub(r"\s+", " ", inner).strip()
        symbols.append(f'<symbol id="ti-{name}" viewBox="0 0 24 24">{inner}</symbol>')
    if missing:
        raise SystemExit(f"Icons not found: {', '.join(missing)}")
    out = ROOT / "opencv_studio" / "static" / "icons.svg"
    out.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" style="display:none">\n'
        "<!-- Tabler Icons (https://tabler.io/icons), MIT License, Copyright (c) 2020-2026 "
        "Paweł Kuna -->\n" + "\n".join(symbols) + "\n</svg>\n")
    print(f"Wrote {len(symbols)} icons to {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "package/icons/outline")
