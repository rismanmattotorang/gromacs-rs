#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-2.1-or-later
"""Cuts the application's icons from the one mark, including the shapes macOS and
Windows want. No new dependency: an .icns and an .ico are both a small header around
PNGs. Needs `rsvg-convert` and ImageMagick's `convert`; run it from apps/gmx-studio
after changing ui/public/logo.svg."""

import struct
import subprocess
from pathlib import Path

src = Path("ui/public/logo.svg")
out = Path("src-tauri/icons")
out.mkdir(parents=True, exist_ok=True)

def render(size, path, margin=0):
    """The mark at `size` pixels, with `margin` pixels of nothing around it."""
    inner = size - 2 * margin
    subprocess.run(["rsvg-convert", "-w", str(inner), "-h", str(inner), str(src),
                    "-o", "/tmp/_mark.png"], check=True)
    if margin == 0:
        Path("/tmp/_mark.png").replace(path)
        return
    subprocess.run(["convert", "/tmp/_mark.png", "-background", "none",
                    "-gravity", "center", "-extent", f"{size}x{size}", str(path)], check=True)

# The square icons Tauri's bundles ask for.
for size, name in [(32, "32x32.png"), (128, "128x128.png"), (256, "128x128@2x.png"),
                   (512, "icon.png"), (30, "Square30x30Logo.png"),
                   (44, "Square44x44Logo.png"), (71, "Square71x71Logo.png"),
                   (89, "Square89x89Logo.png"), (107, "Square107x107Logo.png"),
                   (142, "Square142x142Logo.png"), (150, "Square150x150Logo.png"),
                   (284, "Square284x284Logo.png"), (310, "Square310x310Logo.png"),
                   (50, "StoreLogo.png")]:
    render(size, out / name)

# macOS: the dock wants the mark inside a margin, or it sits larger than every other
# icon in the dock. Apple's own grid gives the art about four fifths of the canvas.
icns_sizes = [16, 32, 64, 128, 256, 512, 1024]
pngs = {}
for size in icns_sizes:
    path = Path(f"/tmp/dock-{size}.png")
    render(size, path, margin=max(1, round(size * 0.10)))
    pngs[size] = path.read_bytes()
Path("/tmp/dock-1024.png").replace(Path("/tmp/dock-thumbnail.png"))

# .icns: 'icns', length, then one typed block per picture.
types = {16: b"icp4", 32: b"icp5", 64: b"icp6", 128: b"ic07", 256: b"ic08",
         512: b"ic09", 1024: b"ic10"}
blocks = b"".join(types[s] + struct.pack(">I", len(pngs[s]) + 8) + pngs[s] for s in icns_sizes)
(out / "icon.icns").write_bytes(b"icns" + struct.pack(">I", len(blocks) + 8) + blocks)

# .ico: the directory, then the same PNGs. Windows reads PNG entries from Vista on.
ico_sizes = [16, 32, 48, 64, 128, 256]
images = []
for size in ico_sizes:
    path = Path(f"/tmp/ico-{size}.png")
    render(size, path)
    images.append((size, path.read_bytes()))
header = struct.pack("<HHH", 0, 1, len(images))
offset = 6 + 16 * len(images)
directory, body = b"", b""
for size, data in images:
    directory += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32,
                             len(data), offset)
    offset += len(data)
    body += data
(out / "icon.ico").write_bytes(header + directory + body)

print("icons:", ", ".join(sorted(p.name for p in out.iterdir())))
