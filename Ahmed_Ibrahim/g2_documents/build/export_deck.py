"""Export the HTML deck to PNG slides, a PDF and a PowerPoint file (one full-slide picture per slide plus speaker notes).

    python export_deck.py [--browser <path to msedge or chrome>]

Uses the browser in headless mode, so nothing has to be installed. Each slide is captured at 1920x1080 in print mode
(animations off).
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
from paths import PRESENTATION  # noqa: E402

DECK = PRESENTATION / "Ternary_Diagnostic_Mid_Defense.html"
PDF = PRESENTATION / "Ternary_Diagnostic_Mid_Defense.pdf"
PPTX = PRESENTATION / "Ternary_Diagnostic_Mid_Defense.pptx"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser", default=next((b for b in BROWSERS if Path(b).exists()), None))
    ap.add_argument("--out-dir", default=None, help="keep the PNG slides here")
    args = ap.parse_args()
    if not args.browser:
        raise SystemExit("no Edge or Chrome found; pass --browser")
    text = DECK.read_text(encoding="utf-8")
    notes = [html.unescape(n) for n in re.findall(r'<section class="slide[^"]*" data-notes="([^"]*)"', text)]
    # A slide may hold a video box: <div ... style="left:Xpx;top:Ypx;width:Wpx;height:Hpx;..." data-video="media/x.mp4">
    videos = [re.search(r'style="left:(\d+)px;top:(\d+)px;width:(\d+)px;height:(\d+)px;[^"]*" data-video="([^"]+)"', sec)
              for sec in text.split("<section class=\"slide")[1:]]
    # Clickable boxes: <a ... style="left:Xpx;top:Ypx;width:Wpx;height:Hpx;" data-link="simulation/index.html">
    links = [re.findall(r'style="left:(\d+)px;top:(\d+)px;width:(\d+)px;height:(\d+)px;[^"]*" data-link="([^"]+)"', sec)
             for sec in text.split("<section class=\"slide")[1:]]
    work = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp())
    work.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i in range(1, len(notes) + 1):
        png = work / f"slide-{i:02d}.png"
        subprocess.run([args.browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--window-size=1920,1080", "--virtual-time-budget=4000", f"--screenshot={png}",
                        f"{DECK.as_uri()}?print=1#{i}"], check=True, capture_output=True)
        pngs.append(png)
    images = [Image.open(p).convert("RGB") for p in pngs]
    images[0].save(PDF, save_all=True, append_images=images[1:], resolution=144)
    try:   # make the same boxes clickable in the PDF (1920 px at 144 dpi = 960 pt, so half a point per pixel)
        import pymupdf
        pdf = pymupdf.open(PDF)
        for page, link in zip(pdf, links):
            for *box, target in link:
                if target.startswith("http"):
                    x, y, w, h = (int(v) / 2 for v in box)
                    page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(x, y, x + w, y + h), "uri": target})
        pdf.saveIncr()
    except ImportError:
        pass
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(12192000), Emu(6858000)  # 16:9
    for png, note, video, link in zip(pngs, notes, videos, links):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        pic = slide.shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
        pic.name = f"Slide image {png.stem}"
        slide.notes_slide.notes_text_frame.text = note
        if video:   # embed the film so it plays in PowerPoint; the slide picture shows its poster underneath
            x, y, w, h = (int(v) * 6350 for v in video.groups()[:4])   # 1920 px stage -> 12,192,000 EMU
            movie = DECK.parent / video.group(5)
            poster = movie.with_name(movie.stem + "_poster.jpg")
            slide.shapes.add_movie(str(movie), x, y, w, h, poster_frame_image=str(poster) if poster.exists() else None,
                                   mime_type="video/mp4")
        for *box, target in link:   # invisible box over the button; the path is relative to the .pptx
            x, y, w, h = (int(v) * 6350 for v in box)
            hot = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
            hot.name = "Link: " + target
            hot.fill.background()
            hot.line.fill.background()
            hot.click_action.hyperlink.address = target
    prs.save(PPTX)
    if not args.out_dir:
        shutil.rmtree(work, ignore_errors=True)
    print(PDF, PPTX, len(pngs), "slides")


if __name__ == "__main__":
    main()
