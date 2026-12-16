"""TC-S01: drive the local Gradio interface through all seven input combinations and an empty request.

    python -m ternary_diagnostic app --package <package .pt>     (in another terminal)
    python tools/interface_test.py <output folder>              (needs playwright and Microsoft Edge)

Inputs are synthetic (a 10 s noise + 300 Hz tone WAV and a grey-gradient PNG): the test checks the interface, not
accuracy. Writes screenshots and a JSON log to the output folder.
"""
import json
import sys
import time
import wave
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
URL = "http://127.0.0.1:7860/"

rng = np.random.default_rng(0)
sr = 16000
t = np.arange(10 * sr) / sr
sig = 0.2 * np.sin(2 * np.pi * 300 * t) + 0.05 * rng.standard_normal(t.size)
wav = OUT / "synthetic_lung_sound.wav"
with wave.open(str(wav), "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes((sig * 32767).astype(np.int16).tobytes())
img = OUT / "synthetic_radiograph.png"
yy, xx = np.mgrid[0:512, 0:512]
Image.fromarray((60 + 120 * np.exp(-((xx - 256) ** 2 + (yy - 256) ** 2) / 40000)).astype(np.uint8)).save(img)

log = []


def fill_record(page):
    page.get_by_label("Age (years)").fill("4")
    page.get_by_label("Respiratory rate (/min)").fill("48")
    page.get_by_label("SpO2 (%)").fill("91")
    page.get_by_label("Temperature (°C)").fill("38.9")
    page.get_by_label("Heart rate (/min)").fill("140")
    page.get_by_label("Chief complaint (free text, optional)").fill("cough and fast breathing for three days")


def run(page, combo, shot=None):
    page.goto(URL)
    page.wait_for_selector("text=Diagnose")
    # select by accepted type: the evidence table has its own (CSV) file input
    if "image" in combo:
        page.locator("input[type=file][accept='image/*']").set_input_files(str(img))
        page.wait_for_timeout(1000)
    if "audio" in combo:
        page.locator("input[type=file][accept*='audio/wav']").set_input_files(str(wav))
    if "text" in combo:
        fill_record(page)
    page.wait_for_timeout(1500)
    page.get_by_role("button", name="Diagnose").click()
    summary = page.get_by_label("Summary")
    deadline = time.time() + 60
    text = ""
    while time.time() < deadline:
        text = summary.input_value()
        if text:
            break
        page.wait_for_timeout(300)
    used = ""
    for line in text.splitlines():
        if line.startswith("Inputs used:"):
            used = line.split(":", 1)[1].split(". Time")[0].strip()
    ok = ("at least one input" in text) if not combo else (
        "Prediction:" in text and sorted(u.strip() for u in used.split(",")) == sorted(combo)
        and "reviewed by a health worker" in text)
    entry = {"inputs": list(combo) or ["none"], "inputs_used": used, "summary": text, "pass": ok}
    log.append(entry)
    if shot:
        page.wait_for_timeout(500)
        page.screenshot(path=str(OUT / shot), full_page=True)
    print(json.dumps(entry, ensure_ascii=False)[:300])


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge")
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto(URL)
    page.wait_for_selector("text=Diagnose")
    page.screenshot(path=str(OUT / "ui_01_empty_form.png"), full_page=True)
    run(page, (), "ui_02_empty_request.png")
    mods = ["audio", "image", "text"]
    for k in (1, 2, 3):
        for combo in combinations(mods, k):
            shot = {("text",): "ui_03_text_only.png", ("audio", "image", "text"): "ui_04_all_inputs.png"}.get(combo)
            run(page, combo, shot)
    browser.close()

(OUT / "tc_s01_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
print("passed", sum(e["pass"] for e in log), "of", len(log))
