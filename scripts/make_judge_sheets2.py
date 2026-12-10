# -*- coding: utf-8 -*-
"""A4 判定表 v2：标签画在图内底部，5×4 网格，汉字用雅黑。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__import__("os").environ.get("UC_ENS_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "DATA"
OUT = ROOT / "V4" / "histo_validation" / "judge_sheets"
OUT.mkdir(parents=True, exist_ok=True)

OBS = pd.read_parquet(ROOT / "work" / "obs_bins.parquet")
SPOT = 0.5046929
HALF, TILE = 250, 500
SECS = ["X2213512-10", "X02425304-L2"]
TRI = pd.read_csv(ROOT / "V4" / "histo_validation" / "triage_priority.csv")


def f(path, sz):
    try:
        return ImageFont.truetype(path, sz)
    except Exception:
        return ImageFont.load_default()


F_HAN = r"C:\Windows\Fonts\msyh.ttc"
F_HAN_B = r"C:\Windows\Fonts\msyhbd.ttc"
F_EN = r"C:\Windows\Fonts\arial.ttf"
F_EN_B = r"C:\Windows\Fonts\arialbd.ttf"


def load(sec):
    sp = DATA / sec / "binned_outputs" / "square_016um" / "spatial"
    sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
    im = Image.open(sp / "tissue_hires_image.png").convert("RGB")
    d = OBS[OBS.batch == sec]
    X, Y = d.y.values * sc, d.x.values * sc
    pc = np.polyfit(d.array_col.values.astype(float), X, 1)
    pr = np.polyfit(d.array_row.values.astype(float), Y, 1)
    return im, pc, pr


rows_csv = []
for sec in SECS:
    im, pc, pr = load(sec)
    W, H = im.size
    g = pd.read_csv(ROOT / "tables" / "ganglia.csv")
    g = g[g.section == sec].copy()
    g["_o"] = g.zone.map({"submucosa": 0, "muscularis_propria": 1}).fillna(2)
    g = g.sort_values(["_o", "n_bins"], ascending=[True, False]).reset_index(drop=True)
    pre = {"submucosa": "S", "muscularis_propria": "M"}
    c = {"S": 0, "M": 0, "U": 0}
    coord = {}
    for _, rr in g.iterrows():
        k = pre.get(rr.zone, "U"); c[k] += 1
        coord[f"{k}{c[k]:03d}"] = (rr.row_centroid, rr.col_centroid, rr.n_bins, rr.area_um2, rr.zone)

    t = TRI[TRI.section == sec].copy().sort_values(["n_bins", "frac_bins_neuronal"])
    tiles = []
    for order, (_, r) in enumerate(t.iterrows(), 1):
        row_c, col_c, nb, area, zone = coord[r.id]
        cx = float(np.polyval(pc, col_c)); cy = float(np.polyval(pr, row_c))
        box = (int(cx - HALF), int(cy - HALF), int(cx + HALF), int(cy + HALF))
        tile = Image.new("RGB", (TILE, TILE), "white")
        src = im.crop((max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])))
        src = ImageEnhance.Contrast(src).enhance(1.35)
        src = ImageEnhance.Sharpness(src).enhance(1.6)
        tile.paste(src, (max(0, -box[0]), max(0, -box[1])))
        d = ImageDraw.Draw(tile, "RGBA")
        rad = max(26, float(np.sqrt(area / np.pi) / SPOT) * 0.95)
        d.ellipse([HALF - rad, HALF - rad, HALF + rad, HALF + rad], outline=(220, 0, 0), width=4)
        # 底部标签条（图内）
        d.rectangle([0, TILE - 46, TILE, TILE], fill=(255, 255, 255, 215))
        lab = f"{r.id}  {zone.split('_')[0][:3]}  {int(nb)} bins"
        d.text((8, TILE - 40), lab, font=f(F_EN_B, 19), fill=(0, 0, 0))
        d.text((TILE - 250, TILE - 40), "Y□  N□  ?□", font=f(F_EN, 19), fill=(0, 0, 0))
        tiles.append(tile)
        rows_csv.append(dict(section=sec, id=r.id, zone=zone, n_bins=int(nb), order=len(rows_csv) + 1))

    COLS, ROWS = 5, 4
    per = COLS * ROWS
    PW, PH = 3508, 2480
    m, gap, hdr = 60, 14, 96
    tw = (PW - 2 * m - (COLS - 1) * gap) // COLS
    th = (PH - hdr - 2 * m - (ROWS - 1) * gap) // ROWS
    side = min(tw, th)
    for k in range(0, len(tiles), per):
        chunk = tiles[k:k + per]
        page = Image.new("RGB", (PW, PH), "white")
        dp = ImageDraw.Draw(page)
        dp.text((m, 22), f"{sec}   判定表 {k // per + 1}/{(len(tiles) + per - 1) // per}"
                        f"    （按可疑度排序：bin 数升序，最可疑在前）",
                font=f(F_HAN_B, 40), fill=(0, 0, 0))
        dp.text((PW - 950, 30), "Y = 是神经节    N = 不是    ? = 不确定",
                font=f(F_HAN, 30), fill=(70, 70, 70))
        for i, tile in enumerate(chunk):
            rr, cc = divmod(i, COLS)
            x = m + cc * (tw + gap) + (tw - side) // 2
            y = hdr + m + rr * (th + gap)
            page.paste(tile.resize((side, side), Image.LANCZOS), (x, y))
            dp.rectangle([x, y, x + side, y + side], outline=(200, 200, 200), width=2)
        page.save(OUT / f"judge_{sec}_{k // per + 1}.png")
        print("page", sec, k // per + 1, "tiles", len(chunk))

pd.DataFrame(rows_csv).to_csv(OUT / "judge_sheet.csv", index=False, encoding="utf-8-sig")

import fitz
files = sorted(OUT.glob("judge_*.png"))
doc = fitz.open()
for p in files:
    page = doc.new_page(width=842, height=595)
    page.insert_image(fitz.Rect(0, 0, 842, 595), filename=str(p))
doc.save(OUT / "judge_sheets.pdf")
doc.close()
print("PDF pages:", len(files))
