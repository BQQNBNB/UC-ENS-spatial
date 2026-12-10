# -*- coding: utf-8 -*-
"""把两张验证切片的全部神经节（30 + 39）裁成与 examples 相同风格的图，
并生成拼版总表 + 判定用索引 CSV。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageEnhance

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__import__("os").environ.get("UC_ENS_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "DATA"
OUT = ROOT / "V4" / "histo_validation"
CROPS = OUT / "crops"
CROPS.mkdir(parents=True, exist_ok=True)

OBS = pd.read_parquet(ROOT / "work" / "obs_bins.parquet")
SPOT = 0.5046929           # µm per full-res px（hires px 也是这个 µm 尺度）
SECS = ["X2213512-10", "X02425304-L2"]
HALF = 250                 # 裁剪半径（hires px ≈ 126 µm）
TILE = 2 * HALF            # 500 × 500


def font(sz):
    for p in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\Arial.ttf"]:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def load_section(sec):
    sp = DATA / sec / "binned_outputs" / "square_016um" / "spatial"
    sc = json.loads((sp / "scalefactors_json.json").read_text())["tissue_hires_scalef"]
    im = Image.open(sp / "tissue_hires_image.png").convert("RGB")
    d = OBS[OBS.batch == sec]
    X = d.y.values * sc
    Y = d.x.values * sc
    pc = np.polyfit(d.array_col.values.astype(float), X, 1)
    pr = np.polyfit(d.array_row.values.astype(float), Y, 1)
    return im, pc, pr


def main():
    rows = []
    for sec in SECS:
        im, pc, pr = load_section(sec)
        W, H = im.size
        g = pd.read_csv(ROOT / "tables" / "ganglia.csv")
        g = g[g.section == sec].copy()
        # 排序：黏膜下 → 肌间 → 其他，各自按 bin 数降序
        order = {"submucosa": 0, "muscularis_propria": 1}
        g["_o"] = g.zone.map(order).fillna(2)
        g = g.sort_values(["_o", "n_bins"], ascending=[True, False]).reset_index(drop=True)
        pre = {"submucosa": "S", "muscularis_propria": "M"}
        counters = {"S": 0, "M": 0, "U": 0}
        tiles = []
        for _, r in g.iterrows():
            k = pre.get(r.zone, "U")
            counters[k] += 1
            gid = f"{k}{counters[k]:03d}"
            cx = float(np.polyval(pc, r.col_centroid))
            cy = float(np.polyval(pr, r.row_centroid))
            box = (int(cx - HALF), int(cy - HALF), int(cx + HALF), int(cy + HALF))
            # 越界时补白
            t = Image.new("RGB", (TILE, TILE), "white")
            src = im.crop((max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])))
            src = ImageEnhance.Contrast(src).enhance(1.35)
            src = ImageEnhance.Sharpness(src).enhance(1.6)
            t.paste(src, (max(0, -box[0]), max(0, -box[1])))
            d = ImageDraw.Draw(t)
            rad = max(26, float(np.sqrt(r.area_um2 / np.pi) / SPOT) * 0.95)
            d.ellipse([HALF - rad, HALF - rad, HALF + rad, HALF + rad],
                      outline=(220, 0, 0), width=4)
            lab = f"{gid}  {r.zone.split('_')[0][:3]}  {int(r.n_bins)} bins"
            f = font(20)
            tw = d.textlength(lab, font=f)
            d.rectangle([4, 4, 14 + tw, 32], fill=(255, 255, 255))
            d.text((8, 8), lab, font=f, fill=(0, 0, 0))
            fn = CROPS / f"{sec}_{gid}.png"
            t.save(fn)
            tiles.append((gid, t, lab))
            rows.append(dict(section=sec, id=gid, zone=r.zone, n_bins=int(r.n_bins),
                             area_um2=int(r.area_um2), row=round(float(r.row_centroid), 2),
                             col=round(float(r.col_centroid), 2), crop=str(fn.name),
                             verdict="", notes=""))

        # 拼版：4 列，每版 16 个
        per_sheet, ncol = 16, 4
        for k in range(0, len(tiles), per_sheet):
            chunk = tiles[k:k + per_sheet]
            nrow = int(np.ceil(len(chunk) / ncol))
            sheet = Image.new("RGB", (ncol * TILE + 10 * (ncol + 1),
                                      nrow * TILE + 10 * (nrow + 1) + 34), "white")
            ds = ImageDraw.Draw(sheet)
            ds.text((10, 6), f"{sec}  —  ganglia crops {k + 1}–{k + len(chunk)}  "
                             f"(red circle = algorithm call; judge: ganglion or not?)",
                    font=font(20), fill=(0, 0, 0))
            for i, (gid, t, lab) in enumerate(chunk):
                rr, cc = divmod(i, ncol)
                x = 10 + cc * (TILE + 10)
                y = 44 + rr * (TILE + 10)
                sheet.paste(t, (x, y))
            outp = CROPS / f"sheet_{sec}_{k // per_sheet + 1}.png"
            sheet.save(outp)
            print("sheet:", outp.name, sheet.size)

    idx = pd.DataFrame(rows)
    idx.to_csv(OUT / "crop_index.csv", index=False, encoding="utf-8-sig")
    print("index rows:", len(idx))
    print(idx.groupby(["section", "zone"]).size().to_string())


if __name__ == "__main__":
    main()
