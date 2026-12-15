"""Phân bố HU của sCT so với CT trong mask, theo vùng, trên tập test. 2 bước.

Bước 1, trên server: đếm histogram từng bệnh nhân (sCT lấy từ nii đã lưu của run nếu có, không thì dự đoán lại trên
GPU; không ghi gì vào thư mục run)

    python -m scripts.hu_histogram count --model "pix2pix" outputs/runs/pix2pix_<...> ... --out outputs/hu_hist

Bước 2, ở local: vẽ, mỗi vùng 1 khung, trục y log; mỗi bệnh nhân có trọng số như nhau (histogram chuẩn hóa từng ca rồi
lấy trung bình), giống cách lấy trung bình MAE theo bệnh nhân.

    python -m scripts.hu_histogram plot --dir outputs/hu_hist [--models "+ AG" "+ TPP"]

HU được clip về [-1024, 3000] như khi tính metric; bin rộng BIN_HU.
"""

import argparse
import json
from pathlib import Path

import numpy as np

HU_RANGE = (-1024, 3000)
BIN_HU = 4
EDGES = np.arange(HU_RANGE[0], HU_RANGE[1] + BIN_HU, BIN_HU)
REGIONS = ("brain", "pelvis")


def hist(hu: np.ndarray, mask: np.ndarray) -> np.ndarray:
    v = np.clip(hu[mask > 0], *HU_RANGE)
    return np.histogram(v, EDGES)[0].astype(np.int64)


def count(args):
    import SimpleITK as sitk
    import torch

    from src.data.dataset import build_dataset, load_split
    from src.eval.evaluate import load_checkpoint
    from src.inference.predict import predict_volume

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counts, ds = {}, None
    for label, run in args.model:
        run = Path(run)
        model, method, cfg, _ = load_checkpoint(run / "best.pt", device)
        ids = load_split(cfg["data"]["split"]["file"])["test"]
        ds = build_dataset(cfg, ids, mode="val")
        nii = run / "eval/test_best/nii/nfe1"
        rows = []
        for pid in ids:
            ct, mask = ds.load_volume(pid)
            if "CT" not in counts or len(counts["CT"]) < len(ids):
                counts.setdefault("CT", []).append(hist(ct, mask))
            if (nii / f"{pid}.nii.gz").exists():
                full = sitk.GetArrayFromImage(sitk.ReadImage(str(nii / f"{pid}.nii.gz")))
                sct = full[tuple(slice(a, b) for a, b in ds.metas[pid]["bbox"])].astype(np.float32)
            else:
                sct = np.round(predict_volume(method, model, ds, pid, 1, cfg["inference"], device))
            rows.append(hist(sct, mask))
        counts[label] = rows
        print(f"{label}: {'nii' if nii.exists() else 'dự đoán lại'}, {len(rows)} ca", flush=True)
        del model
    np.savez_compressed(out / "hist.npz", edges=EDGES, **{k: np.stack(v) for k, v in counts.items()})
    (out / "info.json").write_text(json.dumps({"labels": ["CT", *[m[0] for m in args.model]], "ids": list(ids),
                                               "runs": {m[0]: m[1] for m in args.model}}, indent=1, ensure_ascii=False))
    print(f"Đã ghi {out}")


# màu theo thứ tự cố định của chuỗi mô hình (giống scripts/plot_val_curves.py); CT: xám đặc
COLORS = {"pix2pix": "#ee7fac", "U-Net 2.5D": "#f2a600", "+ GN": "#00b894", "+ AG": "#f47230", "+ TPP": "#257de0"}
STYLES = {"pix2pix": ":", "U-Net 2.5D": "-.", "+ GN": (0, (5, 2)), "+ AG": "--", "+ TPP": "-"}
TISSUE_EDGES = {-210: "air | fat", -20: "", 120: "", 555: "marrow | cortical"}  # ranh giới lớp mô SynthRAD2023
MERGE = 10  # gộp MERGE bin khi vẽ (BIN_HU * MERGE HU mỗi bin)


def region_density(h: np.ndarray, ids: list[str], region: str) -> np.ndarray:
    """Trung bình theo bệnh nhân của histogram chuẩn hóa (tỉ lệ voxel mỗi bin)."""
    sel = np.array([("B" if region == "brain" else "P") == pid[1] for pid in ids])
    h = np.pad(h[sel], ((0, 0), (0, -h.shape[1] % MERGE)))  # bin cuối có thể thiếu, đệm 0
    g = h.reshape(sel.sum(), -1, MERGE).sum(-1).astype(np.float64)
    return (g / g.sum(1, keepdims=True)).mean(0)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(args.dir)
    info = json.loads((d / "info.json").read_text())
    h = np.load(d / "hist.npz")
    models = args.models or [m for m in info["labels"] if m != "CT"]
    e = h["edges"]
    edges = e[0] + BIN_HU * MERGE * np.arange(-(-(len(e) - 1) // MERGE) + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 13,
                         "axes.edgecolor": "#8a8a8a", "xtick.color": "#444444", "ytick.color": "#444444"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    rows = []
    for ax, region in zip(axes, REGIONS):
        ct = region_density(h["CT"], info["ids"], region)
        ax.fill_between(mid, ct, 1e-9, step="mid", color="#b9b9b9", lw=0, label="CT", zorder=1)
        for m in models:
            y = region_density(h[m], info["ids"], region)
            ax.step(mid, y, where="mid", color=COLORS.get(m, "#444444"), ls=STYLES.get(m, "-"), lw=1.8, label=m, zorder=3)
            rows.append({"region": region, "model": m, **{f"{lo}..{hi}": float(y[(mid >= lo) & (mid < hi)].sum() * 100)
                                                       for lo, hi in TISSUE_BANDS}})
        rows.append({"region": region, "model": "CT", **{f"{lo}..{hi}": float(ct[(mid >= lo) & (mid < hi)].sum() * 100)
                                                       for lo, hi in TISSUE_BANDS}})
        for x in TISSUE_EDGES:
            ax.axvline(x, color="#9a9a9a", lw=0.8, ls=(0, (2, 2)), zorder=2)
        ax.set_yscale("log")
        ax.set_ylim(1e-6, 1)
        ax.set_xlim(-1050, 2050)
        ax.set_xlabel("HU")
        n = sum(("B" if region == "brain" else "P") == pid[1] for pid in info["ids"])
        ax.set_title(f"{region.capitalize()} ({n} test patients)", fontsize=14, fontweight="bold", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Fraction of voxels per {BIN_HU * MERGE} HU")
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, ncol=len(ls), loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=13,
               handlelength=2.0, columnspacing=1.2, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    stem = d / ("hu_histogram" if args.models is None else "hu_histogram_" + "_".join(
        "".join(ch for ch in m if ch.isalnum()) for m in models))
    for ext in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    import pandas as pd
    tab = pd.DataFrame(rows)
    tab.round(2).to_csv(d / "tissue_fractions.csv", index=False)
    print(tab.round(2).to_string(index=False))
    print(f"Đã ghi {stem}.png / .pdf")


TISSUE_BANDS = [(-1024, -210), (-210, -20), (-20, 120), (120, 555), (555, 3001)]

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("count")
    c.add_argument("--model", nargs=2, action="append", required=True, metavar=("LABEL", "RUN"))
    c.add_argument("--out", default="outputs/hu_hist")
    c.set_defaults(func=count)
    q = sub.add_parser("plot")
    q.add_argument("--dir", default="outputs/hu_hist")
    q.add_argument("--models", nargs="+", default=None)
    q.set_defaults(func=plot)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
