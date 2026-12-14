"""Đường MAE trên validation theo optimizer step, đọc từ val_log.csv của các run (chạy ở local).

    python -m scripts.plot_val_curves [--runs outputs/runs] [--out outputs/hinh_huan_luyen/val_mae_curves]

Vẽ năm mô hình trong chuỗi, seed 42; file csv kèm theo có thêm các seed khác của + AG và + TPP.
MAE là val nhanh lúc train: 5 lát cố định mỗi bệnh nhân val, trung bình theo bệnh nhân (không phải val toàn volume).
Trục y ngắt quãng (Y_LOW, Y_HIGH) để hiện đủ điểm vọt của pix2pix mà không ép phẳng các đường còn lại.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# nhãn: (các mẫu tên run, seed 42 đứng đầu; màu; ký hiệu điểm)
MODELS = {
    "pix2pix": (["pix2pix_2026*"], "#ee7fac", "X"),
    "U-Net 2.5D": (["unet2d_baseline_2026*"], "#f2a600", "D"),
    "+ GN": (["unet2d_baseline_gn_2026*"], "#00b894", "^"),
    "+ AG": (["unet2d_gn_ag_2026*", "unet2d_gn_ag_s[0-9]_*"], "#f47230", "s"),
    "+ TPP": (["unet2d_gn_ag_mvp_2026*", "unet2d_gn_ag_mvp_s[0-9]_*"], "#257de0", "o"),
}
Y_LOW, Y_HIGH = (65, 126), (196, 214)  # HU, hai đoạn của trục y


def load_curves(root: Path, patterns: list[str]) -> pd.DataFrame:
    """Bảng step x run của val MAE (cột theo thứ tự patterns)."""
    cols = {}
    for pat in patterns:
        for run in sorted(root.glob(pat)):
            log = pd.read_csv(run / "val_log.csv").drop_duplicates("step", keep="last").set_index("step")
            cols[run.name] = log["mae_nfe1"]
    if not cols:
        raise FileNotFoundError(f"không có run khớp {patterns} trong {root}")
    return pd.DataFrame(cols)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="outputs/runs")
    p.add_argument("--out", default="outputs/hinh_huan_luyen/val_mae_curves")
    args = p.parse_args()

    plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 12,
                         "axes.edgecolor": "#8a8a8a", "axes.labelcolor": "#222222", "xtick.color": "#444444",
                         "ytick.color": "#444444"})
    curves = {m: load_curves(Path(args.runs), pats) for m, (pats, _, _) in MODELS.items()}
    fig, (top, a) = plt.subplots(2, 1, sharex=True, figsize=(6.4, 4.4),
                                 gridspec_kw={"height_ratios": [Y_HIGH[1] - Y_HIGH[0], Y_LOW[1] - Y_LOW[0]], "hspace": 0.07})

    for name, df in curves.items():
        _, color, marker = MODELS[name]
        y = df.iloc[:, 0]
        for ax in (top, a):
            ax.plot(df.index / 1000, y, color=color, marker=marker, ms=6.5, lw=2, mec="white", mew=0.8, label=name, zorder=3)
        print(f"{name}: {df.shape[1]} run, step cuối " + ", ".join(f"{v:.2f}" for v in df.iloc[-1]))
    a.set_ylim(*Y_LOW)
    top.set_ylim(*Y_HIGH)
    top.set_yticks([200, 210])
    a.set_xlabel("Optimizer steps (×1000)")
    a.set_ylabel("Validation MAE (HU)")
    a.set_xticks(np.arange(1, 11))
    for ax in (top, a):
        ax.grid(axis="y", color="#e3e3e3", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", length=0)
    cut = {"marker": [(-1, -0.6), (1, 0.6)], "ms": 9, "ls": "none", "color": "#666666", "mew": 1.2, "clip_on": False}
    top.plot([0], [0], transform=top.transAxes, **cut)  # dấu ngắt trục
    a.plot([0], [1], transform=a.transAxes, **cut)
    a.legend(frameon=False, fontsize=11.5, ncol=5, loc="upper center", bbox_to_anchor=(0.46, -0.17), columnspacing=1.2,
             handlelength=1.7, handletextpad=0.4)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    pd.concat(curves, axis=1).round(3).to_csv(out.with_suffix(".csv"))
    print(f"Đã ghi {out}.png / .pdf / .csv")


if __name__ == "__main__":
    main()
