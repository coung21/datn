"""Đường MAE trên validation theo optimizer step, đọc từ val_log.csv của các run (chạy ở local).

    python -m scripts.plot_val_curves [--runs outputs/runs] [--out outputs/hinh_huan_luyen/val_mae_curves]

(a) năm mô hình trong chuỗi, seed 42; (b) + AG và + TPP, trung bình và khoảng min-max của 5 seed.
MAE là val nhanh lúc train: 5 lát cố định mỗi bệnh nhân val, trung bình theo bệnh nhân (không phải val toàn volume).
Giá trị vượt Y_MAX nằm ngoài khung, ghi số thật ở mép trên.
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
Y_MAX = 126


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
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})

    for name, df in curves.items():
        _, color, marker = MODELS[name]
        y = df.iloc[:, 0]
        a.plot(df.index / 1000, y, color=color, marker=marker, ms=6.5, lw=2, mec="white", mew=0.8,
               label=name, zorder=3)
        for step, v in y[y > Y_MAX].items():
            a.annotate(f"↑ {v:.0f}", (step / 1000, Y_MAX), xytext=(0, -3), textcoords="offset points", ha="center",
                       va="top", fontsize=10.5, color="#222222", bbox={"fc": "white", "ec": "none", "pad": 1}, zorder=5)
        if df.shape[1] > 1:
            x, mean = df.index / 1000, df.mean(axis=1)
            b.fill_between(x, df.min(axis=1), df.max(axis=1), color=color, alpha=0.2, lw=0, zorder=2)
            b.plot(x, mean, color=color, marker=marker, ms=6.5, lw=2, mec="white", mew=0.8, label=name, zorder=3)
        print(f"{name}: {df.shape[1]} run, step cuối " + ", ".join(f"{v:.2f}" for v in df.iloc[-1]))
    a.set_ylim(65, Y_MAX)
    b.set_ylim(66, 96)
    for ax, title in ((a, "(a) All models, one seed"), (b, "(b) + AG and + TPP, five seeds")):
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
        ax.set_xlabel("Optimizer steps (×1000)")
        ax.set_ylabel("Validation MAE (HU)")
        ax.set_xticks(np.arange(1, 11))
        ax.grid(axis="y", color="#e3e3e3", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False, fontsize=11, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=1.0,
             handlelength=1.6, handletextpad=0.4)
    b.legend(frameon=False, fontsize=11, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), handlelength=1.6)
    fig.tight_layout(w_pad=2)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    pd.concat(curves, axis=1).round(3).to_csv(out.with_suffix(".csv"))
    print(f"Đã ghi {out}.png / .pdf / .csv")


if __name__ == "__main__":
    main()
