"""So sánh từng bệnh nhân test: MAE của + AG (trục x) so với + TPP (trục y), chạy ở local.

    python -m scripts.plot_patient_scatter [--runs outputs/runs] [--out outputs/hinh_so_sanh/patient_scatter_ag_tpp]

Mỗi điểm là một ca; MAE của ca là trung bình 5 seed của mô hình đó (đọc eval/test_best/per_patient.csv).
Điểm dưới đường y = x là ca TPP tốt hơn. Ca có ghi chú đặc biệt trong split (kim loại, artifact) vẽ rỗng.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "ag": ["unet2d_gn_ag_2026*", "unet2d_gn_ag_s[0-9]_*"],
    "tpp": ["unet2d_gn_ag_mvp_2026*", "unet2d_gn_ag_mvp_s[0-9]_*"],
}
REGIONS = {"brain": ("Brain", "#7b4fd6", "o"), "pelvis": ("Pelvis", "#e07b00", "s")}
# ca ghi nhãn -> độ dời nhãn (điểm): lệch nhiều nhất mỗi phía đường chéo và ca có implant
LABELS = {"1BB152": (-9, 0), "1PA004": (9, 0), "1PA118": (8, -14), "1PA181": (22, -46)}


def load_mean(root: Path, patterns: list[str]) -> tuple[pd.DataFrame, int]:
    """MAE trung bình theo seed cho từng ca (index id, cột region, special, mae)."""
    frames = [pd.read_csv(run / "eval/test_best/per_patient.csv").set_index("id")
              for pat in patterns for run in sorted(root.glob(pat))]
    if not frames:
        raise FileNotFoundError(f"không có run khớp {patterns} trong {root}")
    mae = pd.concat([f["mae"] for f in frames], axis=1).mean(axis=1)
    return frames[0][["region", "special"]].assign(mae=mae), len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="outputs/runs")
    ap.add_argument("--out", default="outputs/hinh_so_sanh/patient_scatter_ag_tpp")
    args = ap.parse_args()
    root, out = Path(args.runs), Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    ag, n_ag = load_mean(root, MODELS["ag"])
    tpp, n_tpp = load_mean(root, MODELS["tpp"])
    df = ag.rename(columns={"mae": "mae_ag"}).join(tpp[["mae"]].rename(columns={"mae": "mae_tpp"}), how="inner")
    df["diff"] = df["mae_tpp"] - df["mae_ag"]
    df.round(3).to_csv(out.with_suffix(".csv"), index_label="id")
    print(f"{len(df)} ca, seed: AG {n_ag}, TPP {n_tpp}")
    for reg, g in df.groupby("region"):
        print(f"  {reg}: TPP tốt hơn {(g['diff'] < 0).sum()}/{len(g)}, chênh trung bình {g['diff'].mean():+.2f} HU")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "font.size": 14, "axes.unicode_minus": True})

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    lo = np.floor(min(df["mae_ag"].min(), df["mae_tpp"].min()) / 10) * 10 - 2
    hi = np.ceil(max(df["mae_ag"].max(), df["mae_tpp"].max()) / 10) * 10 + 2
    ax.plot([lo, hi], [lo, hi], color="#555555", lw=1.2, ls="--", zorder=1)
    ax.text(hi - 3, hi - 1, "y = x", ha="right", va="top", color="#555555", fontsize=13, style="italic")

    for reg, (name, color, marker) in REGIONS.items():
        g = df[df["region"] == reg]
        better = int((g["diff"] < 0).sum())
        label = f"{name} (TPP better in {better}/{len(g)})"
        normal, special = g[~g["special"]], g[g["special"]]
        ax.scatter(normal["mae_ag"], normal["mae_tpp"], s=46, c=color, marker=marker,
                   edgecolors="white", linewidths=0.8, zorder=3, label=label)
        ax.scatter(special["mae_ag"], special["mae_tpp"], s=46, facecolors="white", edgecolors=color,
                   marker=marker, linewidths=1.6, zorder=3)
        for pid in LABELS.keys() & set(g.index):
            (dx, dy), ha = LABELS[pid], "left" if LABELS[pid][0] > 0 else "right"
            ax.annotate(pid, (g.at[pid, "mae_ag"], g.at[pid, "mae_tpp"]), xytext=(dx, dy),
                        textcoords="offset points", ha=ha, va="center", fontsize=11, color="#333333",
                        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8, shrinkA=1, shrinkB=4)
                        if abs(dy) > 20 else None)

    if df["special"].any():
        ax.scatter([], [], s=46, facecolors="white", edgecolors="#555555", marker="o", linewidths=1.6,
                   label="Flagged case (implant / artifact)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("MAE of + AG (HU)")
    ax.set_ylabel("MAE of + TPP (HU)")
    ax.grid(color="#e6e6e6", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=12, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    print(f"Đã ghi {out}.png / .pdf / .csv")


if __name__ == "__main__":
    main()
