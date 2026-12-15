"""Phân tích ca lỗi của + TPP: các ca MAE cao nhất, bản đồ sai số và kiểm chứng nguyên nhân.

Bước 1, trên server (cần checkpoint + dữ liệu processed; GPU nếu run chưa lưu nii):
    python -m scripts.failure_cases extract --run outputs/runs/<tpp_run> [--ids 1BB152 1PA118 ...] [--out outputs/failure_cases]
  -> <out>/<id>.npz: mr (uint8, 0..255 theo phân vị trong mask), ct, sct (int16 HU), mask (bool), spacing (z,y,x)
Bước 2, ở local:
    python -m scripts.failure_cases plot [--dir outputs/failure_cases]
"""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_IDS = ["1BB152", "1PA118", "1PA086", "1PA004", "1PA181"]


def extract(args):
    import SimpleITK as sitk
    import torch

    from src.data.dataset import build_dataset
    from src.eval.evaluate import load_checkpoint
    from src.inference.predict import predict_volume

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, method, cfg, _ = load_checkpoint(run / "best.pt", device)
    ds = build_dataset(cfg, args.ids, mode="val")
    nii = run / "eval/test_best/nii/nfe1"
    info = {"run": str(run), "cases": {}}
    for pid in args.ids:
        meta, arr = ds.metas[pid], ds._arrays(pid)
        ct, mask = ds.load_volume(pid)
        if (nii / f"{pid}.nii.gz").exists():
            full = sitk.GetArrayFromImage(sitk.ReadImage(str(nii / f"{pid}.nii.gz")))
            sct, src = full[tuple(slice(a, b) for a, b in meta["bbox"])].astype(np.float32), "nii"
        else:
            sct, src = np.round(predict_volume(method, model, ds, pid, 1, cfg["inference"], device)), "predict"
        lo, hi = (meta["mr_percentiles"][k] for k in ds.mr_keys)
        mr = np.clip((np.asarray(arr["mr"], dtype=np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
        m = mask > 0
        mae = float(np.abs(sct[m] - ct[m]).mean())
        np.savez_compressed(out / f"{pid}.npz", mr=np.round(mr * 255).astype(np.uint8),
                            ct=np.round(ct).astype(np.int16), sct=np.clip(sct, -1024, 3000).astype(np.int16),
                            mask=m, spacing=np.asarray(meta["spacing"][::-1], dtype=np.float32))
        info["cases"][pid] = {"mae": mae, "source": src, "shape": list(ct.shape), "spacing_xyz": meta["spacing"]}
        print(f"{pid}: MAE {mae:.2f} ({src})", flush=True)
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(f"Đã ghi {out}")


CT_WINDOW = (-1000, 1500)  # HU, giống scripts/make_qualitative.py
ERR_LIMIT = 300            # HU, thang sai số có dấu, giống scripts/make_qualitative.py
BONE_HU, GAS_HU, METAL_HU = 300, -400, 2500
NECK_END = 80              # 1BB152: lát z < NECK_END là vùng cổ (sau bbox)

# ca -> (mặt cắt, chỉ số lát, nguyên nhân, mũi tên [(cột, (z, y, x), chữ, độ dời chữ (điểm))]);
# cột 0 MRI, 1 CT, 2 sCT, 3 sai số
CASES = {
    "1BB152": ("sagittal", 106, "neck posture differs between MRI and CT (red: CT bone contour)",
               [(3, (40, 100, 106), "neck", (-30, -22))]),
    "1PA118": ("axial", 61, "hip implant: signal void on MRI, metal and streaks on CT",
               [(0, (61, 100, 355), "signal void", (-28, -22)), (1, (61, 100, 355), "metal", (-28, -22))]),
    "1PA086": ("axial", 42, "rectal gas on CT, absent at MRI time; body outline mismatch",
               [(0, (42, 150, 200), "no gas", (-28, -22)), (1, (42, 150, 200), "gas", (-28, -22))]),
}


def take(vol: np.ndarray, view: str, index: int) -> np.ndarray:
    """Lát 2D để hiển thị: axial [y, x]; sagittal [z lật (trên đầu ở trên), y]."""
    return vol[index] if view == "axial" else vol[::-1, :, index]


def to_display(view: str, shape: tuple, zyx: tuple) -> tuple[int, int]:
    """Tọa độ (z, y, x) của volume -> (hàng, cột) trên lát hiển thị."""
    z, y, x = zyx
    return (y, x) if view == "axial" else (shape[0] - 1 - z, y)


def body_mask(ct: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cơ thể theo từng lát axial: mô (CT > -500) lấp lỗ, giới hạn trong mask."""
    from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes

    body = np.zeros_like(mask)
    for k in range(ct.shape[0]):
        body[k] = binary_fill_holes(binary_erosion((ct[k] > -500) & mask[k], iterations=2))
    return binary_dilation(body, iterations=2) & mask


def zones(ct: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Vùng rời nhau trong mask: kim loại, khí trong cơ thể, viền cơ thể (±5 px), xương, còn lại."""
    from scipy.ndimage import binary_dilation, binary_erosion

    st = np.ones((1, 3, 3), bool)  # chỉ trong mặt phẳng axial (pelvis có lát dày 2.5 mm)
    body = body_mask(ct, mask)
    metal = binary_dilation((ct >= METAL_HU) & mask, st, iterations=5)
    gas = binary_dilation((ct < GAS_HU) & binary_erosion(body, st, iterations=10), st) & mask & ~metal
    edge = binary_dilation(body, st, iterations=5) & ~binary_erosion(body, st, iterations=5) & mask & ~metal & ~gas
    bone = (ct > BONE_HU) & mask & ~metal & ~gas & ~edge
    return {"metal": metal, "gas": gas, "body_edge": edge, "bone": bone,
            "rest": mask & ~metal & ~gas & ~edge & ~bone}


def dice(a: np.ndarray, b: np.ndarray) -> float:
    return float(2 * (a & b).sum() / max(a.sum() + b.sum(), 1))


def diagnose(pid: str, d) -> dict:
    """Số liệu kiểm chứng nguyên nhân cho một ca."""
    ct, sct, mask = d["ct"].astype(np.float32), d["sct"].astype(np.float32), d["mask"]
    err = np.abs(sct - ct) * mask
    row = {"id": pid, "mae": float(err[mask].mean()),
           "bone_dice": dice((ct > BONE_HU) & mask, (sct > BONE_HU) & mask)}
    for name, z in zones(ct, mask).items():
        row[f"{name}_frac"] = float(z.sum() / mask.sum())
        row[f"{name}_err_share"] = float(err[z].sum() / err.sum())
        row[f"{name}_mae"] = float(err[z].mean()) if z.any() else np.nan
        if name == "gas":
            gas = z & (ct < GAS_HU)
            row["gas_ml"] = float(gas.sum() * d["spacing"].prod() / 1000)
            row["gas_recall"] = float(((sct < GAS_HU) & gas).sum() / max(gas.sum(), 1))
    row["metal_ml"] = float(((ct >= METAL_HU) & mask).sum() * d["spacing"].prod() / 1000)
    if pid.startswith("1B"):  # cổ (z < NECK_END) so với hộp sọ
        for part, sl in (("neck", slice(0, NECK_END)), ("head", slice(NECK_END, None))):
            m = mask[sl]
            row[f"{part}_mae"] = float(err[sl][m].mean())
            row[f"{part}_bone_dice"] = dice((ct[sl] > BONE_HU) & m, (sct[sl] > BONE_HU) & m)
    return row


def crop_box(mask2d: np.ndarray, margin: int = 4) -> tuple[slice, slice]:
    ys, xs = np.nonzero(mask2d)
    return (slice(max(ys.min() - margin, 0), ys.max() + margin + 1),
            slice(max(xs.min() - margin, 0), xs.max() + margin + 1))


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    d = Path(args.dir)
    info = json.loads((d / "info.json").read_text())
    data = {pid: np.load(d / f"{pid}.npz") for pid in CASES}
    diag = pd.DataFrame([diagnose(pid, data[pid]) for pid in CASES]).set_index("id")
    diag.round(4).to_csv(d / "failure_cases.csv")
    print(diag.round(2).T.to_string())

    panels, ratios = [], []
    for pid, (view, index, _, _) in CASES.items():
        v = data[pid]
        sp = v["spacing"]  # (z, y, x) mm
        aspect = 1.0 if view == "axial" else float(sp[0] / sp[1])
        m2 = take(v["mask"], view, index)
        box = crop_box(m2)
        ct, sct = take(v["ct"], view, index).astype(np.float32), take(v["sct"], view, index).astype(np.float32)
        p = {"mr": take(v["mr"], view, index), "ct": ct, "sct": sct,
             "err": np.where(m2, sct - ct, np.nan), "mask": m2}
        p = {k: a[box] for k, a in p.items()}
        panels.append((pid, view, index, p, box, aspect, v["ct"].shape))
        h, w = p["mask"].shape
        ratios.append(h * aspect / w)

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                         "axes.unicode_minus": True})
    col_w, title_h = 1.9, 0.32
    fig = plt.figure(figsize=(col_w * 4 + 0.75, col_w * sum(ratios) + title_h * len(panels) + 0.35))
    fig.patch.set_facecolor("black")
    gs = fig.add_gridspec(len(panels), 4, height_ratios=[r + title_h / col_w for r in ratios],
                          left=0.01, right=0.9, top=0.96, bottom=0.005, wspace=0.03, hspace=0.0)
    im_ct = im_err = None
    for r, (pid, view, index, p, box, aspect, shape) in enumerate(panels):
        region = "brain" if pid.startswith("1B") else "pelvis"
        cause, arrows = CASES[pid][2], CASES[pid][3]
        sub = gs[r, :].subgridspec(2, 4, height_ratios=[title_h, ratios[r] * col_w], hspace=0.0, wspace=0.03)
        head = fig.add_subplot(sub[0, :])
        head.axis("off")
        head.text(0.0, 0.25, f"({'abc'[r]}) {pid}, {region} ({view}), MAE {info['cases'][pid]['mae']:.1f} HU: {cause}",
                  color="white", fontsize=9.5, ha="left", va="bottom", transform=head.transAxes)
        axes = [fig.add_subplot(sub[1, c]) for c in range(4)]
        kw = {"aspect": aspect, "interpolation": "nearest"}
        axes[0].imshow(p["mr"], cmap="gray", **kw)
        im_ct = axes[1].imshow(p["ct"], cmap="gray", vmin=CT_WINDOW[0], vmax=CT_WINDOW[1], **kw)
        axes[2].imshow(p["sct"], cmap="gray", vmin=CT_WINDOW[0], vmax=CT_WINDOW[1], **kw)
        im_err = axes[3].imshow(p["err"], cmap="RdBu_r", vmin=-ERR_LIMIT, vmax=ERR_LIMIT, **kw)
        if pid.startswith("1B"):  # viền xương CT chồng lên MRI và sCT để thấy chỗ lệch
            for c in (0, 2):
                axes[c].contour(p["ct"] > BONE_HU, [0.5], colors="#ff4040", linewidths=0.6)
        for c, zyx, text, offset in arrows:
            yy, xx = to_display(view, shape, zyx)
            yy, xx = yy - box[0].start, xx - box[1].start
            axes[c].annotate(text, (xx, yy), xytext=offset, textcoords="offset points", color="#ffd400",
                             fontsize=8, ha="right", va="center",
                             bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.2, "edgecolor": "none"},
                             arrowprops=dict(arrowstyle="->", color="#ffd400", lw=1.0))
        for ax in axes:
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_facecolor("black")
            for s in ax.spines.values():
                s.set_visible(False)
        if r == 0:
            for ax, t in zip(axes, ["MRI", "Ground truth CT", "+ TPP", "sCT − CT"]):
                b = ax.get_position()
                fig.text((b.x0 + b.x1) / 2, 0.985, t, color="white", fontsize=10, ha="center", va="top")
    for k, (im, label) in enumerate([(im_ct, "HU"), (im_err, "sCT − CT (HU)")]):
        cax = fig.add_axes([0.915, 0.53 - 0.47 * k, 0.012, 0.38])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label(label, color="white", fontsize=8.5)
        cb.ax.tick_params(colors="white", labelsize=7.5)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"failure_cases.{ext}", dpi=250, facecolor=fig.get_facecolor())
    print(f"Đã ghi {d}/failure_cases.png / .pdf / .csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--run", required=True)
    e.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    e.add_argument("--out", default="outputs/failure_cases")
    p = sub.add_parser("plot")
    p.add_argument("--dir", default="outputs/failure_cases")
    args = ap.parse_args()
    {"extract": extract, "plot": plot}[args.cmd](args)


if __name__ == "__main__":
    main()
