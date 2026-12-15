"""TPP dùng những lát nào trong khối 9 lát? (chạy được trên CPU)

    python -m scripts.tpp_slice_usage measure --ckpt best.pt --npz outputs/hinh_dinh_tinh*/1*.npz --out <dir>
    python -m scripts.tpp_slice_usage plot --dir <dir>     (cần thêm <dir>/weight_norms.csv: chuẩn L2 trọng số theo lát)

Đo trên các npz của scripts/make_qualitative.py export (mr đã chuẩn hóa, ct, mask, spacing). Chỉ thay đổi khối lát đi
vào nhánh TPP; encoder chính luôn nhận 3 lát giữa như cũ.
  contrib: RMS đóng góp của từng vị trí lát vào đầu ra conv (9,1,1) ở mỗi mức (trọng số x đặc trưng thật);
  jac:     chuẩn Frobenius của d sCT / d lát k (ước lượng bằng vectơ Gauss ngẫu nhiên), tức độ nhạy theo từng lát MRI;
  drop_*:  thay riêng lát k bằng trung bình hai lát kề (đầu mút: lát kề) -> mức sCT thay đổi và MAE tăng (HU);
  trunc:   MAE khi nhánh TPP chỉ còn các lát |k| <= r, lát ngoài lặp lại lát gần nhất (giống cách lấp biên lúc train).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import denormalize_ct, neighbor_indices, slice_stride
from src.data.preprocess import parse_id
from src.models import build_model


def load_model(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(c["cfg"]["model"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c["model"].items()})
    return model.eval(), c["cfg"]


def patches(mask: np.ndarray, size: int) -> list[tuple[slice, slice]]:
    """Cửa sổ size x size phủ bề ngang mask (1 hoặc nhiều, không trộn), giữa theo chiều dọc. mask đã pad >= size."""
    h, w = mask.shape
    y0 = int(np.clip(np.nonzero(mask)[0].mean() - size // 2, 0, h - size))
    n = int(np.ceil(w / size))
    return [(slice(y0, y0 + size), slice(x, x + size)) for x in np.linspace(0, w - size, n).round().astype(int)]


def pad(a, size, value):
    ph, pw = (max(size - n, 0) for n in a.shape[-2:])
    return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)], constant_values=value)


class BranchInput:
    """Cho nhánh TPP nhận khối lát khác với khối của encoder chính."""

    def __init__(self, model):
        self.x, self.forward = None, model.mv_extract.forward
        model.mv_extract.forward = lambda x: self.forward(x if self.x is None else self.x)


def measure(args):
    model, cfg = load_model(args.ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    branch, dc = BranchInput(model), cfg["data"]
    c, size = dc["context_slices"], dc["patch_size"]
    K = 2 * c + 1
    contrib = {}

    def hook(level):
        def fn(mod, inp, out):
            if not contrib.get("on"):
                return
            h, w = inp[0], mod.weight
            contrib[level] = [float(torch.einsum("bihw,oi->bohw", h[:, :, k], w[:, :, k, 0, 0]).pow(2).mean().sqrt())
                              for k in range(K)]
        return fn

    for i, fuse in enumerate(model.mv_extract.fuse):
        fuse[3].register_forward_hook(hook(i + 1))
    files = {Path(f).stem: f for f in args.npz}
    gen = torch.Generator().manual_seed(0)
    rows = []
    for pid, f in sorted(files.items()):
        d = np.load(f)
        mr, ct, mask = d["mr"].astype(np.float32), d["ct"].astype(np.float32), d["mask"] > 0
        stride, n = slice_stride(float(d["spacing"][2]), dc["context_mm"]), len(mr)
        area = mask.sum((1, 2))
        # chỉ lấy lát đủ 9 lát thật (không lặp ở biên) và mask đủ lớn
        ok = [z for z in range(c * stride, n - c * stride) if area[z] >= 0.25 * area.max()]
        for z in np.array(ok)[np.linspace(0, len(ok) - 1, args.slices).round().astype(int)]:
            x9 = pad(mr[neighbor_indices(z, n, c, stride)], size, -1.0)
            y, m = pad(ct[z], size, -1024.0), pad(mask[z], size, False)
            for win in patches(m, size):
                x = torch.from_numpy(np.ascontiguousarray(x9[(slice(None), *win)]))[None]
                t, mm = torch.from_numpy(y[win].copy()), torch.from_numpy(m[win].copy())
                base = {"id": pid, "region": parse_id(pid)["region"], "z": int(z), "x0": win[1].start, "n": int(mm.sum())}
                with torch.no_grad():
                    for r in range(c + 1):
                        branch.x = x[:, [min(max(k, c - r), c + r) for k in range(K)]]
                        hu = denormalize_ct(model(x)[0, 0].clamp(-1, 1), dc["ct_clip"])
                        rows.append({**base, "kind": "trunc", "k": r, "value": float((hu - t).abs()[mm].mean())})
                    contrib["on"] = True
                    branch.x = x
                    full = denormalize_ct(model(x)[0, 0].clamp(-1, 1), dc["ct_clip"])
                    contrib["on"] = False
                    for k in range(K):
                        branch.x = x.clone()
                        near = [j for j in (k - 1, k + 1) if 0 <= j < K]
                        branch.x[:, k] = x[:, near].mean(1)
                        hu = denormalize_ct(model(x)[0, 0].clamp(-1, 1), dc["ct_clip"])
                        rows.append({**base, "kind": "drop_change", "k": k - c, "value": float((hu - full).abs()[mm].mean())})
                        rows.append({**base, "kind": "drop_mae", "k": k - c,
                                     "value": float(((hu - t).abs() - (full - t).abs())[mm].mean())})
                for lev in range(1, len(model.mv_extract.fuse) + 1):
                    rows += [{**base, "kind": f"contrib{lev}", "k": k - c, "value": v} for k, v in enumerate(contrib[lev])]
                g2 = torch.zeros(K)
                for _ in range(args.probes):
                    branch.x = x.clone().requires_grad_(True)
                    out = model(x)[0, 0]
                    (g,) = torch.autograd.grad((out * torch.randn(out.shape, generator=gen) * mm).sum(), branch.x)
                    g2 += g[0].pow(2).sum((1, 2)) / args.probes
                rows += [{**base, "kind": "jac", "k": k - c, "value": float(v.sqrt())} for k, v in enumerate(g2)]
                branch.x = None
        print(f"{pid}: xong (bước lát {stride})", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "slice_usage.csv", index=False)
    print(f"Đã ghi {out}/slice_usage.csv")


RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # một sắc xanh


def plot(args):
    """(a) tỉ lệ chuẩn L2 trọng số conv (9,1,1) theo vị trí lát, mỗi mức (trung bình các seed);
    (b) tỉ lệ độ nhạy của sCT theo từng lát MRI đầu vào nhánh TPP (trung bình theo bệnh nhân), não và chậu."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    d = Path(args.dir)
    w = pd.read_csv(d / "weight_norms.csv")
    w["share"] = w["norm"] / w.groupby(["seed", "level"])["norm"].transform("sum") * 100
    a = w.groupby(["level", "k"])["share"].mean().unstack("k")
    u = pd.read_csv(d / "slice_usage.csv")
    j = u[u["kind"] == "jac"].groupby(["region", "id", "k"])["value"].mean().unstack("k")
    j = j.div(j.sum(axis=1), axis=0) * 100
    b = j.groupby(level="region").mean().loc[["brain", "pelvis"]]
    n = j.groupby(level="region").size()
    print("(a)\n" + a.round(1).to_string() + "\n(b)\n" + b.round(1).to_string())

    plt.rcParams.update({"pdf.fonttype": 42, "font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 13})
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    vmax = 20.0
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.4, 5.6), gridspec_kw={"height_ratios": [4, 2], "hspace": 0.75})
    for ax, tab, ylab in ((ax_a, a, [f"Level {s}" for s in a.index]),
                          (ax_b, b, [f"{r.capitalize()} (n = {n[r]})" for r in b.index])):
        im = ax.imshow(tab.values, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        for (i, k), v in np.ndenumerate(tab.values):
            ax.text(k, i, f"{v:.1f}", ha="center", va="center", fontsize=11.5,
                    color="white" if v > 12.5 else "#111111")
        ax.set_yticks(range(len(ylab)), ylab)
        ax.set_xticks(range(tab.shape[1]), [f"{k:+d}".replace("-", "\u2212") if k else "0" for k in tab.columns])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, tab.shape[1]), minor=True)
        ax.set_yticks(np.arange(-0.5, tab.shape[0]), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
    ax_a.set_title("(a) Learned weights of the 9×1×1 convolution (share of L2 norm, %)", loc="left", fontsize=13.5,
                   fontweight="bold")
    ax_b.set_title("(b) Sensitivity of the synthetic CT to each input slice (share, %)", loc="left", fontsize=13.5,
                   fontweight="bold")
    ax_b.set_xlabel("Slice offset from the target slice (negative: inferior)")
    cb = fig.colorbar(im, ax=[ax_a, ax_b], fraction=0.03, pad=0.02)
    cb.set_label("%")
    cb.outline.set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(d / f"tpp_slice_usage.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"Đã ghi {d}/tpp_slice_usage.png / .pdf")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("measure")
    q.add_argument("--ckpt", required=True)
    q.add_argument("--npz", nargs="+", required=True)
    q.add_argument("--slices", type=int, default=8, help="số lát mỗi bệnh nhân")
    q.add_argument("--probes", type=int, default=2)
    q.add_argument("--out", required=True)
    q.set_defaults(func=measure)
    q = sub.add_parser("plot")
    q.add_argument("--dir", required=True)
    q.set_defaults(func=plot)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
