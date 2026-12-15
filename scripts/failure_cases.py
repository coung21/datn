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


def plot(args):
    raise NotImplementedError


if __name__ == "__main__":
    main()
