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


def plot(args):
    raise NotImplementedError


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
