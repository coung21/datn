"""Tạo bản dữ liệu processed đã chuyển trục để U-Net chính học trên lát coronal hoặc sagittal (ablation mặt cắt).

    python -m scripts.make_plane_data --plane coronal --src data/processed --out ~/datn_data/processed_coronal

Mảng gốc có trục (z, y, x). Bản mới đưa trục vuông góc với mặt cắt lên đầu:
    coronal : (y, z, x)  - lát là ảnh (z, x)
    sagittal: (x, z, y)  - lát là ảnh (z, y)
meta.json được tính lại cho khung mới (shape, spacing theo thứ tự SimpleITK, bbox, diện tích mask từng lát) để dataset,
huấn luyện và suy luận dùng nguyên như dữ liệu axial; stride khối lát = round(context_mm / spacing lát mới).
MAE/PSNR tính trên cùng tập voxel, SSIM là 3D nên số đo so sánh trực tiếp được với run axial.
Không ghi được nii về hình học gốc (src.inference.predict.save_nifti báo lỗi khi slice_axis != axial).
"""

import argparse
import json
from pathlib import Path

import numpy as np

PERM = {"coronal": (1, 0, 2), "sagittal": (2, 0, 1)}  # thứ tự trục (z, y, x) gốc của mảng mới
ARRAYS = ("ct", "mr", "mask")


def convert_meta(meta: dict, plane: str) -> dict:
    perm = PERM[plane]
    spacing_zyx = meta["spacing"][::-1]  # meta lưu (x, y, z) theo SimpleITK
    new = dict(meta)
    new["shape"] = [meta["shape"][a] for a in perm]
    new["spacing"] = [spacing_zyx[a] for a in perm][::-1]
    new["bbox"] = [meta["bbox"][a] for a in perm]
    new["slice_axis"] = plane
    return new


def convert(src_dir: Path, out_dir: Path, plane: str) -> None:
    meta = json.loads((src_dir / "meta.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = None
    for name in ARRAYS:
        arr = np.ascontiguousarray(np.transpose(np.load(src_dir / f"{name}.npy"), PERM[plane]))
        np.save(out_dir / f"{name}.npy", arr)
        if name == "mask":
            mask = arr
    new = convert_meta(meta, plane)
    new["slice_mask_area"] = (mask > 0).sum(axis=(1, 2)).astype(int).tolist()
    (out_dir / "meta.json").write_text(json.dumps(new, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plane", choices=list(PERM), required=True)
    ap.add_argument("--src", default="data/processed")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out).expanduser()
    cases = sorted(p.parent for p in src.glob("*/*/meta.json"))
    for i, d in enumerate(cases):
        convert(d, out / d.parent.name / d.name, args.plane)
        if (i + 1) % 50 == 0 or i + 1 == len(cases):
            print(f"{args.plane}: {i + 1}/{len(cases)}", flush=True)


if __name__ == "__main__":
    main()
