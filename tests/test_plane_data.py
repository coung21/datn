import json

import numpy as np
import torch

from scripts.make_plane_data import convert
from src.data.dataset import SliceDataset, normalize_mr


def make_case(root, pid="1PA001", shape=(6, 20, 30), spacing_xyz=(1.0, 1.0, 2.5)):
    d = root / "pelvis" / pid
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    mr = rng.uniform(0, 100, shape).astype(np.float32)
    ct = rng.uniform(-1000, 1000, shape).astype(np.float32)
    mask = np.zeros(shape, np.uint8)
    mask[1:5, 3:17, 4:26] = 1
    for name, arr in (("mr", mr), ("ct", ct), ("mask", mask)):
        np.save(d / f"{name}.npy", arr)
    meta = {"shape": list(shape), "spacing": list(spacing_xyz), "bbox": [[0, 6], [1, 21], [2, 32]],
            "mr_percentiles": {"0.5": 0.0, "99.5": 100.0},
            "slice_mask_area": mask.sum(axis=(1, 2)).tolist()}
    (d / "meta.json").write_text(json.dumps(meta))
    return d, mr, ct, mask


def test_convert_coronal_meta_and_slices(tmp_path):
    src, mr, ct, mask = make_case(tmp_path / "src")
    out = tmp_path / "cor" / "pelvis" / "1PA001"
    convert(src, out, "coronal")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["shape"] == [20, 6, 30]
    assert meta["spacing"] == [1.0, 2.5, 1.0]  # (x, z, y) theo SimpleITK cho mảng (y, z, x)
    assert meta["bbox"] == [[1, 21], [0, 6], [2, 32]]
    assert meta["slice_mask_area"] == mask.sum(axis=(0, 2)).tolist()
    assert meta["slice_axis"] == "coronal"

    ds = SliceDataset(tmp_path / "cor", ["1PA001"], mode="val", context_slices=1, context_mm=2.0)
    m, c, k = ds.load_slice("1PA001", 10)  # stride = round(2 / 1) = 2 -> lát y 8, 10, 12
    np.testing.assert_allclose(m, normalize_mr(mr[:, [8, 10, 12], :].transpose(1, 0, 2), 0.0, 100.0))
    np.testing.assert_array_equal(k[0], mask[:, 10, :])


def test_convert_sagittal(tmp_path):
    src, mr, ct, mask = make_case(tmp_path / "src")
    out = tmp_path / "sag" / "pelvis" / "1PA001"
    convert(src, out, "sagittal")
    meta = json.loads((out / "meta.json").read_text())
    assert meta["shape"] == [30, 6, 20]
    assert meta["spacing"] == [1.0, 2.5, 1.0]
    vol, _ = SliceDataset(tmp_path / "sag", ["1PA001"], mode="val").load_volume("1PA001")
    np.testing.assert_array_equal(vol, ct.transpose(2, 0, 1))


def test_flip_slab_reverses_slices_only(tmp_path):
    src, *_ = make_case(tmp_path / "src")
    convert(src, tmp_path / "sag" / "pelvis" / "1PA001", "sagittal")
    kw = dict(mode="train", patch_size=32, context_slices=2, context_mm=1.0, min_foreground=0.0)
    flipped = SliceDataset(tmp_path / "sag", ["1PA001"], hflip=1.0, flip_mode="slab", **kw)
    plain = SliceDataset(tmp_path / "sag", ["1PA001"], hflip=0.0, **kw)
    torch.manual_seed(0)
    a = flipped[3]
    torch.manual_seed(0)
    b = plain[3]
    assert a["flip"] and not b["flip"]
    torch.testing.assert_close(a["cond"], b["cond"].flip(0))
    torch.testing.assert_close(a["ct"], b["ct"])
