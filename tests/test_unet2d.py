import numpy as np
import pytest
import torch

from src.models import UNet2D, build_model
from src.models.unet2d import AdaGroupNorm, MultiViewPyramid, RegionFiLMGroupNorm
from src.utils.config import load_config


def test_param_count_from_base_config():
    model = build_model(load_config("configs/base.yaml")["model"])
    n = sum(p.numel() for p in model.parameters())
    assert 30e6 <= n <= 32e6, f"{n / 1e6:.2f}M"


@pytest.mark.parametrize("norm", ["batch", "instance", "group"])
@pytest.mark.parametrize("size", [32, 64])
def test_forward_backward(norm, size):
    torch.manual_seed(0)
    model = UNet2D(base_channels=8, depth=3, norm=norm)
    out = model(torch.randn(2, 3, size, size))
    assert out.shape == (2, 1, size, size) and torch.isfinite(out).all()
    out.mean().backward()
    assert model.down[0][0].weight.grad.abs().sum() > 0


def test_bad_input_raises():
    model = UNet2D(base_channels=8, depth=3).eval()
    with pytest.raises(AssertionError):
        model(torch.randn(1, 3, 36, 36))  # 36 không chia hết cho 2^3
    with pytest.raises(AssertionError):
        model(torch.randn(1, 4, 32, 32))  # sai số kênh
    with pytest.raises(ValueError):
        UNet2D(norm="layer")


def test_attention_gate_formula():
    """alpha = sigmoid(psi(ReLU(GN(W_x x) + GN(W_g g)))), x_hat = alpha * x."""
    from src.models.unet2d import AttentionGate
    torch.manual_seed(0)
    gate = AttentionGate(64, "group")
    x, g = torch.randn(2, 64, 16, 16), torch.randn(2, 64, 16, 16)
    out = gate(x, g)
    alpha = torch.sigmoid(gate.psi(torch.relu(gate.w_x(x) + gate.w_g(g))))
    assert gate.w_x[0].out_channels == 32 and gate.psi.bias is not None
    assert alpha.shape == (2, 1, 16, 16) and torch.allclose(out, alpha * x)
    assert torch.allclose(gate.last_alpha, alpha) and 0 <= alpha.min() and alpha.max() <= 1


def test_attention_gates_option():
    torch.manual_seed(0)
    plain = UNet2D(base_channels=8, depth=3, norm="group")
    gated = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    # tắt gate thì state_dict giữ nguyên như trước -> checkpoint cũ vẫn nạp được
    assert all(not k.startswith("gates") for k in plain.state_dict())
    assert sum(p.numel() for p in gated.parameters()) > sum(p.numel() for p in plain.parameters())
    out = gated(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)
    out.mean().backward()
    assert all(g.psi.weight.grad is not None for g in gated.gates)
    assert [tuple(g.last_alpha.shape[-2:]) for g in gated.gates] == [(8, 8), (16, 16), (32, 32)]


def test_gn_ag_config():
    cfg = load_config("configs/base.yaml", "configs/exp/unet2d_gn_ag.yaml")
    assert cfg["model"]["norm"] == "group" and cfg["model"]["attention_gates"] is True
    assert load_config("configs/base.yaml")["model"]["attention_gates"] is False
    n = sum(p.numel() for p in build_model(cfg["model"]).parameters())
    assert 31e6 < n < 32e6


def test_bottleneck_attention_matches_manual_mhsa():
    """h = x + Proj(softmax(QK^T / sqrt(d)) V), Q/K/V từ GN(x), mỗi head d = 64 kênh."""
    from src.models.unet2d import SelfAttention2d
    torch.manual_seed(0)
    attn = SelfAttention2d(128, 64, "group").eval()
    x = torch.randn(2, 128, 4, 4)
    assert torch.equal(attn(x), x)  # Proj khởi tạo 0 -> hàm đồng nhất
    torch.nn.init.normal_(attn.proj.weight, std=0.05)
    q, k, v = attn.qkv(attn.norm(x)).reshape(2, 3, 128, 16).unbind(1)  # [B, C, N]
    heads = []
    for hd in range(2):
        sl = slice(64 * hd, 64 * (hd + 1))
        w = torch.softmax(q[:, sl].transpose(1, 2) @ k[:, sl] / 8.0, dim=-1)  # [B, N, N]
        heads.append((w @ v[:, sl].transpose(1, 2)).transpose(1, 2))           # [B, 64, N]
    ref = x + attn.proj(torch.cat(heads, 1).reshape(2, 128, 4, 4))
    assert torch.allclose(attn(x), ref, atol=1e-5)


def test_bottleneck_attention_option():
    plain = UNet2D(base_channels=8, depth=2, norm="group")
    model = UNet2D(base_channels=8, depth=2, norm="group", bottleneck_attention=True, attention_head_channels=8)
    assert all(not k.startswith("bottom_attn") for k in plain.state_dict())
    assert model.bottom_attn.heads == 4  # 32 kênh bottleneck / 8
    out = model(torch.randn(2, 3, 32, 32))
    out.mean().backward()
    assert out.shape == (2, 1, 32, 32) and model.bottom_attn.proj.weight.grad.abs().sum() > 0


def test_gn_ag_mha_config():
    cfg = load_config("configs/base.yaml", "configs/exp/unet2d_gn_ag_mha.yaml")
    m = cfg["model"]
    assert m["norm"] == "group" and m["attention_gates"] and m["bottleneck_attention"]
    model = build_model(m)
    assert model.bottom_attn.heads == 16
    assert 35e6 < sum(p.numel() for p in model.parameters()) < 36e6


def test_resblock_formula():
    """y = ReLU(GN(Conv(ReLU(GN(Conv(x))))) + shortcut(x)); shortcut = x khi cùng số kênh."""
    from src.models.unet2d import ResBlock
    torch.manual_seed(0)
    same, diff = ResBlock(16, 16, "group"), ResBlock(8, 16, "group")
    assert isinstance(same.shortcut, torch.nn.Identity) and isinstance(diff.shortcut[0], torch.nn.Conv2d)
    x = torch.randn(2, 16, 8, 8)
    assert torch.allclose(same(x), torch.relu(same.body(x) + x))
    x8 = torch.randn(2, 8, 8, 8)
    assert torch.allclose(diff(x8), torch.relu(diff.body(x8) + diff.shortcut(x8)))


def test_res_block_option():
    conv = UNet2D(base_channels=8, depth=2, norm="group")
    res = UNet2D(base_channels=8, depth=2, norm="group", block="res", attention_gates=True)
    # cùng số conv 3x3, chỉ thêm shortcut
    n3 = lambda m: sum(1 for x in m.modules() if isinstance(x, torch.nn.Conv2d) and x.kernel_size == (3, 3))
    assert n3(conv) == n3(res)
    out = res(torch.randn(2, 3, 32, 32))
    out.mean().backward()
    assert out.shape == (2, 1, 32, 32) and res.down[0].body[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        UNet2D(block="dense")


def test_gn_ag_res_config():
    cfg = load_config("configs/base.yaml", "configs/exp/unet2d_gn_ag_res.yaml")
    m = cfg["model"]
    assert m["block"] == "res" and m["norm"] == "group" and m["attention_gates"] and not m["bottleneck_attention"]
    assert load_config("configs/base.yaml")["model"]["block"] == "conv"


def test_structure_guided_gate():
    torch.manual_seed(0)
    plain = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    sg = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, structure_guided=True)
    extra = sum(p.numel() for p in sg.parameters()) - sum(p.numel() for p in plain.parameters())
    # mỗi gate: W_p (C*3 + 3) + W_s (3*C/2) + GN (2*C/2); đầu P0: 8*3 + 3
    assert extra == sum(c * 3 + 3 + 3 * c // 2 + c for c in (8, 16, 32)) + 8 * 3 + 3
    x = torch.randn(2, 3, 32, 32)
    out = sg(x)
    assert out.shape == (2, 1, 32, 32)
    out2, structs = sg(x, return_struct=True)
    assert torch.allclose(out, out2)
    assert [(lv, tuple(lg.shape)) for lv, lg in structs] == [
        (2, (2, 3, 8, 8)), (1, (2, 3, 16, 16)), (0, (2, 3, 32, 32)), (0, (2, 3, 32, 32))]
    with pytest.raises(ValueError):
        UNet2D(attention_gates=False, structure_guided=True)
    with pytest.raises(AssertionError):
        plain(x, return_struct=True)


def test_structure_guided_gate_formula():
    from src.models.unet2d import StructureGuidedGate
    torch.manual_seed(0)
    gate = StructureGuidedGate(64, "group")
    x, g = torch.randn(2, 64, 16, 16), torch.randn(2, 64, 16, 16)
    out = gate(x, g)
    p = torch.softmax(gate.w_p(g), dim=1)
    alpha = torch.sigmoid(gate.psi(torch.relu(gate.w_x(x) + gate.w_g(g) + gate.w_s(p))))
    assert gate.w_s[0].in_channels == 3 and gate.w_s[0].out_channels == 32
    assert torch.allclose(out, alpha * x, atol=1e-6) and torch.allclose(gate.last_logits, gate.w_p(g))


def test_mixture_head():
    from src.data.dataset import normalize_ct
    torch.manual_seed(0)
    sg = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, structure_guided=True)
    mix = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, structure_guided=True, mixture_head=True)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(mix) - n(sg) == 2 * (8 + 1)  # thêm 2 kênh đầu ra của Conv1x1 cuối
    expect = torch.from_numpy(normalize_ct(np.array([-1000.0, 40.0, 700.0])))
    assert torch.allclose(mix.out.bias.detach(), expect, atol=1e-6)
    x = torch.randn(2, 3, 32, 32)
    out, structs = mix(x, return_struct=True)
    p0 = torch.softmax(structs[-1][1], dim=1)
    assert out.shape == (2, 1, 32, 32) and torch.allclose(out, (p0 * mix.out(_last_feature(mix, x))).sum(1, keepdim=True), atol=1e-5)
    assert torch.allclose(mix(x), out)
    out.mean().backward()
    assert mix.struct_head.weight.grad.abs().sum() > 0  # L1 chảy vào P0
    with pytest.raises(ValueError):
        UNet2D(attention_gates=True, mixture_head=True)


def _last_feature(model, x):
    """Đặc trưng decoder cuối (đầu vào của model.out)."""
    feats = {}
    h = model.out.register_forward_hook(lambda m, i, o: feats.update(x=i[0]))
    model(x)
    h.remove()
    return feats["x"]


def test_tissue_film_groupnorm():
    from src.models.unet2d import TissueFiLMGroupNorm
    torch.manual_seed(0)
    film, gn = TissueFiLMGroupNorm(64), torch.nn.GroupNorm(32, 64)
    x, p = torch.randn(2, 64, 8, 8), torch.softmax(torch.randn(2, 3, 8, 8), dim=1)
    assert torch.allclose(film(x, p), gn(x), atol=1e-5)  # lúc khởi tạo = GN thường
    with torch.no_grad():
        film.gamma.copy_(torch.tensor([1.0, 2.0, 3.0])[:, None].expand(3, 64))
        film.beta.copy_(torch.tensor([0.0, -1.0, 1.0])[:, None].expand(3, 64))
    onehot = torch.zeros(1, 3, 8, 8); onehot[:, 2] = 1  # toàn xương
    assert torch.allclose(film(x[:1], onehot), 3 * gn(x[:1]) + 1, atol=1e-5)


def test_tissue_film_unet():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    film = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, tissue_film=True)
    n = lambda m: sum(p.numel() for p in m.parameters())
    # mỗi tầng: Conv1x1 C->3 + 2 lớp GN có 3 cặp gamma/beta thay cho 1 cặp
    assert n(film) - n(ag) == sum(3 * c + 3 + 2 * (2 * 3 * c - 2 * c) for c in (8, 16, 32))
    x = torch.randn(2, 3, 32, 32)
    out, structs = film(x, return_struct=True)
    assert out.shape == (2, 1, 32, 32) and torch.allclose(film(x), out)
    assert [(lv, tuple(lg.shape)) for lv, lg in structs] == [(2, (2, 3, 8, 8)), (1, (2, 3, 16, 16)), (0, (2, 3, 32, 32))]
    out.mean().backward()
    assert all(m.weight.grad.abs().sum() > 0 for m in film.struct_pred)  # L1 chảy vào P qua FiLM
    for bad in (dict(norm="batch"), dict(norm="group", block="res"), dict(norm="group", attention_gates=True, structure_guided=True)):
        with pytest.raises(ValueError):
            UNet2D(tissue_film=True, **bad)


def test_multiscale_input():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    ms = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, multiscale_input=True,
                multiscale_branch_channels=4, multiscale_channels=8)
    # Proj khởi tạo 0: cùng trọng số phần chung thì đầu ra giống hệt model không bật
    missing = ms.load_state_dict(ag.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith(("ms_extract", "ms_proj")) for k in missing)
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(ms(x), ag(x), atol=1e-6)
    assert [p.out_channels for p in ms.ms_proj] == [8, 16, 32]
    assert [b[0].dilation for b in ms.ms_extract.branches] == [(1, 1), (2, 2), (4, 4), (8, 8)]
    out = ms(x)
    out.mean().backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in ms.ms_proj)


def test_region_film():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    rf = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, region_film=True)
    # gamma = 1, beta = 0 lúc khởi tạo: cùng conv thì đầu ra giống GN thường, với cả 2 vùng
    sd = {k: v for k, v in ag.state_dict().items() if k in rf.state_dict()}
    rf.load_state_dict(sd, strict=False)
    x = torch.randn(2, 3, 32, 32)
    for region in (0, 1, torch.tensor([0, 1])):
        assert torch.allclose(rf(x, region=region), ag(x), atol=1e-5)
    norms = [m for m in rf.modules() if isinstance(m, RegionFiLMGroupNorm)]
    assert len(norms) == 2 * (3 + 1 + 3)  # 2 GN mỗi khối conv: encoder, bottleneck, decoder
    assert all(isinstance(g.w_x[1], torch.nn.GroupNorm) for g in rf.gates)  # gate giữ GN thường
    # đổi gamma của vùng chậu: mẫu não không đổi, mẫu chậu đổi
    with torch.no_grad():
        for m in norms:
            m.gamma[1].mul_(1.5)
    out = rf(x, region=torch.tensor([0, 1]))
    assert torch.allclose(out[0], ag(x)[0], atol=1e-5) and not torch.allclose(out[1], ag(x)[1], atol=1e-3)
    out.mean().backward()
    assert all(m.gamma.grad[0].abs().sum() > 0 and m.gamma.grad[1].abs().sum() > 0 for m in norms)
    with pytest.raises(AssertionError):
        rf(x)
    for bad in (dict(norm="batch"), dict(norm="group", tissue_film=True)):
        with pytest.raises(ValueError):
            UNet2D(region_film=True, **bad)


def test_region_adagn():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    ra = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True, region_adagn=True, region_emb_channels=16)
    # Linear chiếu (scale, shift) khởi tạo 0: cùng trọng số phần chung thì đầu ra giống hệt GN + AG
    missing = ra.load_state_dict(ag.state_dict(), strict=False).missing_keys
    # GN thứ 2 nằm trong AdaGroupNorm (.norm.) nên không nhận trọng số từ GN + AG; GN khởi tạo 1 / 0 nên vẫn trùng
    assert missing and all(k.startswith("region_emb") or ".proj." in k or ".norm." in k for k in missing)
    x = torch.randn(2, 3, 32, 32)
    for region in (0, 1, torch.tensor([0, 1])):
        assert torch.allclose(ra(x, region=region), ag(x), atol=1e-5)
    norms = [m for m in ra.modules() if isinstance(m, AdaGroupNorm)]
    assert len(norms) == 3 + 1 + 3  # GN thứ 2 của mỗi khối conv
    assert ra.needs_region and not ag.needs_region
    out = ra(x, region=torch.tensor([0, 1]))
    out.mean().backward()
    assert all(m.proj[1].weight.grad.abs().sum() > 0 for m in norms)
    # sau khi proj khác 0 thì 2 vùng cho đầu ra khác nhau
    with torch.no_grad():
        for m in norms:
            m.proj[1].weight.normal_(0, 0.1)
    assert not torch.allclose(ra(x[:1], region=0), ra(x[:1], region=1), atol=1e-4)
    with pytest.raises(AssertionError):
        ra(x)
    for bad in (dict(norm="batch"), dict(norm="group", block="res"), dict(norm="group", region_film=True)):
        with pytest.raises(ValueError):
            UNet2D(region_adagn=True, **bad)


def test_multiview_input():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    mv = UNet2D(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
                multiview_branch_channels=4, multiview_channels=8)
    # Proj khởi tạo 0: cùng trọng số phần chung thì đầu ra giống UNet chỉ nhận 3 lát giữa
    missing = mv.load_state_dict(ag.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith(("mv_extract", "mv_proj")) for k in missing)
    x = torch.randn(2, 9, 32, 32)
    assert torch.allclose(mv(x), ag(x[:, 3:6]), atol=1e-6)
    ext = mv.mv_extract
    assert [b[0].kernel_size for b in ext.branches.values()] == [(1, 3, 3), (3, 1, 3), (3, 3, 1)]
    assert ext(x).shape == (2, 8, 32, 32)
    # nhánh nhìn được lát ngoài 3 lát giữa: đổi lát 0 thì F đổi
    x2 = x.clone()
    x2[:, 0] += 1
    assert not torch.allclose(ext(x), ext(x2))
    out = mv(x)
    out.mean().backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in mv.mv_proj)
    for bad in (dict(multiscale_input=True), dict(main_in_channels=2), dict(main_in_channels=11), dict(in_channels=8)):
        kw = dict(in_channels=9, norm="group", multiview_input=True) | bad
        with pytest.raises(ValueError):
            UNet2D(**kw)


@pytest.mark.parametrize("planes", [["axial"], ["coronal", "sagittal"], ["axial", "sagittal"], ["axial", "coronal"]])
def test_multiview_planes(planes):
    torch.manual_seed(0)
    kw = dict(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
              multiview_branch_channels=4, multiview_channels=8)
    full, part = UNet2D(**kw), UNet2D(**kw, multiview_planes=planes)
    assert list(part.mv_extract.branches) == planes
    assert sum(p.numel() for p in part.parameters()) < sum(p.numel() for p in full.parameters())
    out = part(torch.randn(2, 9, 32, 32))
    assert out.shape == (2, 1, 32, 32) and torch.isfinite(out).all()


@pytest.mark.parametrize("planes", [[], ["axial", "axial"], ["oblique"]])
def test_multiview_planes_invalid(planes):
    with pytest.raises(ValueError):
        UNet2D(in_channels=9, norm="group", multiview_input=True, multiview_planes=planes)


def test_multiview_default_planes_keep_state_dict():
    kw = dict(in_channels=9, base_channels=8, depth=3, norm="group", multiview_input=True)
    a, b = UNet2D(**kw), UNet2D(**kw, multiview_planes=["axial", "coronal", "sagittal"])
    assert list(a.state_dict()) == list(b.state_dict())


def test_multiview_attention_fusion():
    kw = dict(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
              multiview_branch_channels=4, multiview_channels=8)
    torch.manual_seed(0)
    plain = UNet2D(**kw)
    torch.manual_seed(0)
    att = UNet2D(**kw, multiview_fusion="attention")
    # cùng seed: mọi trọng số chung giống hệt, attention chỉ thêm tham số
    sd = att.state_dict()
    assert all(torch.equal(v, sd[k]) for k, v in plain.state_dict().items())
    extra = sum(p.numel() for p in att.parameters()) - sum(p.numel() for p in plain.parameters())
    assert extra == (12 * 4 + 4) + (4 * 3 + 3)
    # mv_proj khởi tạo 0 nên phải xáo nó mới thấy nhánh; khi đó 2 model vẫn cho cùng đầu ra (w đều = 1/3)
    x = torch.randn(2, 9, 32, 32)
    for m in (plain, att):
        for i, proj in enumerate(m.mv_proj):
            torch.manual_seed(i)
            nn_init = torch.randn_like(proj.weight) * 0.1
            proj.weight.data.copy_(nn_init)
        m.eval()
    with torch.no_grad():
        assert torch.allclose(plain(x), att(x), atol=1e-5)
    w = att.mv_extract.view_weights
    assert w.shape == (2, 3, 9, 32, 32) and torch.allclose(w, torch.full_like(w, 1 / 3))
    # attention nhận gradient và làm đổi đầu ra khi trọng số lệch khỏi đều
    att.train()
    att(x).mean().backward()
    assert att.mv_extract.attn[-1].weight.grad.abs().sum() > 0
    att.eval()
    att.mv_extract.attn[-1].bias.data = torch.tensor([2.0, 0.0, -2.0])
    with torch.no_grad():
        assert not torch.allclose(plain(x), att(x), atol=1e-5)
        assert torch.allclose(att.mv_extract.view_weights.sum(1), torch.ones(2, 9, 32, 32))


def test_multiview_fusion_invalid():
    with pytest.raises(ValueError):
        UNet2D(in_channels=9, norm="group", multiview_input=True, multiview_fusion="sum")


def test_multiview_pyramid():
    torch.manual_seed(0)
    ag = UNet2D(base_channels=8, depth=3, norm="group", attention_gates=True)
    kw = dict(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
              multiview_branch_channels=4, multiview_channels=8)
    pyr = UNet2D(**kw, multiview_pyramid=True)
    # Proj khởi tạo 0: cùng trọng số phần chung thì đầu ra giống UNet chỉ nhận 3 lát giữa
    missing = pyr.load_state_dict(ag.state_dict(), strict=False).missing_keys
    assert missing and all(k.startswith(("mv_extract", "mv_proj")) for k in missing)
    x = torch.randn(2, 9, 32, 32)
    assert torch.allclose(pyr(x), ag(x[:, 3:6]), atol=1e-6)
    ext = pyr.mv_extract
    feats = ext(x)
    assert ext.branch_channels == [4, 8, 16, 32] and ext.out_channels == [8, 16, 32]
    assert [tuple(f.shape) for f in feats] == [(2, 8, 16, 16), (2, 16, 8, 8), (2, 32, 4, 4)]
    assert [b[0].kernel_size for b in ext.stages[2].values()] == [(1, 3, 3), (3, 1, 3), (3, 3, 1)]
    # tầng sâu nhìn được lát ngoài 3 lát giữa
    x2 = x.clone()
    x2[:, 0] += 1
    assert not torch.allclose(ext(x)[-1], ext(x2)[-1])
    pyr(x).mean().backward()
    assert all(p.weight.grad.abs().sum() > 0 for p in pyr.mv_proj)
    # giới hạn kênh, chọn mặt cắt
    small = UNet2D(**kw, multiview_pyramid=True, multiview_planes=["axial"]).mv_extract
    assert list(small.stages[0]) == ["axial"]
    capped = MultiViewPyramid(9, 16, 64, 4, max_branch=32, max_out=128)
    assert capped.branch_channels == [16, 32, 32, 32, 32] and capped.out_channels == [64, 128, 128, 128]
    for bad in (dict(multiview_input=False, in_channels=3), dict(multiview_fusion="attention")):
        with pytest.raises(ValueError):
            UNet2D(**(kw | dict(multiview_pyramid=True) | bad))


def test_mednext_blocks():
    from src.models.unet2d import MedNeXtBlock, MedNeXtDown, MedNeXtStage, MedNeXtUp
    torch.manual_seed(0)
    blk = MedNeXtBlock(16, "group", kernel=7, expansion=4)
    x = torch.randn(2, 16, 16, 16)
    assert torch.allclose(blk(x), x + blk.body(x))
    assert blk.body[0].groups == 16 and blk.body[0].kernel_size == (7, 7) and blk.body[2].out_channels == 64
    stage = MedNeXtStage(8, 16, "group", kernel=5, expansion=2, n_blocks=3)
    assert stage(torch.randn(2, 8, 16, 16)).shape == (2, 16, 16, 16) and len(stage.blocks) == 3
    assert isinstance(MedNeXtStage(16, 16, "group").stem, torch.nn.Identity)
    assert MedNeXtDown(16, 16, "group")(x).shape == (2, 16, 8, 8)
    assert MedNeXtUp(32, 16, "group")(torch.randn(2, 32, 8, 8)).shape == (2, 16, 16, 16)
    # checkpoint cho cùng kết quả và gradient
    a = MedNeXtStage(16, 16, "group")
    b = MedNeXtStage(16, 16, "group", checkpoint=True)
    b.load_state_dict(a.state_dict())
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    a(xa).square().mean().backward()
    b(xb).square().mean().backward()
    assert torch.allclose(xa.grad, xb.grad, atol=1e-6)


def test_mednext_unet():
    torch.manual_seed(0)
    model = UNet2D(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
                   multiview_pyramid=True, block="mednext", mednext_expansion=(2, 4, 4, 2))
    out = model(torch.randn(2, 9, 32, 32))
    assert out.shape == (2, 1, 32, 32) and torch.isfinite(out).all()
    out.mean().backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if not n.startswith("mv_extract"))
    with pytest.raises(ValueError):
        UNet2D(base_channels=8, depth=3, block="mednext", mednext_expansion=(2, 4))
    # config cũ: pool là MaxPool không tham số, state_dict không đổi
    assert all(not k.startswith("pool") for k in UNet2D(base_channels=8, depth=3).state_dict())


def test_gn_ag_mvp_mednext_config():
    cfg = load_config("configs/base.yaml", "configs/exp/unet2d_gn_ag_mvp_mednext.yaml")["model"]
    model = build_model(cfg)
    n = sum(p.numel() for p in model.parameters())
    assert cfg["block"] == "mednext" and 32e6 <= n <= 35e6, f"{n / 1e6:.2f}M"


def test_multiview_pyramid_ablations():
    kw = dict(in_channels=9, base_channels=8, depth=3, norm="group", attention_gates=True, multiview_input=True,
              multiview_branch_channels=4, multiview_channels=8, multiview_pyramid=True)
    torch.manual_seed(0)
    ref = UNet2D(**kw)
    x = torch.randn(2, 9, 32, 32)
    # full3d: 1 nhánh 3x3x3, số tham số conv của nhánh bằng 3 nhánh dẹt
    full = UNet2D(**kw, multiview_kernel="full3d")
    assert list(full.mv_extract.stages[1]) == ["full3d"]
    assert full.mv_extract.stages[1]["full3d"][0].kernel_size == (3, 3, 3)
    n = lambda st: sum(m.weight.numel() for b in st.values() for m in b if isinstance(m, torch.nn.Conv3d))
    assert n(full.mv_extract.stages[2]) == n(ref.mv_extract.stages[2])
    assert full(x).shape == (2, 1, 32, 32)
    # mean: không còn conv (K,1,1), F_s là trung bình theo z
    mean = UNet2D(**kw, multiview_zpool="mean")
    assert not any(isinstance(m, torch.nn.Conv3d) and m.kernel_size[0] == 9 for m in mean.mv_extract.modules())
    assert [tuple(f.shape) for f in mean.mv_extract(x)] == [(2, 8, 16, 16), (2, 16, 8, 8), (2, 32, 4, 4)]
    # bottleneck: chỉ tầng cuối, encoder 1..depth-1 không nhận
    bn = UNet2D(**kw, multiview_inject="bottleneck")
    feats = bn.mv_extract(x)
    assert feats[0] is None and feats[1] is None and feats[2].shape == (2, 32, 4, 4)
    assert [type(p).__name__ for p in bn.mv_proj] == ["Identity", "Identity", "Conv2d"]
    bn(x).mean().backward()
    assert bn.mv_proj[2].weight.grad.abs().sum() > 0
    # mặc định giữ nguyên state_dict của TPP
    assert set(UNet2D(**kw, multiview_kernel="planar", multiview_zpool="conv", multiview_inject="all")
               .state_dict()) == set(ref.state_dict())
    for bad in (dict(multiview_kernel="x"), dict(multiview_zpool="max"), dict(multiview_inject="skip"),
                dict(multiview_kernel="full3d", multiview_planes=["axial"]),
                dict(multiview_pyramid=False, multiview_inject="bottleneck")):
        with pytest.raises(ValueError):
            UNet2D(**(kw | bad))
