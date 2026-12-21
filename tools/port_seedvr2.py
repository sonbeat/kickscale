# SeedVR2-3B -> ONNX cho kickscale: VAE 1 khung (conv 2D), DiT fp16, hằng t=1000 gộp sẵn.
# python port_seedvr2.py dl | vae | dit | up  (CPU 64 GB RAM đủ; thử nhanh: test; Windows: PYTHONUTF8=1)
import json, math, os, sys, time, types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.abspath(os.environ.get("SEEDVR_SRC", os.path.join(HERE, "SeedVR")))
CK = os.path.abspath(os.environ.get("SEEDVR_CKPT", os.path.join(HERE, "ckpt")))
OUT = os.path.abspath(os.environ.get("SEEDVR_OUT", os.path.join(HERE, "out")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SCALE, TXT, HD = 0.9152, 58, 128


def shims():
    import huggingface_hub as hh
    if not hasattr(hh, "cached_download"):
        hh.cached_download = hh.hf_hub_download
    fa = types.ModuleType("flash_attn")

    def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, *a, **kw):
        out = torch.empty_like(q)
        cs = cu_seqlens_q.tolist()
        for s, e in zip(cs[:-1], cs[1:]):
            out[s:e] = F.scaled_dot_product_attention(q[s:e].transpose(0, 1), k[s:e].transpose(0, 1), v[s:e].transpose(0, 1)).transpose(0, 1)
        return out

    fa.flash_attn_varlen_func = varlen
    # gốc ép q,k,v bf16 cho flash-attn; giữ fp32 để đo đúng sai số port
    torch.Tensor.bfloat16 = lambda self, *a, **k: self
    apex, an = types.ModuleType("apex"), types.ModuleType("apex.normalization")

    class FusedRMSNorm(nn.RMSNorm):
        def __init__(self, normalized_shape, elementwise_affine=True, eps=1e-5):
            super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

        def forward(self, x):
            return super().forward(x.float()).to(x.dtype)

    class FusedLayerNorm(nn.LayerNorm):
        def __init__(self, normalized_shape, elementwise_affine=True, eps=1e-5):
            super().__init__(normalized_shape, eps=eps, elementwise_affine=elementwise_affine)

    an.FusedRMSNorm, an.FusedLayerNorm, apex.normalization = FusedRMSNorm, FusedLayerNorm, an
    sys.modules.update({"flash_attn": fa, "apex": apex, "apex.normalization": an})
    sys.path.insert(0, SRC)
    os.chdir(SRC)


def config():
    from common.config import load_config
    return load_config(os.path.join(SRC, "configs_3b", "main.yaml"))


def build_vae(load=True):
    from common.config import create_object
    vae = create_object(config().vae.model)
    if load:
        vae.load_state_dict(torch.load(os.path.join(CK, "ema_vae.pth"), map_location="cpu", mmap=True, weights_only=True))
    return vae.eval().requires_grad_(False).float()


def build_dit(load=True, over=None):
    from common.config import create_object
    from omegaconf import OmegaConf
    c = config().dit.model
    if over:
        c = OmegaConf.merge(c, over)
    if not load:
        return create_object(c).eval().requires_grad_(False)
    from common.distributed.meta_init_utils import meta_non_persistent_buffer_init_fn
    with torch.device("meta"):
        dit = create_object(c)
    dit.load_state_dict(torch.load(os.path.join(CK, "seedvr2_ema_3b.pth"), map_location="cpu", mmap=True, weights_only=True), strict=True, assign=True)
    return meta_non_persistent_buffer_init_fn(dit).eval().requires_grad_(False).float()


# ---------------- VAE ----------------

class Conv2dT1(nn.Module):
    """Conv3d nhân quả trên 1 khung: khung đầu được nhân bản nên = conv2d với nhân cộng theo thời gian."""

    def __init__(self, m):
        super().__init__()
        assert m.padding_mode == "zeros"
        self.c = nn.Conv2d(m.in_channels, m.out_channels, m.kernel_size[1:], m.stride[1:], m.padding[1:], m.dilation[1:], m.groups, m.bias is not None)
        self.c.weight.data = m.weight.data.sum(2)
        if m.bias is not None:
            self.c.bias.data = m.bias.data

    def forward(self, x, *a, **k):
        return self.c(x[:, :, 0]).unsqueeze(2)


def to2d(mod):
    for m in list(mod.modules()):
        for n, c in list(m.named_children()):
            if isinstance(c, nn.Conv3d):
                setattr(m, n, Conv2dT1(c))
    return mod


class Enc(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, x):
        return self.vae._encode(x.unsqueeze(2)).squeeze(2)


class Dec(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, z):
        return self.vae._decode(z.unsqueeze(2)).squeeze(2)


def export(model, args, path, inputs, outputs, axes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(model, args, path, input_names=inputs, output_names=outputs, dynamic_axes=axes, opset_version=17, do_constant_folding=True, dynamo=False)


def ort(path, feeds):
    import onnxruntime as rt
    prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in rt.get_available_providers()] + ["CPUExecutionProvider"]
    s = rt.InferenceSession(path, providers=prov)
    return s.run(None, {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in feeds.items()})[0]


def psnr(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    mse = ((a.clip(-1, 1) - b.clip(-1, 1)) ** 2).mean() / 4
    return float(10 * math.log10(1 / max(mse, 1e-20)))


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def image(h, w, kind="photo"):
    if kind != "photo":
        return torch.full((1, 3, h, w), 1.0 if kind == "white" else -1.0)
    from PIL import Image
    p = os.path.join(CK, "test.png")
    if not os.path.exists(p):
        os.makedirs(CK, exist_ok=True)
        import urllib.request
        urllib.request.urlretrieve("https://huggingface.co/ByteDance-Seed/SeedVR2-3B/resolve/main/assets/teaser.png", p)
    im = Image.open(p).convert("RGB").resize((w, h), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1).permute(2, 0, 1)[None]


def log(**kv):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "metrics.json")
    d = json.load(open(p)) if os.path.exists(p) else {}
    d.update(kv)
    json.dump(d, open(p, "w"), indent=1)
    print(json.dumps(kv), flush=True)


def step_vae(load=True, sizes=((512, 512), (384, 640))):
    vae = build_vae(load).to(DEV)
    enc, dec = Enc(vae), Dec(vae)
    x = image(*sizes[0]).to(DEV)
    with torch.no_grad():
        h_ref = enc(x)
        y_ref = dec(h_ref[:, :16])
    to2d(vae)
    with torch.no_grad():
        h2 = enc(x)
        y2 = dec(h_ref[:, :16])
    log(vae_2d_moments_rel=rel(h2.cpu(), h_ref.cpu()), vae_2d_psnr=psnr(y2.cpu(), y_ref.cpu()))
    # ponytail: VAE để fp32 (~350 MB), fp16 khi cần nhanh hơn
    export(enc, (x,), os.path.join(OUT, "vae_enc.onnx"), ["x"], ["moments"], {"x": {2: "H", 3: "W"}, "moments": {2: "h", 3: "w"}})
    export(dec, (h_ref[:, :16],), os.path.join(OUT, "vae_dec.onnx"), ["z"], ["y"], {"z": {2: "h", 3: "w"}, "y": {2: "H", 3: "W"}})
    for (hh, ww) in sizes:
        for kind in ("photo", "white", "black"):
            xi = image(hh, ww, kind).to(DEV)
            with torch.no_grad():
                mt = enc(xi)
                yt = dec(mt[:, :16])
            m16 = ort(os.path.join(OUT, "vae_enc.onnx"), {"x": xi})
            y16 = ort(os.path.join(OUT, "vae_dec.onnx"), {"z": mt[:, :16]})
            log(**{f"vae_onnx_{hh}x{ww}_{kind}": {"moments_rel": rel(m16, mt.cpu()), "psnr": psnr(y16, yt.cpu()), "finite": bool(np.isfinite(y16).all() and np.isfinite(m16).all())}})


# ---------------- DiT ----------------

def rms(x, w=None, eps=1e-5):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope(x, c, s):
    r = x[..., :126].unflatten(-1, (63, 2))
    a, b = r[..., 0], r[..., 1]
    return torch.cat([torch.stack([a * c - b * s, b * c + a * s], -1).flatten(-2), x[..., 126:]], -1)


def freqs():
    return 1.0 / 10000 ** (np.arange(0, 42, 2) / 42)


def ada_in(a, layer, emb, dim):
    z = a(torch.zeros(1, dim), emb=emb, layer=layer, mode="in")
    o = a(torch.ones(1, dim), emb=emb, layer=layer, mode="in")
    return (o - z)[0].float(), z[0].float()


def ada_gate(a, layer, emb, dim):
    return a(torch.ones(1, dim), emb=emb, layer=layer, mode="out")[0]


def pick(m):
    return (m.all, m.all) if m.shared_weights else (m.vid, m.txt)


class Lin:
    def __init__(self, dt):
        self.dt, self.seen = dt, {}

    def __call__(self, m):
        if m is None:
            return None
        if id(m) not in self.seen:
            with torch.device("meta"):
                l = nn.Linear(m.in_features, m.out_features, m.bias is not None)
            l.weight = nn.Parameter(m.weight.detach().to(self.dt), requires_grad=False)
            if m.bias is not None:
                l.bias = nn.Parameter(m.bias.detach().to(self.dt), requires_grad=False)
            self.seen[id(m)] = l
        return self.seen[id(m)]


class MLP(nn.Module):
    # ponytail: chia 4 khúc theo chiều ẩn để đỉnh VRAM thấp hơn ở 4K
    def __init__(self, m, dt, n=4):
        super().__init__()
        g, u, o = m.proj_in_gate.weight, m.proj_in.weight, m.proj_out.weight
        k = g.shape[0] // n
        p = lambda w: nn.Parameter(w.detach().to(dt).contiguous(), requires_grad=False)
        self.g = nn.ParameterList([p(g[i * k:(i + 1) * k]) for i in range(n)])
        self.u = nn.ParameterList([p(u[i * k:(i + 1) * k]) for i in range(n)])
        self.o = nn.ParameterList([p(o[:, i * k:(i + 1) * k]) for i in range(n)])

    def forward(self, x):
        y = None
        for g, u, o in zip(self.g, self.u, self.o):
            r = F.linear(F.silu(F.linear(x, g)) * F.linear(x, u), o)
            y = r if y is None else y + r
        return y


class Blk(nn.Module):
    def __init__(self, b, emb, last, dt, lin, mlps):
        super().__init__()
        a = b.attn
        self.last, self.dt = last, dt
        self.qkv_v, self.qkv_t = map(lin, pick(a.proj_qkv))
        self.out_v, self.out_t = map(lin, pick(a.proj_out))
        self.h = a.proj_qkv.all.out_features // 3 // HD if a.proj_qkv.shared_weights else a.proj_qkv.vid.out_features // 3 // HD
        dim = self.h * HD
        nq, nk = pick(a.norm_q), pick(a.norm_k)
        self.register_buffer("nq_v", nq[0].weight.float())
        self.register_buffer("nq_t", nq[1].weight.float())
        self.register_buffer("nk_v", nk[0].weight.float())
        self.register_buffer("nk_t", nk[1].weight.float())
        av, at = pick(b.ada)
        for k, v in {
            "av": ada_in(av, "attn", emb, dim), "mv": ada_in(av, "mlp", emb, dim),
            "gv": (ada_gate(av, "attn", emb, dim),), "mgv": (ada_gate(av, "mlp", emb, dim),),
            **({} if last else {"at": ada_in(at, "attn", emb, dim), "mt": ada_in(at, "mlp", emb, dim),
                                "gt": (ada_gate(at, "attn", emb, dim),), "mgt": (ada_gate(at, "mlp", emb, dim),)}),
        }.items():
            for i, t in enumerate(v):
                self.register_buffer(f"{k}{i}", t.float() if len(v) == 2 else t.to(dt))
        mv, mt = pick(b.mlp)
        for m in (mv, mt):
            if m is not None and id(m) not in mlps:
                mlps[id(m)] = MLP(m, dt)
        self.mlp_v = mlps[id(mv)]
        self.mlp_t = None if last else mlps[id(mt)]
        self.chunks = [(i, min(i + 5, self.h)) for i in range(0, self.h, 5)]
        f = torch.tensor(freqs(), dtype=torch.float32)
        ang = (torch.arange(TXT, dtype=torch.float32)[:, None] * f).repeat(1, 3)[:, None, :]
        self.register_buffer("tc", ang.cos().to(dt))
        self.register_buffer("ts", ang.sin().to(dt))

    def attn(self, xa, ta, idx, bias, inv, c, s):
        nw = idx.shape[0]
        q, k, v = self.qkv_v(xa).unflatten(-1, (3, self.h, HD)).unbind(1)
        tq, tk, tv = self.qkv_t(ta).unflatten(-1, (3, self.h, HD)).unbind(1)
        sc = HD ** -0.5
        q = rope(rms(q, self.nq_v).to(self.dt)[idx], c, s) * sc
        k = rope(rms(k, self.nk_v).to(self.dt)[idx], c, s)
        v = v[idx]
        tq = rope(rms(tq, self.nq_t).to(self.dt), self.tc, self.ts) * sc
        tk = rope(rms(tk, self.nk_t).to(self.dt), self.tc, self.ts)
        ex = lambda a, b: torch.cat([a, b.unsqueeze(0).expand(nw, -1, -1, -1)], 1).transpose(1, 2)
        Q, K, V = ex(q, tq), ex(k, tk), ex(v, tv)
        o = torch.cat([torch.softmax(Q[:, i:j] @ K[:, i:j].transpose(-1, -2) + bias, -1) @ V[:, i:j] for i, j in self.chunks], 1)
        o = o.transpose(1, 2).flatten(2)
        return self.out_v(o[:, :-TXT].flatten(0, 1)[inv]), self.out_t(o[:, -TXT:].mean(0))

    def forward(self, x, t, W):
        idx, bias, inv, c, s = W
        xa = (rms(x) * self.av0 + self.av1).to(self.dt)
        ta = (rms(t) if self.last else rms(t) * self.at0 + self.at1).to(self.dt)
        xo, to = self.attn(xa, ta, idx, bias, inv, c, s)
        x = x + xo * self.gv0
        t = t + (to if self.last else to * self.gt0)
        x = x + self.mlp_v((rms(x) * self.mv0 + self.mv1).to(self.dt)) * self.mgv0
        if not self.last:
            t = t + self.mlp_t((rms(t) * self.mt0 + self.mt1).to(self.dt)) * self.mgt0
        return x, t


class DiT(nn.Module):
    def __init__(self, ref, txt_emb, dt=torch.float16):
        super().__init__()
        with torch.no_grad():
            emb = ref.emb_in(torch.tensor([1000.0]), device="cpu", dtype=torch.float32)
            p = ref.vid_in.proj
            D, cin = p.out_features, p.in_features // 4
            self.patch = nn.Conv2d(cin, D, 2, 2, device="meta")
            self.patch.weight = nn.Parameter(p.weight.view(D, 2, 2, cin).permute(0, 3, 1, 2).to(dt).contiguous(), requires_grad=False)
            self.patch.bias = nn.Parameter(p.bias.to(dt), requires_grad=False)
            self.register_buffer("txt0", ref.txt_in(txt_emb.float()).to(dt))
            lin, mlps = Lin(dt), {}
            n = len(ref.blocks)
            self.blocks = nn.ModuleList(Blk(b, emb, i == n - 1, dt, lin, mlps) for i, b in enumerate(ref.blocks))
            self.register_buffer("onw", ref.vid_out_norm.weight.float())
            # gốc trùng cache "emb_repeat_0_vid" của khối attn
            e, a = emb[0].float().view(D, 2, 3)[:, 0], ref.vid_out_ada
            self.register_buffer("osc", e[:, 1] + a.out_scale.float())
            self.register_buffer("osh", e[:, 0] + a.out_shift.float())
            self.unpatch = lin(ref.vid_out.proj)
            self.cout = ref.vid_out.proj.out_features // 4

    def forward(self, vid, idx0, mask0, inv0, cos0, sin0, idx1, mask1, inv1, cos1, sin1):
        dt = self.txt0.dtype
        f = self.patch(vid.to(dt).permute(0, 3, 1, 2))
        H, W = f.shape[2], f.shape[3]
        x, t = f.flatten(2)[0].transpose(0, 1), self.txt0
        Ws = [(i.long(), ((m - 1) * 30000).to(dt)[:, None, None, :], v.long(), c.to(dt).unsqueeze(2), s.to(dt).unsqueeze(2))
              for i, m, v, c, s in ((idx0, mask0, inv0, cos0, sin0), (idx1, mask1, inv1, cos1, sin1))]
        for i, b in enumerate(self.blocks):
            x, t = b(x, t, Ws[i % 2])
        y = self.unpatch((rms(x, self.onw) * self.osc + self.osh).to(dt))
        return y.view(H, W, 2, 2, self.cout).permute(0, 2, 1, 3, 4).reshape(1, H * 2, W * 2, self.cout).float()


DIT_IN = ["vid", "idx0", "mask0", "inv0", "cos0", "sin0", "idx1", "mask1", "inv1", "cos1", "sin1"]


def win_inputs(h, w):
    """Như window_inputs trong engine.rs, dựng từ hàm cửa sổ gốc của SeedVR."""
    from models.dit_v2.window import make_720Pwindows_bysize, make_shifted_720Pwindows_bysize
    f, out = freqs(), []
    for fn in (make_720Pwindows_bysize, make_shifted_720Pwindows_bysize):
        wins = fn((1, h, w), (4, 3, 3))
        S = max((a.stop - a.start) * (b.stop - b.start) * (c.stop - c.start) for a, b, c in wins)
        nw = len(wins)
        idx, mask, inv = np.zeros((nw, S), np.int64), np.zeros((nw, S + TXT), np.float32), np.zeros(h * w, np.int64)
        cos, sin = np.ones((nw, S, 63), np.float32), np.zeros((nw, S, 63), np.float32)
        for k, (st, sh, sw) in enumerate(wins):
            tt, hh, ww = np.meshgrid(np.arange(st.start, st.stop), np.arange(sh.start, sh.stop), np.arange(sw.start, sw.stop), indexing="ij")
            tok = (tt * h * w + hh * w + ww).ravel()
            n = tok.size
            idx[k, :n], mask[k, :n], mask[k, S:] = tok, 1, 1
            inv[tok] = k * S + np.arange(n)
            pos = np.stack([(tt - st.start + TXT).ravel(), (hh - sh.start).ravel(), (ww - sw.start).ravel()], 1)
            ang = (pos[:, :, None] * f).reshape(n, 63)
            cos[k, :n], sin[k, :n] = np.cos(ang), np.sin(ang)
        out += [idx.astype(np.float32), mask, inv.astype(np.float32), cos, sin]
    return [torch.from_numpy(a) for a in out]


def dit_feeds(lat, noise):
    h, w = lat.shape[:2]
    vid = torch.cat([noise, lat, torch.ones(h, w, 1)], -1)[None].float()
    return dict(zip(DIT_IN, [vid] + win_inputs(h // 2, w // 2)))


def ref_v(ref, lat, noise, txt):
    h, w = lat.shape[:2]
    vid = torch.cat([noise, lat, torch.ones(h, w, 1)], -1).reshape(h * w, 33).to(DEV)
    with torch.no_grad():
        o = ref(vid=vid, txt=txt.float().to(DEV), vid_shape=torch.tensor([[1, h, w]], device=DEV), txt_shape=torch.tensor([[TXT]], device=DEV), timestep=torch.tensor([1000.0], device=DEV))
    return o.vid_sample.reshape(h, w, -1).float().cpu()


def run(m, feeds):
    with torch.no_grad():
        return m(*[feeds[k].to(DEV) for k in DIT_IN])[0].cpu()


def latent(vae, hh, ww):
    with torch.no_grad():
        mo = Enc(vae)(image(hh, ww).to(DEV))[0].cpu()
    g = torch.Generator().manual_seed(666)
    s = mo[:16] + (0.5 * mo[16:].clamp(-30, 20)).exp() * torch.randn(mo[:16].shape, generator=g)
    return (s * SCALE).permute(1, 2, 0).contiguous(), torch.randn(s.permute(1, 2, 0).shape, generator=g)


def decode(vae, noise, v):
    with torch.no_grad():
        return Dec(vae)(((noise - v) / SCALE).permute(2, 0, 1)[None].to(DEV)).cpu()


def step_dit(load=True, over=None, size=(512, 384), size2=(384, 640), dt=torch.float16):
    vae = to2d(build_vae(load)).to(DEV)
    txt = torch.load(os.path.join(CK, "pos_emb.pt"), map_location="cpu", weights_only=True) if load else torch.randn(TXT, 5120)
    lat, noise = latent(vae, *size)
    ref = build_dit(load, over)
    v_ref = ref_v(ref.to(DEV), lat, noise, txt)
    ref.cpu()
    torch.cuda.empty_cache() if DEV == "cuda" else None
    feeds = dit_feeds(lat, noise)
    img_ref = decode(vae, noise, v_ref)
    for name, d in (("fp32", torch.float32), ("port", dt)):
        if name == "fp32" and DEV == "cuda" and torch.cuda.get_device_properties(0).total_memory < 30e9:
            continue
        m = DiT(ref, txt, d).to(DEV)
        v = run(m, feeds)
        log(**{f"dit_{name}_vs_ref": {"v_rel": rel(v, v_ref), "psnr_img": psnr(decode(vae, noise, v), img_ref), "finite": bool(torch.isfinite(v).all())}})
        if name == "port":
            break
        del m
        torch.cuda.empty_cache() if DEV == "cuda" else None
    del ref
    raw = os.path.join(OUT, "raw_dit")
    t0 = time.time()
    axes = {"vid": {1: "h", 2: "w"}, "v": {1: "h", 2: "w"}, "inv0": {0: "n"}, "inv1": {0: "n"}}
    for i in "01":
        axes.update({f"idx{i}": {0: f"nw{i}", 1: f"s{i}"}, f"mask{i}": {0: f"nw{i}", 1: f"st{i}"}, f"cos{i}": {0: f"nw{i}", 1: f"s{i}"}, f"sin{i}": {0: f"nw{i}", 1: f"s{i}"}})
    export(m, tuple(feeds[k].to(DEV) for k in DIT_IN), os.path.join(raw, "dit.onnx"), DIT_IN, ["v"], axes)
    import onnx
    mp = onnx.load(os.path.join(raw, "dit.onnx"))
    if os.path.exists(os.path.join(OUT, "dit.onnx.data")):
        os.remove(os.path.join(OUT, "dit.onnx.data"))
    onnx.save_model(mp, os.path.join(OUT, "dit.onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location="dit.onnx.data", size_threshold=1024)
    del mp
    __import__("shutil").rmtree(raw)
    log(dit_export_s=round(time.time() - t0))
    lat2, noise2 = latent(vae, *size2)
    feeds2 = dit_feeds(lat2, noise2)
    v2 = run(m, feeds2)
    del m
    torch.cuda.empty_cache() if DEV == "cuda" else None
    for tag, fd, vr in (("size1_vs_ref", feeds, v_ref), ("size2_vs_torch", feeds2, v2)):
        t0 = time.time()
        vo = torch.from_numpy(ort(os.path.join(OUT, "dit.onnx"), fd)[0])
        log(**{f"dit_onnx_{tag}": {"v_rel": rel(vo, vr), "psnr_img": psnr(decode(vae, fd["vid"][0, ..., :16], vo), decode(vae, fd["vid"][0, ..., :16], vr)), "finite": bool(torch.isfinite(vo).all()), "s": round(time.time() - t0, 1)}})


def step_dl():
    from huggingface_hub import hf_hub_download
    for f in ("seedvr2_ema_3b.pth", "ema_vae.pth", "pos_emb.pt"):
        hf_hub_download("ByteDance-Seed/SeedVR2-3B", f, local_dir=CK)
    print("ok", os.listdir(CK))


def step_up():
    import shutil
    from huggingface_hub import HfApi
    repo = os.environ.get("HF_REPO", "kickvn/SeedVR2-3B-ONNX")
    shutil.copy(os.path.join(SRC, "LICENSE"), os.path.join(OUT, "LICENSE"))
    met = json.load(open(os.path.join(OUT, "metrics.json")))
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(README.format(metrics=json.dumps(met, indent=1)))
    api = HfApi()
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=repo, ignore_patterns=["raw*/**", "raw*"])
    print("https://huggingface.co/" + repo)


README = """---
license: apache-2.0
base_model: ByteDance-Seed/SeedVR2-3B
library_name: onnx
tags: [onnx, seedvr2, super-resolution, image-restoration, directml]
---
# SeedVR2-3B ONNX (ảnh tĩnh, 1 khung)

Bản ONNX của [SeedVR2-3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) © ByteDance Seed, Apache-2.0, port cho ảnh tĩnh, chạy ONNX Runtime (DirectML, CUDA, CPU).

- `vae_enc.onnx`: x [1,3,H,W] trong [-1,1] → moments [1,32,H/8,W/8] (mean, logvar). fp32.
- `vae_dec.onnx`: z [1,16,h,w] (latent / 0.9152) → y [1,3,8h,8w]. fp32.
- `dit.onnx` + `dit.onnx.data`: vid [1,h,w,33] (noise, latent·0.9152, 1) và chỉ mục/mask/RoPE của 2 kiểu cửa sổ → v [1,h,w,16]. Một bước t=1000, text embedding dương gốc đã gộp vào graph. fp16, norm tính fp32.

Khác bản gốc: VAE nhân quả chạy 1 khung nên conv 3D thành conv 2D (khung đầu nhân bản ⇒ cộng nhân theo thời gian), DiT viết lại với hằng điều biến của t=1000 tính sẵn. Mã port: [port_seedvr2.py](https://github.com/sonbeat/kickscale/blob/main/tools/port_seedvr2.py), dùng trong app [KICK Scale](https://sonbeat.github.io/kickscale/).

Sai số so với PyTorch gốc chạy fp32 hoàn toàn (gốc ép attention bf16 cho flash-attn, lệch fp32 ~52 dB): DiT fp32 port 120 dB, fp16 port 56 dB, ONNX fp16 DirectML 50 dB (PSNR ảnh sau VAE).

RTX 5070 12 GB, DirectML: 2K 27 giây, 3K 40 giây, 4K 66 giây, VRAM đỉnh ~11,5 GB.

```
{metrics}
```
"""


def step_test():
    """Thử nhanh trên CPU với model tí hon, trọng số ngẫu nhiên."""
    over = {"vid_dim": 256, "heads": 2, "num_layers": 4, "mm_layers": 2}
    step_vae(load=False, sizes=((64, 64), (48, 80)))
    step_dit(load=False, over=over, size=(128, 96), size2=(96, 160), dt=torch.float32)


if __name__ == "__main__":
    shims()
    torch.manual_seed(0)
    {"dl": step_dl, "vae": step_vae, "dit": step_dit, "up": step_up, "test": step_test}[sys.argv[1]]()
