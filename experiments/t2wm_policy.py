"""Run a t2wm world-model student (Ben's ChunkPolicy on frozen DINOv2 tokens) in model_inference_node.py.

A t2wm run looks like  runs/<run>/t2wm.json  +  runs/<run>/checkpoints/student.pth  (a training `policy.pt`:
{"args", "stats", "model"}). The node picks this class instead of srl_il when t2wm.json is next to the checkpoint.

The model code is vendored from the t2wm training code (Brev: /data/ben/RWR/task2/wm/runs/stu_tch_v2/code/t2wm, commit
4d3a314): models.Block/ChunkPolicy/norm_p, data.Stats/align_quat/ln, encode.load_encoder/encode_images/pool8 and
sim_eval.OurPolicy.act. tests in test_t2wm_policy.py compare it against that code on the same inputs.

Pipeline per 10 Hz tick (as in sim_eval.OurPolicy):
  side + wrist image (224x224 RGB, node format CHW float = uint8 / 255) -> uint8 -> DINOv2-L/14-reg4 (timm), output
  of block n-2, patch tokens 16x16 -> 2x2 average pool -> 8x8 -> (1, 128, 1024) -> LayerNorm (no affine) -> fp16
  proprio p = [arm xyz, arm quat xyzw (sign aligned to the flange-down reference), 17 hand joints]
  ChunkPolicy(z, p, colour) -> 10-step chunk of (arm xyz, quat, 17 hand) -> "first" action, or ACT-style temporal
  ensembling over all chunks covering this tick ("ens", weights exp(-k * age), k = 0.01 or "ens:<k>").

Frames: students trained only in the dashboard sim act in the sim's frame (t2wm.json without "params"). The real robot
differs from the sim by the fitted hand/flange offset and finger-flex bias (sim_gap fit_armkin.json, the same mapping
the team's bench sim_gap/sim_eval.py applies to real-frame policies):
  sim arm xyz = real arm xyz + (fdx, fdy, fdz)        sim hand = real hand + bias(flex, tflex)
so for a sim-frame student:  obs -> sim frame before the model, actions -> real frame after it.
Students with "params" in t2wm.json were trained with real data in the real frame: no offsets.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

COLOURS = {"blue": 0, "red": 1, "yellow": 2}           # t2wm.common.COLOURS
QREF = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # xyzw; the flange points down (x ~ 0.98)
HAND = ("wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip",
        *(f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("abd", "mcp", "pip")))
# sim_gap/results/fit_armkin.json "best" params (Brev, 2026-11-28): real -> sim calibration
FIT_ARMKIN = {"fdx": -0.0007279258889629908, "fdy": -0.007019202854955284, "fdz": -0.014744550915444347,
              "flex": -0.04726078097997878, "tflex": 0.09698557769958166}
ENCODER = "vit_large_patch14_reg4_dinov2.lvd142m"


# ------------------------------------------------------------------------------- vendored from t2wm (unchanged math)
def align_quat(q):
    s = np.sign((q * QREF).sum(-1, keepdims=True))
    s[s == 0] = 1
    return q * s


def ln(z):
    return F.layer_norm(z.float(), (z.shape[-1],))


class Stats:
    def __init__(self, p_mean, p_std, dpos_std):
        self.p_mean, self.p_std, self.dpos_std = p_mean, p_std, dpos_std

    def to(self, dev):
        return Stats(self.p_mean.to(dev), self.p_std.to(dev), self.dpos_std.to(dev))

    @staticmethod
    def from_dict(d):
        return Stats(d["p_mean"], d["p_std"], d["dpos_std"])


def norm_p(p, st: Stats):
    return (p - st.p_mean) / st.p_std


class Block(nn.Module):
    """Pre-norm transformer block with qk-norm."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.RMSNorm(dim // heads)
        self.k_norm = nn.RMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).unbind(2)
        q, k = self.q_norm(q), self.k_norm(k)
        a = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(b, n, d)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh")))


class ChunkPolicy(nn.Module):
    """(z_t, p_t, colour) -> T-step chunk of (arm xyz, quat xyzw, 17 hand)."""

    def __init__(self, zdim=1024, d=384, layers=4, heads=6, T=10, dropout=0.1, n_colour=3):
        super().__init__()
        self.T = T
        self.z_in = nn.Linear(zdim, d)
        self.pos = nn.Parameter(torch.zeros(1, 128, d))
        self.p_in = nn.Linear(24, d)
        self.c_in = nn.Embedding(n_colour, d)
        self.q = nn.Parameter(torch.zeros(1, T, d))
        self.blocks = nn.ModuleList(Block(d, heads, dropout=dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 24)
        self.stats = None

    def forward(self, z, p, colour=None):
        st = self.stats
        ptok = self.p_in(norm_p(p, st))[:, None]
        if colour is not None:
            ptok = ptok + self.c_in(colour)[:, None]
        h = torch.cat([self.q.expand(len(z), -1, -1) + ptok, ptok, self.z_in(z) + self.pos], 1)
        for blk in self.blocks:
            h = blk(h)
        o = self.out(self.norm(h[:, : self.T])).float()
        k = torch.arange(1, self.T + 1, device=z.device, dtype=torch.float32)[None, :, None]
        pos = p[:, None, :3] + o[..., :3] * st.dpos_std * k
        quat = F.normalize(p[:, None, 3:7] + 0.1 * o[..., 3:7], dim=-1)
        hand = st.p_mean[7:] + st.p_std[7:] * (norm_p(p, st)[:, None, 7:] + o[..., 7:])
        return torch.cat([pos, quat, hand], -1)


def load_encoder(device):
    import timm

    m = timm.create_model(ENCODER, pretrained=True, img_size=224, num_classes=0)
    m = m.to(device).eval()
    m = m.half() if device.startswith("cuda") else m.float()
    cfg = timm.data.resolve_model_data_config(m)
    mean = torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1)
    return m, mean, std


@torch.inference_mode()
def encode_images(m, mean, std, imgs_uint8: np.ndarray, device):
    """(N,224,224,3) uint8 -> patch tokens (N,256,1024) fp16 of block n-2 (no final norm)."""
    x = torch.from_numpy(imgs_uint8).to(device).permute(0, 3, 1, 2).float() / 255.0
    x = ((x - mean) / std).to(next(m.parameters()).dtype)
    h = m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))
    for blk in m.blocks[: len(m.blocks) - 1]:
        h = blk(h)
    return h[:, m.num_prefix_tokens:].half().cpu().numpy()


def pool8(tok16: np.ndarray) -> np.ndarray:
    """(..., 256, C) -> (..., 64, C) by 2x2 average pooling of the 16x16 grid."""
    sh = tok16.shape
    t = torch.from_numpy(tok16.reshape(-1, 16, 16, sh[-1])).float()
    t = F.avg_pool2d(t.permute(0, 3, 1, 2), 2).permute(0, 2, 3, 1)
    return t.reshape(*sh[:-2], 64, sh[-1]).half().numpy()


# ------------------------------------------------------------------------------------------- node-facing wrapper
def hand_bias(cal) -> np.ndarray:
    v = np.zeros(17)
    for i, n in enumerate(HAND):
        if n.endswith(("_mcp", "_pip")) and not n.startswith("thumb"):
            v[i] = cal.get("flex", 0.0)
        if n in ("thumb_mcp", "thumb_dip"):
            v[i] = cal.get("tflex", 0.0)
    return v


def is_t2wm_checkpoint(ckpt_path) -> bool:
    return (Path(ckpt_path).resolve().parent.parent / "t2wm.json").is_file()


class T2wmPolicy:
    """Same interface as srl_il's exported policy: reset_policy(), predict_action(obs, dbg) -> {key: (1, n)}."""

    def __init__(self, ckpt_path, colour="red", frame="auto", device=None, encoder=None, log=print,
                 arm_key="actions_arm", hand_key="actions_hand"):
        ckpt_path = Path(ckpt_path).absolute()
        self.meta = json.loads((ckpt_path.parent.parent / "t2wm.json").read_text())
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not self.dev.startswith("cuda"):
            log("t2wm: no CUDA, running DINOv2-L on the CPU: far too slow for 10 Hz (actions will be discarded)")
        ck = torch.load(ckpt_path, map_location=self.dev, weights_only=False)
        a = ck["args"]
        self.pol = ChunkPolicy(zdim=ck["model"]["z_in.weight"].shape[1], d=a["width"], layers=a["layers"],
                               dropout=a["dropout"]).to(self.dev).eval()
        self.pol.load_state_dict(ck["model"])
        self.pol.stats = Stats.from_dict(ck["stats"]).to(self.dev)
        if self.pol.z_in.in_features != 1024:
            raise ValueError("t2wm: only DINOv2 'tok8' students are supported (this one uses a Qwen latent)")
        ex = str(self.meta.get("exec", "ens"))
        self.mode, _, k = ex.partition(":")
        self.ens_k = float(k) if k else 0.01
        if self.mode not in ("first", "ens"):
            raise ValueError(f"t2wm: unknown exec {ex!r}")
        if frame == "auto":
            frame = "real" if self.meta.get("params") else "sim"
        if frame not in ("sim", "real"):
            raise ValueError(f"t2wm: frame must be auto, sim or real, not {frame!r}")
        self.frame = frame
        self.cal = dict(FIT_ARMKIN) if frame == "sim" else {}
        self.fb = np.array([self.cal.get(k, 0.0) for k in ("fdx", "fdy", "fdz")], dtype=np.float32)
        self.hb = hand_bias(self.cal).astype(np.float32)
        self.enc = encoder or load_encoder(self.dev)
        self.arm_key, self.hand_key = arm_key, hand_key
        self.set_colour(colour)
        self.speed = 1.0
        self.reset_policy()
        log(f"t2wm: {ckpt_path.parent.parent.name} exec={self.mode} k={self.ens_k} frame={self.frame} "
            f"offset_xyz={self.fb.round(4).tolist()} colour={self.colour_name} device={self.dev}")

    def describe(self):
        return {"kind": "t2wm", "exec": self.mode, "ens_k": self.ens_k, "frame": self.frame,
                "calibration": self.cal, "colour": self.colour_name, "t2wm": self.meta}

    def set_colour(self, colour):
        if colour not in COLOURS:
            raise ValueError(f"colour must be one of {sorted(COLOURS)}")
        self.colour_name = colour
        self.colour = torch.tensor([COLOURS[colour]], device=self.dev)

    def set_speed(self, speed):
        """Playback speed (1 = as trained). A chunk issued at tick t0 is read at row (t - t0) * s + (s - 1), linearly
        interpolated (quaternions sign-aligned and renormalised), so s > 1 runs the demonstrated motion faster."""
        if not 0.5 <= float(speed) <= 2.0:
            raise ValueError("t2wm: speed must be within 0.5 .. 2")
        self.speed = float(speed)

    def row(self, c, idx, origin=None):
        """Sample a future row. At issuance row -1 is the measured pose, and row 0 is the first target."""
        i0 = int(math.floor(idx))
        f = idx - i0
        if i0 == -1:
            if origin is None:
                raise ValueError("t2wm: fractional first step needs the measured chunk origin")
            a, b = origin, c[0].copy()
        elif f < 1e-9 or i0 + 1 >= len(c):
            return c[min(i0, len(c) - 1)].copy()
        else:
            a, b = c[i0], c[i0 + 1].copy()
        if np.dot(a[3:7], b[3:7]) < 0:
            b[3:7] = -b[3:7]
        r = (1 - f) * a + f * b
        r[3:7] /= np.linalg.norm(r[3:7])
        return r

    def idx(self, t0):
        return (self.t - t0) * self.speed + (self.speed - 1.0)

    def reset_policy(self):
        self.t = 0
        self.hist = []

    def encode(self, imgs):
        m, mean, std = self.enc
        tok = encode_images(m, mean, std, imgs, self.dev)                     # (2, 256, 1024)
        return ln(torch.from_numpy(pool8(tok)).to(self.dev).reshape(1, 128, -1)).half()

    @torch.inference_mode()
    def act(self, side_chw, wrist_chw, qpos_arm, qpos_hand):
        """Real-robot observation -> (arm pose (7,), hand (17,)) in the real frame, plus the raw chunk (sim frame)."""
        imgs = np.stack([(np.asarray(x, dtype=np.float32).transpose(1, 2, 0) * 255).round().clip(0, 255)
                         .astype(np.uint8) for x in (side_chw, wrist_chw)])
        z = self.encode(imgs)
        qa = np.asarray(qpos_arm, dtype=np.float32).copy()
        qa[:3] += self.fb                                     # real -> sim frame
        qa[3:] = align_quat(qa[None, 3:])[0]
        qh = np.asarray(qpos_hand, dtype=np.float32) + self.hb
        origin = np.concatenate([qa, qh])
        p = torch.from_numpy(origin)[None].to(self.dev)
        if self.dev.startswith("cuda"):
            with torch.autocast("cuda", torch.bfloat16):
                ch = self.pol(z, p, self.colour)[0].float().cpu().numpy()
        else:
            ch = self.pol(z.float(), p, self.colour)[0].float().cpu().numpy()
        if self.mode == "first":
            a = self.row(ch, self.idx(self.t), origin)
        else:
            self.hist = [(t0, c) for t0, c in self.hist if self.idx(t0) <= len(c) - 1 + 1e-9] + [(self.t, ch)]
            # At supported speeds (>= 0.5) only the newly issued chunk can have a negative index.
            acts = np.stack([self.row(c, self.idx(t0), origin) for t0, c in self.hist])
            w = np.exp(-self.ens_k * np.arange(len(acts)))   # ACT: w_i = exp(-k*i), i = 0 the oldest chunk
            w = w / w.sum()
            q = acts[:, 3:7] * np.sign((acts[:, 3:7] * acts[-1:, 3:7]).sum(-1, keepdims=True))
            a = (w[:, None] * acts).sum(0)
            a[3:7] = (w[:, None] * q).sum(0)
            a[3:7] /= np.linalg.norm(a[3:7])
        self.t += 1
        arm = a[:7].astype(np.float64)
        arm[:3] -= self.fb                                    # sim -> real frame
        hand = a[7:].astype(np.float64) - self.hb
        return arm, hand, ch

    def predict_action(self, obs, dbg_info=None):
        """obs: node observations with a batch dim (torch), keys side_view_images, wrist_view_images, qpos_arm,
        qpos_hand. Returns {arm_key: (1, 7), hand_key: (1, 17)} torch tensors in the real frame."""
        g = lambda k: obs[k][0].detach().cpu().numpy()
        arm, hand, chunk = self.act(g("side_view_images"), g("wrist_view_images"), g("qpos_arm"), g("qpos_hand"))
        if dbg_info is not None:
            dbg_info["t2wm_chunk_sim_frame"] = torch.from_numpy(chunk)
        return {self.arm_key: torch.from_numpy(arm)[None], self.hand_key: torch.from_numpy(hand)[None]}
