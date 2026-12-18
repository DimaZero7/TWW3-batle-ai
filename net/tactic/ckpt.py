"""The tactician's checkpoint without the training (the bridge loads the networks through this file).

    restore(path, device) -> (net, critic, ck)   by the checkpoint's kind:
              tactic_v1 - decide.TacticNet + TacticCritic (run4; a missing 'keep' head at its start: ck["padded"]);
              tactic_v2 - heads.TacticNet2 (the pointer; tmp/tactic_slice/design_attack_v23.md section 6 item 7), critic
              None; refused when its row width (rows.ROW) or its extra columns' list (learn.D2) is not this code's
    unit_network(device, path=None)   the frozen unit network (config train.unit_ckpt: weights/unit/...)
    save(path, net, critic, opt, cfg, updates)   tactic_v1
    save_v2(path, net, opt, drills, unit_commit, sim_commit, **more)   tactic_v2: {net, opt, cols (the extra columns'
              names), row_width, drills (the journal's ids it learnt), unit_commit (the unit script's), card8 (sha256 of
              weights/tactic/card8/card8.pt), sim_commit, orders (config tactic.json orders as trained), attack (config
              stage0.json drills.attack as trained)} + more
    save_v3(path, net, opt, drills, unit_commit, sim_commit, **more)   tactic_v3 (heads.TacticNet3, drill T0-2 'side of the
              strike'): save_v2's fields + side_cols (cols.SIDE_PAIR + SIDE_ROW), side (config tactic.json orders.side as
              trained); restore refuses one whose extra or side columns are not this code's
    from_v2(path, device) -> (net, ck)   a TacticNet3 with a tactic_v2 checkpoint's weights in its old parts (the new
              layers at their start: the v2 network's numbers bit for bit, the approach 'front' everywhere)
The forward pass: decide.TacticNet (its input: raw.Seer -> inputs.build; decide.order_vec); heads.TacticNet2 through
pin.NetPlayer in lower.Tacticians(player=) (its input: the same inputs.build + heads.net_inputs).
"""
import copy
import hashlib
import os
import warnings
from pathlib import Path
from typing import Optional

import torch

from net import ROOT
from net.tactic import cfg
from net.tactic import decide as DC
from net.unit import ckpt as UT

KIND = "tactic_v1"
KIND2 = "tactic_v2"
KIND3 = "tactic_v3"
KIND4 = "tactic_v4"

# Documented optional 0-init bypass submodules that may be absent as a complete group in older checkpoints
# (e.g. s4_rl_p13 and s4_rl_p6 lack enc.rel_proj.proj.{weight,bias}). Any core working head key or
# partial/flag-enabled submodule missing from ck["net"] raises RuntimeError.
_OPT_GROUPS = {
    "enc.rel_proj": frozenset({"enc.rel_proj.proj.weight", "enc.rel_proj.proj.bias"}),
    "enc.subtype": frozenset({"enc.subtype.weight", "enc.subtype.bias"}),
    "enc.chase_row_lin": frozenset({"enc.chase_row_lin.weight"}),
    "ptr.l1_front": frozenset({"ptr.l1_front.weight"}),
    "ptr.l1_chase": frozenset({"ptr.l1_chase.weight"}),
    "ptr.chase_bias": frozenset({"ptr.chase_bias"}),
    "ptr.chase_mlp": frozenset({
        "ptr.chase_mlp1.weight", "ptr.chase_mlp1.bias",
        "ptr.chase_mlp2.weight", "ptr.chase_mlp2.bias",
        "ptr.chase_mlp_out.weight", "ptr.chase_mlp_out.bias",
    }),
    "ptr.cb_mlp": frozenset({
        "ptr.cb_mlp1.weight", "ptr.cb_mlp1.bias",
        "ptr.cb_mlp2.weight", "ptr.cb_mlp2.bias",
        "ptr.cb_mlp_out.weight", "ptr.cb_mlp_out.bias",
    }),
    "ptr.ctx_mlp": frozenset({
        "ptr.ctx_mlp1.weight", "ptr.ctx_mlp1.bias",
        "ptr.ctx_mlp2.weight", "ptr.ctx_mlp2.bias",
        "ptr.ctx_mlp_out.weight", "ptr.ctx_mlp_out.bias",
    }),
    "ptr.lord_mlp": frozenset({
        "ptr.lord_mlp1.weight", "ptr.lord_mlp1.bias",
        "ptr.lord_mlp2.weight", "ptr.lord_mlp2.bias",
        "ptr.lord_mlp_out.weight", "ptr.lord_mlp_out.bias",
    }),
    "ptr.screen_mlp": frozenset({
        "ptr.screen_mlp1.weight", "ptr.screen_mlp1.bias",
        "ptr.screen_mlp2.weight", "ptr.screen_mlp2.bias",
        "ptr.screen_mlp_out.weight", "ptr.screen_mlp_out.bias",
    }),
    "ptr.pos_mlp": frozenset({
        "ptr.pos_mlp1.weight", "ptr.pos_mlp1.bias",
        "ptr.pos_mlp2.weight", "ptr.pos_mlp2.bias",
        "ptr.pos_mlp_out.weight", "ptr.pos_mlp_out.bias",
    }),
}
_FLAG_REQUIRED_GROUPS = (
    ("contextual_open", "ptr.ctx_mlp"),
    ("lord_rescue_open", "ptr.lord_mlp"),
    ("pos_reposition_open", "ptr.pos_mlp"),
    ("shooter_screen_open", "ptr.screen_mlp"),
)
_EXPANDABLE_2D_WIDTHS = {
    "enc.subtype.weight": frozenset({10, 12}),
    "ptr.cb_mlp1.weight": frozenset({14}),
}
_EXPANDABLE_2D_KEYS = frozenset(_EXPANDABLE_2D_WIDTHS)


def ckpt_sha256(path) -> str:
    """Compute SHA-256 hex digest of a checkpoint file (or BytesIO buffer)."""
    h = hashlib.sha256()
    if isinstance(path, (str, os.PathLike)):
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    if hasattr(path, "getvalue"):
        h.update(path.getvalue())
        return h.hexdigest()
    raise TypeError(f"Unsupported checkpoint path type for SHA-256: {type(path).__name__}")


def _validate_tactic_state(net, ck, path):
    """Explicitly audit raw ck['net'] keys & shapes before pad_subtype_state fills legacy 0-init bypasses.

    Allows missing keys ONLY for complete documented 0-init optional groups whose feature flag is not enabled
    (e.g. enc.rel_proj.proj.{weight,bias} in s4_rl_p13 / s4_rl_p6), emitting a UserWarning; raises RuntimeError
    on any missing core working head, partial optional group, flag-required missing group, unexpected key, or
    unsupported shape mismatch.
    """
    own = net.state_dict()
    sd = ck["net"]
    raw_missing = sorted(k for k in own if k not in sd)
    raw_unexpected = sorted(k for k in sd if k not in own)

    allowed_missing = set()
    partial_bad = []
    flag_bad = []
    flag_blocked_groups = {grp for flag, grp in _FLAG_REQUIRED_GROUPS if bool(ck.get(flag, False))}
    has_cb_or_ctx = (
        any(bool(ck.get(flag, False)) for flag, _ in _FLAG_REQUIRED_GROUPS)
        or ck.get("phase") == "tactic_ppo"
        or any(str(d).startswith(("CB-", "RL-")) for d in (ck.get("drills") or ()))
    )
    if has_cb_or_ctx:
        flag_blocked_groups.add("ptr.cb_mlp")
    missing_set = set(raw_missing)

    for grp_name, grp_keys in _OPT_GROUPS.items():
        present_in_model = grp_keys & own.keys()
        if not present_in_model:
            continue
        grp_missing = present_in_model & missing_set
        if not grp_missing:
            continue
        if grp_name in flag_blocked_groups:
            flag_bad.extend(sorted(grp_missing))
        elif grp_missing == present_in_model:
            allowed_missing.update(grp_missing)
        else:
            partial_bad.extend(sorted(grp_missing))

    bad_missing = sorted((missing_set - allowed_missing) | set(partial_bad) | set(flag_bad))

    shape_bad = []
    padded_shapes = []
    for k, p in own.items():
        if k not in sd or sd[k].shape == p.shape:
            continue
        if (k in _EXPANDABLE_2D_KEYS and sd[k].ndim == 2 and p.ndim == 2
                and sd[k].shape[0] == p.shape[0]
                and sd[k].shape[1] in _EXPANDABLE_2D_WIDTHS[k]
                and sd[k].shape[1] < p.shape[1]):
            padded_shapes.append(f"{k}:{tuple(sd[k].shape)}->{tuple(p.shape)}")
        else:
            shape_bad.append((k, tuple(sd[k].shape), tuple(p.shape)))

    if raw_unexpected or bad_missing or shape_bad:
        raise RuntimeError(
            f"{path}: incompatible tactic checkpoint state_dict "
            f"(missing={bad_missing}, unexpected={raw_unexpected}, shape_mismatch={shape_bad})"
        )

    if allowed_missing or padded_shapes:
        warnings.warn(
            f"{path}: tactic checkpoint loaded with documented 0-init compatibility "
            f"(missing_optional={sorted(allowed_missing)}, padded_shapes={padded_shapes})",
            UserWarning,
            stacklevel=4,
        )

    ck["missing_keys"] = raw_missing
    ck["unexpected_keys"] = raw_unexpected
    ck["padded_shapes"] = padded_shapes
    if isinstance(path, (str, os.PathLike)) or hasattr(path, "getvalue"):
        ck["ckpt_sha256"] = ckpt_sha256(path)


def _atomic_save(obj, path):
    """torch.save to a temporary name beside path, then os.replace: a crash mid-save never leaves a truncated file
    under path (the keeper restarts the same command; REVIEW.md finding 7)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "wb") as f:                       # (fsync the handle written: a read-only one fails on Windows)
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def unit_network(device, path=None):
    """The frozen unit network (config train.unit_ckpt): evaluation only, no gradients."""
    net, _, _ = UT.restore(str(ROOT / (path or cfg()["train"]["unit_ckpt"])), device)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def save(path, net, critic, opt, cfg_, updates):
    _atomic_save({"kind": KIND, "net": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                "cfg": cfg_, "updates": updates}, path)


def card8_sha(path=None):
    return hashlib.sha256((path or DC.CARD_CKPT).read_bytes()).hexdigest()


def _shape():
    from net.tactic import heads as HD
    from net.tactic import rows as RW
    return len(RW.ROW), list(HD.d2_cols()[0])


def save_v2(path, net, opt, drills, unit_commit="", sim_commit="", **more):
    from net.stage0 import cfg as scfg
    width, cols = _shape()
    assert list(net.enc.col_names) == cols, (net.enc.col_names, cols)
    _atomic_save({"kind": KIND2, "net": net.state_dict(), "opt": None if opt is None else opt.state_dict(),
                "cols": cols, "row_width": width, "drills": list(drills), "unit_commit": unit_commit,
                "card8": card8_sha(), "sim_commit": sim_commit, "orders": copy.deepcopy(cfg()["orders"]),
                "attack": copy.deepcopy(scfg()["drills"]["attack"]), **more}, path)


def _restore_v2(ck, path, device):
    from net.tactic import heads as HD
    width, cols = _shape()
    if ck.get("row_width") != width or list(ck.get("cols") or []) != cols:
        raise ValueError(f"{path}: trained on rows of {ck.get('row_width')} and extra columns {ck.get('cols')}; this code "
                         f"has {width} and {cols}")
    net = HD.TacticNet2(card=False).to(device)
    _validate_tactic_state(net, ck, path)
    net.load_state_dict(ck["net"], strict=True)
    net.contextual_open = bool(ck.get("contextual_open", False))
    net.lord_rescue_open = bool(ck.get("lord_rescue_open", False))
    net.pos_reposition_open = bool(ck.get("pos_reposition_open", False))
    net.shooter_screen_open = bool(ck.get("shooter_screen_open", False))
    for p in net.frozen():
        p.requires_grad_(False)
    return net, None, ck


def _side_cols():
    from net.tactic import cols as CL
    return list(CL.SIDE_PAIR) + list(CL.SIDE_ROW)


def save_v3(path, net, opt, drills, unit_commit="", sim_commit="", **more):
    from net.stage0 import cfg as scfg
    width, cols = _shape()
    assert list(net.enc.col_names) == cols, (net.enc.col_names, cols)
    _atomic_save({"kind": KIND3, "net": net.state_dict(), "opt": None if opt is None else opt.state_dict(),
                "cols": cols, "side_cols": _side_cols(), "row_width": width, "drills": list(drills),
                "unit_commit": unit_commit, "card8": card8_sha(), "sim_commit": sim_commit,
                "orders": copy.deepcopy(cfg()["orders"]), "attack": copy.deepcopy(scfg()["drills"]["attack"]),
                "side": copy.deepcopy(scfg()["drills"].get("side")), **more}, path)


def _restore_v3(ck, path, device):
    from net.tactic import heads as HD
    width, cols = _shape()
    if (ck.get("row_width") != width or list(ck.get("cols") or []) != cols
            or list(ck.get("side_cols") or []) != _side_cols()):
        raise ValueError(f"{path}: trained on rows of {ck.get('row_width')}, extra columns {ck.get('cols')}, side "
                         f"columns {ck.get('side_cols')}; this code has {width}, {cols}, {_side_cols()}")
    net = HD.TacticNet3(card=False).to(device)
    _validate_tactic_state(net, ck, path)
    net.load_state_dict(ck["net"], strict=True)
    net.contextual_open = bool(ck.get("contextual_open", False))
    net.lord_rescue_open = bool(ck.get("lord_rescue_open", False))
    net.pos_reposition_open = bool(ck.get("pos_reposition_open", False))
    net.shooter_screen_open = bool(ck.get("shooter_screen_open", False))
    for p in net.frozen():
        p.requires_grad_(False)
    return net, None, ck


def from_v2(path, device="cpu"):
    """(module doc) -> (net, ck of the v2 checkpoint)."""
    from net.tactic import heads as HD
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != KIND2:
        raise ValueError(f"not a {KIND2} checkpoint: {path}")
    _restore_v2(ck, path, device)                     # (its shape checks)
    net = HD.TacticNet3(card=False).to(device).load_v2(ck["net"])
    for p in net.frozen():
        p.requires_grad_(False)
    return net, ck


def _sidecar_sha256(path) -> str | None:
    if not isinstance(path, (str, os.PathLike)):
        return None
    sc = Path(str(path) + ".sha256")
    if not sc.is_file():
        return None
    parts = sc.read_text(encoding="utf-8", errors="ignore").strip().split()
    return parts[0].lower() if parts else ""


def save_v4(
    path,
    net,
    opt=None,
    *,
    rel_backbone=None,
    drills=(),
    unit_commit="",
    sim_commit="",
    write_sha256=True,
    disable_assault_fill: Optional[bool] = None,
    wave1_retreat_safe: Optional[bool] = None,
    **more,
):
    """Save a Stage-2 `tactic_v4` (`TacticNet4`) checkpoint atomically, optionally bundling `rel_backbone` & `.sha256` sidecar."""
    from net.stage0 import cfg as scfg
    rel_sd = None
    if rel_backbone is not None:
        raw_sd = rel_backbone.state_dict() if hasattr(rel_backbone, "state_dict") else dict(rel_backbone)
        rel_sd = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in raw_sd.items()}
    daf_val = getattr(net, "disable_assault_fill", True) if disable_assault_fill is None else bool(disable_assault_fill)
    w1_val = getattr(net, "wave1_retreat_safe", True) if wave1_retreat_safe is None else bool(wave1_retreat_safe)
    obj = {
        "kind": KIND4,
        "net": {k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in net.state_dict().items()},
        "opt": None if opt is None else opt.state_dict(),
        "d_model": int(getattr(net, "d_model", 128)),
        "d_edge": int(getattr(net, "d_edge", 18)),
        "d_pair": int(getattr(net, "d_pair", 64)),
        "d_walk": int(getattr(net, "d_walk", 7)),
        "d_order": int(getattr(net, "d_order", 4)),
        "d_held": int(getattr(net, "d_held", 2)),
        "rel_backbone": rel_sd,
        "disable_assault_fill": bool(daf_val),
        "wave1_retreat_safe": bool(w1_val),
        "drills": list(drills),
        "unit_commit": unit_commit,
        "sim_commit": sim_commit,
        "orders": copy.deepcopy(cfg()["orders"]),
        "attack": copy.deepcopy(scfg()["drills"]["attack"]),
        "contextual_open": bool(getattr(net, "contextual_open", True)),
        "lord_rescue_open": bool(getattr(net, "lord_rescue_open", True)),
        "pos_reposition_open": bool(getattr(net, "pos_reposition_open", True)),
        "shooter_screen_open": bool(getattr(net, "shooter_screen_open", True)),
        **more,
    }
    _atomic_save(obj, path)
    if write_sha256 and isinstance(path, (str, os.PathLike)):
        sha = ckpt_sha256(path)
        sc_path = Path(str(path) + ".sha256")
        sc_tmp = sc_path.with_name(sc_path.name + ".part")
        sc_tmp.write_text(f"{sha}  {Path(path).name}\n", encoding="utf-8")
        os.replace(sc_tmp, sc_path)


def _restore_v4(ck, path, device):
    from net.tactic.net_v4 import TacticNet4
    net = TacticNet4(
        d_model=int(ck.get("d_model", 128)),
        d_edge=int(ck.get("d_edge", 18)),
        d_pair=int(ck.get("d_pair", 64)),
        d_walk=int(ck.get("d_walk", 3)),
        d_order=int(ck.get("d_order", 0)),
        d_held=int(ck.get("d_held", 0)),
    ).to(device)
    own = net.state_dict()
    sd = ck.get("net") or {}
    legacy = not any(k.startswith("intent_adapter.") for k in sd)
    missing = sorted(k for k in own if k not in sd and not (legacy and k.startswith("intent_adapter.")))
    unexpected = sorted(k for k in sd if k not in own)
    shape_bad = [(k, tuple(sd[k].shape), tuple(own[k].shape)) for k in own if k in sd and sd[k].shape != own[k].shape]
    if missing or unexpected or shape_bad:
        raise RuntimeError(
            f"{path}: incompatible tactic_v4 checkpoint "
            f"(missing={missing}, unexpected={unexpected}, shape_mismatch={shape_bad})"
        )
    net.load_state_dict(sd, strict=True)
    net.contextual_open = bool(ck.get("contextual_open", True))
    net.lord_rescue_open = bool(ck.get("lord_rescue_open", True))
    net.pos_reposition_open = bool(ck.get("pos_reposition_open", True))
    net.shooter_screen_open = bool(ck.get("shooter_screen_open", True))
    net.disable_assault_fill = bool(ck.get("disable_assault_fill", True))
    net.wave1_retreat_safe = bool(ck.get("wave1_retreat_safe", True))
    if isinstance(ck.get("rel_backbone"), dict) and ck["rel_backbone"]:
        net._bundled_rel_backbone = ck["rel_backbone"]
    if isinstance(path, (str, os.PathLike)) or hasattr(path, "getvalue"):
        ck["ckpt_sha256"] = ckpt_sha256(path)
    return net, None, ck


def restore(path, device="cpu", expected_sha256: str | None = None):
    sidecar_sha = _sidecar_sha256(path)
    if expected_sha256 is not None or sidecar_sha is not None:
        actual_sha = ckpt_sha256(path).lower()
        if expected_sha256 is not None and actual_sha != str(expected_sha256).strip().lower():
            raise RuntimeError(
                f"{path}: checkpoint SHA-256 mismatch (expected={expected_sha256}, actual={actual_sha})"
            )
        if sidecar_sha is not None and actual_sha != sidecar_sha:
            raise RuntimeError(
                f"{path}: checkpoint sidecar .sha256 mismatch (sidecar={sidecar_sha}, actual={actual_sha})"
            )
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") == KIND2:
        return _restore_v2(ck, path, device)
    if ck.get("kind") == KIND3:
        return _restore_v3(ck, path, device)
    if ck.get("kind") == KIND4:
        return _restore_v4(ck, path, device)
    if ck.get("kind") != KIND:
        raise ValueError(f"not a {KIND}, {KIND2}, {KIND3} or {KIND4} checkpoint: {path}")
    net, critic = DC.TacticNet().to(device), DC.TacticCritic().to(device)
    ck["padded"] = False
    sd, own = dict(ck["net"]), net.state_dict()
    for name, p in own.items():
        if name.startswith("heads.keep") and (name not in sd or sd[name].shape != p.shape):
            # a checkpoint from before the 'keep or change' head (or an older form of it): its start (decide.init_keep)
            sd[name] = p
            ck["padded"] = True
    net.load_state_dict(sd)
    critic.load_state_dict(ck["critic"])
    return net, critic, ck
