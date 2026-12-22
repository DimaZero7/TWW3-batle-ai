"""The operative's checkpoint without the training (the bridge loads the network through this file).

    restore(path, device) -> (net, critic, ck)   operative_v1 or operative_v2 checkpoint
    save(path, net, critic, opt, cfg, updates)
    save_v2_bundle(path, net, critic, opt, ..., rel_backbone=...)
    restore_bundle(path, device) -> {net, critic, ck, rel_backbone, rel_mix, widen_shooter_lord_targets}
"""
import hashlib
import os
from pathlib import Path

import torch

from net.operative import cfg
from net.operative import net as NN

KIND = "operative_v1"
KIND_V2 = "operative_v2"

# Explicitly documented 0-init schema upgrades allowed during restore():
# - Optional 0-init modules absent in pre-rel checkpoints (zero-filled deterministically).
# - Input-channel 0-init column expansions for Linear / Conv2d layers (exact 0.0 zero-diff).
ZERO_INIT_OPTIONAL_PREFIXES = ("enc.rel_proj.",)
ZERO_INIT_EXPANDABLE_WIDTHS = {
    "enc.token.weight": frozenset({266}),
    "heads.keep_in.weight": frozenset({138}),
    "heads.where_a.weight": frozenset({68, 69}),
}
ZERO_INIT_EXPANDABLE_KEYS = frozenset(ZERO_INIT_EXPANDABLE_WIDTHS)
CHAMPION_EXTRA_KEYS = ("rel_backbone", "rel_mix", "widen_shooter_lord_targets", "exported_from")


def _ckpt_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_sidecar_if_present(path) -> None:
    if not isinstance(path, (str, os.PathLike)):
        return
    sc = Path(str(path) + ".sha256")
    if not sc.is_file():
        return
    parts = sc.read_text(encoding="utf-8", errors="ignore").strip().split()
    expected = parts[0].lower() if parts else ""
    actual = _ckpt_sha256(path).lower()
    if actual != expected:
        raise RuntimeError(f"{path}: checkpoint sidecar .sha256 mismatch (expected={expected}, actual={actual})")


def _atomic_save_obj(obj, path, write_sha256: bool = True):
    p = Path(path)
    tmp = p.with_name(p.name + ".part")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    if write_sha256:
        sha = _ckpt_sha256(p)
        sc_path = Path(str(p) + ".sha256")
        sc_tmp = sc_path.with_name(sc_path.name + ".part")
        sc_tmp.write_text(f"{sha}  {p.name}\n", encoding="utf-8")
        os.replace(sc_tmp, sc_path)


def save_v2_bundle(
    path,
    net,
    critic=None,
    opt=None,
    cfg_=None,
    updates=0,
    *,
    rel_backbone=None,
    widen_shooter_lord_targets: bool = False,
    write_sha256: bool = True,
    **extra,
):
    """Save an `operative_v2` (`OperativeNet2`) bundle atomically with `rel_backbone` v2 & optional `.sha256` sidecar."""
    rel_sd = None
    if rel_backbone is not None:
        raw_sd = rel_backbone.state_dict() if hasattr(rel_backbone, "state_dict") else dict(rel_backbone)
        rel_sd = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in raw_sd.items()}
    obj = {
        "kind": KIND_V2,
        "groups": int(cfg()["groups"]),
        "d_model": int(getattr(net, "d_model", 128)),
        "with_v_rem": getattr(net, "v_rem", None) is not None,
        "net": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in net.state_dict().items()},
        "critic": None if critic is None else {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in critic.state_dict().items()},
        "opt": None if opt is None else opt.state_dict(),
        "cfg": cfg_ if cfg_ is not None else cfg(),
        "updates": int(updates),
        "rel_backbone": rel_sd,
        "rel_backbone_kind": "rel_v2",
        "rel_mix": 1.0,
        "widen_shooter_lord_targets": bool(widen_shooter_lord_targets),
        "coord_has_adapter": bool(getattr(net, "_coord_has_adapter", True)),
        **extra,
    }
    _atomic_save_obj(obj, path, write_sha256=write_sha256)


def _restore_v2(ck, path, device="cpu"):
    from net.operative.net_v2 import OperativeCriticV2, OperativeNet2
    G = int(cfg()["groups"])
    ck_groups = int(ck.get("groups", G))
    if ck_groups != G:
        raise ValueError(f"{path}: operative_v2 checkpoint built for groups={ck_groups}, config groups={G}")
    d_model = int(ck.get("d_model", 128))
    with_v_rem = bool(ck.get("with_v_rem", True))
    net = OperativeNet2(d_model=d_model, with_v_rem=with_v_rem).to(device)
    own_n, sd_n = net.state_dict(), dict(ck.get("net") or {})
    legacy = not any(k.startswith("stage3.") for k in sd_n)
    opt_s3 = {
        "stage3.trend_to_summary.weight",
        "stage3.trend_to_summary.bias",
        "stage3.trend_risk_to_summary.weight",
        "stage3.trend_risk_to_summary.bias",
        "stage3.intent_to_tokens.weight",
        "stage3.intent_to_tokens.bias",
    }
    miss_n = sorted(
        k for k in own_n
        if k not in sd_n and not (legacy and k.startswith("stage3.")) and k not in opt_s3
    )
    unexp_n = sorted(k for k in sd_n if k not in own_n)
    shape_n = [(k, tuple(sd_n[k].shape), tuple(own_n[k].shape)) for k in own_n if k in sd_n and sd_n[k].shape != own_n[k].shape]
    if miss_n or unexp_n or shape_n:
        raise RuntimeError(f"{path}: incompatible operative_v2 net (missing={miss_n}, unexpected={unexp_n}, shape={shape_n})")
    padded_keys = [f"net.{k}:zero_init_missing" for k in sorted(opt_s3) if not legacy and k not in sd_n and k in own_n]
    net.load_state_dict(sd_n, strict=True)
    if "coord_has_adapter" in ck:
        net._coord_has_adapter = bool(ck["coord_has_adapter"])
    elif "stage3.coord.weight" in sd_n:
        cw = sd_n["stage3.coord.weight"]
        net._coord_has_adapter = bool(cw[5:cw.shape[0] - 3].abs().max().item() > 0.0)
    else:
        net._coord_has_adapter = False
    ck.setdefault("coord_has_adapter", bool(net._coord_has_adapter))

    critic = None
    if isinstance(ck.get("critic"), dict) and ck["critic"]:
        critic = OperativeCriticV2(d_model=d_model).to(device)
        critic.load_state_dict(ck["critic"], strict=True)
    ck["padded"] = bool(padded_keys)
    ck["padded_keys"] = padded_keys
    if isinstance(path, (str, os.PathLike)):
        ck["ckpt_sha256"] = _ckpt_sha256(path)
    return net, critic, ck


def save(path, net, critic, opt, cfg_, updates):
    torch.save({"kind": KIND, "net": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                "cfg": cfg_, "updates": updates}, path)


def restore(path, device="cpu"):
    _verify_sidecar_if_present(path)
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") == KIND_V2:
        return _restore_v2(ck, path, device)
    if ck.get("kind") != KIND:
        raise ValueError(f"not a {KIND} or {KIND_V2} checkpoint: {path}")
    net, critic = NN.OperativeNet().to(device), NN.OperativeCritic().to(device)
    G = int(cfg()["groups"])
    have = tuple(ck["net"]["enc.number"].shape)
    if have[0] != G:
        # (the groups' number is the network's size: run5 - run8 were built for 6; config groups 40 since 07.11)
        raise ValueError(f"{path}: a network of {have[0]} groups, config groups {G} - it does not load; build anew")
    ck["padded"] = False
    padded_keys = []
    has_rel_backbone = isinstance(ck.get("rel_backbone"), dict) and len(ck["rel_backbone"]) > 0
    has_rel_mix = float(ck.get("rel_mix") or 0.0) > 0.0
    require_rel_proj = has_rel_backbone or has_rel_mix
    for mod, key in ((net, "net"), (critic, "critic")):
        own, sd = mod.state_dict(), dict(ck[key])
        unexpected = sorted(k for k in sd if k not in own)
        missing_bad = []
        shape_bad = []
        for name, p in own.items():
            allowed_widths = ZERO_INIT_EXPANDABLE_WIDTHS.get(name, ())
            if name not in sd:
                if name.startswith(ZERO_INIT_OPTIONAL_PREFIXES) and not (key == "net" and require_rel_proj):
                    sd[name] = torch.zeros_like(p)
                    ck["padded"] = True
                    padded_keys.append(f"{key}.{name}:zero_init_missing")
                else:
                    missing_bad.append(name)
            elif sd[name].shape != p.shape:
                # 0-init channel expansion for documented Conv2d layers (e.g., where_a 68/69 -> 70: exact zero_diff == 0.0!)
                if (name in ZERO_INIT_EXPANDABLE_KEYS and sd[name].ndim == 4 and p.ndim == 4
                        and sd[name].shape[0] == p.shape[0]
                        and sd[name].shape[2:] == p.shape[2:]
                        and sd[name].shape[1] in allowed_widths
                        and sd[name].shape[1] < p.shape[1]):
                    w_new = torch.zeros_like(p)
                    w_new[:, :sd[name].shape[1], :, :] = sd[name]
                    padded_keys.append(f"{key}.{name}:{tuple(sd[name].shape)}->{tuple(p.shape)}")
                    sd[name] = w_new
                    ck["padded"] = True
                # 0-init input-column expansion for documented Linear layers (enc.token 266->274, heads.keep_in 138->146)
                elif (name in ZERO_INIT_EXPANDABLE_KEYS and sd[name].ndim == 2 and p.ndim == 2
                        and sd[name].shape[0] == p.shape[0]
                        and sd[name].shape[1] in allowed_widths
                        and sd[name].shape[1] < p.shape[1]):
                    w_new = torch.zeros_like(p)
                    w_new[:, :sd[name].shape[1]] = sd[name]
                    padded_keys.append(f"{key}.{name}:{tuple(sd[name].shape)}->{tuple(p.shape)}")
                    sd[name] = w_new
                    ck["padded"] = True
                else:
                    shape_bad.append((name, tuple(sd[name].shape), tuple(p.shape)))
        if missing_bad or shape_bad or unexpected:
            raise RuntimeError(
                f"{path}: incompatible {key} state_dict "
                f"(missing={missing_bad}, shape_mismatch={shape_bad}, unexpected={unexpected})"
            )
        mod.load_state_dict(sd, strict=True)
    ck["padded_keys"] = padded_keys
    # Preserve top-level champion metadata non-intrusively so save_hybrid_ckpt round-trips do not drop it.
    extra = {}
    for k in CHAMPION_EXTRA_KEYS:
        if k in ck and ck[k] is not None:
            v = ck[k]
            if k == "rel_backbone" and isinstance(v, dict):
                extra[k] = {tk: tv.detach().cpu() if torch.is_tensor(tv) else tv for tk, tv in v.items()}
            else:
                extra[k] = v
    if extra:
        net._ckpt_extra = extra
    return net, critic, ck


def extract_runtime_extras(ck, device="cpu"):
    """Extract `(rel_backbone, rel_mix, widen_shooter_lord_targets)` from an operative_v1 or operative_v2 checkpoint."""
    rel_bb = None
    rel_sd = ck.get("rel_backbone") if isinstance(ck, dict) else None
    is_v2 = isinstance(ck, dict) and (ck.get("kind") == KIND_V2 or ck.get("rel_backbone_kind") == "rel_v2")
    if isinstance(rel_sd, dict) and len(rel_sd) > 0:
        if is_v2:
            from net.common import rel_backbone_v2 as RB2
            from net.common import vision_v2 as V2
            d_node = int(rel_sd["node_in.0.weight"].shape[1]) if "node_in.0.weight" in rel_sd else V2.NODE_V2_DIM
            if d_node not in (V2.NODE_V2_DIM, V2.NODE_V2_DIM_BASE):
                raise RuntimeError(f"Incompatible V2 backbone node dim={d_node}")
            inc_thr = (d_node == V2.NODE_V2_DIM)
            d_model = int(ck.get("d_model", 128))
            d_edge = int(rel_sd["edge_in.weight"].shape[1]) if "edge_in.weight" in rel_sd else V2.EDGE_V2_DIM
            if d_edge != V2.EDGE_V2_DIM:
                raise RuntimeError(f"Incompatible V2 backbone edge dim={d_edge} (expected {V2.EDGE_V2_DIM})")
            rel_bb = RB2.RelEntityBackboneV2(
                d_node=d_node, d_edge=d_edge, d_model=d_model, include_threat=inc_thr,
            ).to(device)
        else:
            from net.common import rel_backbone as RB
            rel_bb = RB.RelEntityBackbone().to(device)
        rel_bb.load_state_dict(rel_sd, strict=True)
        rel_bb.eval()
        for p in rel_bb.parameters():
            p.requires_grad_(False)
    elif is_v2:
        raise RuntimeError("operative_v2 checkpoint missing required rel_backbone v2 weights")
    rel_mix = 1.0 if is_v2 else (float(ck.get("rel_mix") or 0.0) if isinstance(ck, dict) else 0.0)
    widen_val = ck.get("widen_shooter_lord_targets", None) if isinstance(ck, dict) else None
    widen_sh = (not is_v2) if widen_val is None else bool(widen_val)
    return rel_bb, rel_mix, widen_sh


def restore_bundle(path, device="cpu"):
    """Unified operative_v1 / operative_v2 loader returning `{net, critic, ck, rel_backbone, rel_mix, widen_shooter_lord_targets}`."""
    net, critic, ck = restore(path, device)
    rel_bb, rel_mix, widen_sh = extract_runtime_extras(ck, device=device)
    return {
        "net": net,
        "critic": critic,
        "ck": ck,
        "rel_backbone": rel_bb,
        "rel_mix": rel_mix,
        "widen_shooter_lord_targets": widen_sh,
    }


restore_v2_bundle = restore_bundle


KIND_O1 = "operative_o1_v1"           # (heads.OpNet1: drill O0-1's network, tmp/engine/design_merged.md 5)


def save_o1(path, net, extra=None):
    """An OpNet1 checkpoint, atomic: a .part file, fsync on the written handle, os.replace."""
    import os
    tmp = str(path) + ".part"
    with open(tmp, "wb") as fh:
        torch.save({"kind": KIND_O1, "net": net.state_dict(), "pick": bool(getattr(net, "use_pick", False)),
                    **(extra or {})}, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def restore_o1(path, device="cpu"):
    """(OpNet1, ck) of a save_o1 checkpoint (another kind: ValueError); the card part stays frozen."""
    from net.operative import heads as HD
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != KIND_O1:
        raise ValueError(f"not a {KIND_O1} checkpoint: {path}")
    net = HD.OpNet1(card=False, pick=bool(ck.get("pick", False))).to(device)      # (heads.PICK_WHY)
    net.load_state_dict(ck["net"])
    for p in net.analysis.parameters():
        p.requires_grad_(False)
    return net, ck
