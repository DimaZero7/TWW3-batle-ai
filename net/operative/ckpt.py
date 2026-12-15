"""The operative's checkpoint without the training (the bridge loads the network through this file).

    restore(path, device) -> (net, critic, ck)   an operative_v1 checkpoint of config groups (another number: ValueError)
    save(path, net, critic, opt, cfg, updates)
The forward pass: net.OperativeNet (its input: inputs.build, frame; groups / step / target decode its choices).
"""
import torch

from net.operative import cfg
from net.operative import net as NN

KIND = "operative_v1"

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


def save(path, net, critic, opt, cfg_, updates):
    torch.save({"kind": KIND, "net": net.state_dict(), "critic": critic.state_dict(), "opt": opt.state_dict(),
                "cfg": cfg_, "updates": updates}, path)


def restore(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("kind") != KIND:
        raise ValueError(f"not a {KIND} checkpoint: {path}")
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
    """Extract `(rel_backbone, rel_mix, widen_shooter_lord_targets)` from a loaded operative_v1 checkpoint.

    Shared 1:1 by WH3 bridge (`bridge/companion/loop.py`) and all hybrid trainers:
      - `rel_backbone`: `RelEntityBackbone` on `device` in `.eval()` (strict=True, frozen) when present and non-empty, else `None`.
      - `rel_mix`: `float(ck.get("rel_mix") or 0.0)`.
      - `widen_shooter_lord_targets`: `bool(ck["widen_shooter_lord_targets"])` when explicitly set, else `True`.
    """
    rel_bb = None
    rel_sd = ck.get("rel_backbone") if isinstance(ck, dict) else None
    if isinstance(rel_sd, dict) and len(rel_sd) > 0:
        from net.common import rel_backbone as RB
        rel_bb = RB.RelEntityBackbone().to(device)
        rel_bb.load_state_dict(rel_sd, strict=True)
        rel_bb.eval()
        for p in rel_bb.parameters():
            p.requires_grad_(False)
    rel_mix = float(ck.get("rel_mix") or 0.0) if isinstance(ck, dict) else 0.0
    widen_val = ck.get("widen_shooter_lord_targets", None) if isinstance(ck, dict) else None
    widen_sh = True if widen_val is None else bool(widen_val)
    return rel_bb, rel_mix, widen_sh


def restore_bundle(path, device="cpu"):
    """Unified operative_v1 loader returning `{net, critic, ck, rel_backbone, rel_mix, widen_shooter_lord_targets}`."""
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
