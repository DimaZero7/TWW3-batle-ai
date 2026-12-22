"""Stage 3 terminal CRN training and shared rollout/checkpoint machinery."""
from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import random
import sys
from collections import deque
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.common import sparring, train_spr_v2 as spr
from net.operative import train_operative_v2 as v2
from net.strategist import generic_net as GN
from net.strategist.features import scenario_rosters
from sim import state as S

_UNSET = object()


class _DeferredCollectError:
    """Defer a next-iteration collection exception until after current val/save/early-stop complete."""
    def __init__(self, exc: BaseException):
        self.exc = exc


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-sec", type=int, default=600)
    p.add_argument("--stall-s", type=int, default=0,
                   help="Anti-AFK no-damage window in seconds (0 disables stall termination; e.g. 150 enables it)")
    p.add_argument("--stall-min-dmg", type=float, default=0.005,
                   help="Min fraction of combined starting army HP dealt per stall window to reset anti-AFK clock")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--min-u-spread", type=float, default=.05)
    p.add_argument("--fail-on-dead-early-forks", action="store_true", default=True)
    p.add_argument("--allow-dead-early-forks", dest="fail_on_dead_early_forks", action="store_false")
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--K", type=int, default=6)
    p.add_argument("--op-ckpt", required=True)
    p.add_argument("--tac-ckpt", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--rotate-flank-train", action="store_true",
                   help="Cycle flank_hunter modes over training parents without changing physics IDs")
    p.add_argument("--auto-mission", action="store_true",
                   help="Assign mission by role (attacker=destroy, defender=hold) without inverted pairs")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--cuda-graph", action="store_true",
                   help="Opt-in CUDA graph capture in battle.stepper when supported (default off)")
    p.add_argument("--check-parcels-train", action="store_true",
                   help="Run parcel/audit checks during inner training rollouts (always enabled in validate())")
    p.add_argument("--bf16-nets", action="store_true",
                   help="Use CUDA BF16 autocast for neural net forwards only (physics stays FP32)")
    p.add_argument("--ood-pool", type=Path)
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-val", type=int, default=8)
    p.add_argument("--val-maps", type=int, choices=(1, 2), default=1,
                   help="Number of trailing SPR_TRAIN_MAPS reserved for validation (default 1)")
    p.add_argument("--val-mixed-maps", action="store_true", default=True,
                   help="Merge validation maps into a single mixed-map batch (default on)")
    p.add_argument("--no-val-mixed-maps", dest="val_mixed_maps", action="store_false",
                   help="Validate each map in its own separate batch")
    p.add_argument("--joint-val-train", action="store_true", default=True,
                   help="Fuse intermediate validation and next-iteration collect into one rollout (default on)")
    p.add_argument("--no-joint-val-train", dest="joint_val_train", action="store_false",
                   help="Run validation and next-iteration collect sequentially")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-cap", type=float, default=.015)
    p.add_argument("--anchor-kl-coef", type=float, default=.05,
                   help="Soft KL regularization toward frozen iter-0 policy (never deadlocks trust region)")
    p.add_argument("--kl-mode", choices=("max", "mean"), default="max",
                   help="Aggregate per-head KL within each budget using max (default) or mean")
    p.add_argument("--replay-epochs", "--inner-steps", type=int, default=4)
    p.add_argument("--buffer-banks", type=int, default=1,
                   help="Rolling FIFO window of collected banks for replay (default 1; 3 matches Operative S3)")
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--val-drop-patience", type=int, default=0,
                   help="Stop after N consecutive validation drops from iteration 0 (0 disables)")
    p.add_argument("--val-drop-margin", type=float, default=.1)
    p.add_argument("--init-strat-ckpt", type=Path, default=None)
    p.add_argument("--arch", choices=("v6", "v3"), default="v6")
    return p


def pools(args):
    # The blind split contains swap pairs. Read only split identifiers.
    paths = [args.ood_pool] if args.ood_pool else [
        Path("tmp/s1p3_arisk/strat_pool_s3a_1x_ood.json"),
        Path("tmp/stage3_scenarios/strat_pool_s3a_1x_ood.json"), Path("tmp/s32_ood_families.json")]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("Pass --ood-pool with the blind 128 map/family manifest")
    blind = json.loads(path.read_text(encoding="utf-8"))
    if any(not e.get("family_id") or not e.get("map") or type(e.get("seed")) is not int for e in blind):
        raise ValueError("Blind manifest requires family_id, map and integer seed")
    ood_seeds = {e["seed"] for e in blind}
    ood_families = {e["family_id"] for e in blind}
    ood_maps = {e["map"] for e in blind}
    if len(blind) != 128 or len(ood_families) != 64 or len(ood_seeds) != 64:
        raise ValueError("Expected 128 blind entries / 64 families / 64 unique seeds")
    used = ood_families.copy()
    if set(spr.SPR_TRAIN_MAPS) & ood_maps:
        raise ValueError("Blind map in SPR")
    gen = spr.SGEN.ScenarioGenerator(train_maps=spr.SPR_TRAIN_MAPS, load_terrain=True)
    # Reserve trailing complete map(s) in addition to the SPR family hash split.
    n_val_maps = int(getattr(args, "val_maps", 1))
    train_maps, val_maps = spr.SPR_TRAIN_MAPS[:-n_val_maps], spr.SPR_TRAIN_MAPS[-n_val_maps:]
    train, val = [], []
    cursor = args.seed
    for target, maps, count, split in ((train, train_maps, args.n_train, "train"),
                                       (val, val_maps, args.n_val, "val")):
        for _ in range(count*100):
            if len(target) >= count:
                break
            cursor += 1
            if cursor in ood_seeds:
                continue
            pair = len(target)//2
            name = maps[pair % len(maps)]
            forms = spr.SGEN.ENEMY_FORMATIONS
            attacker = 1+len(target)%2
            entry = gen.sample_scenario(cursor, mode="equal_1x", split=split, attacker=attacker,
                                        map_name=name, enemy_formation=forms[(pair//len(maps)) % len(forms)],
                                        ood=False)
            fid = entry["family_id"]
            if fid in used or spr.V2.is_val_family(fid) != (split == "val"):
                continue
            used.add(fid)
            # Mission is exogenous. Never feed an assessed template or its opponent-dependent task.
            if getattr(args, "auto_mission", False):
                entry["plan"] = {"task": "destroy" if attacker == 1 else "hold"}
            else:
                inverted = pair % 5 == 1
                entry["plan"] = {"task": "destroy" if (attacker == 1) != inverted else "hold"}
            target.append(entry)
        if len(target) != count:
            raise RuntimeError(f"Could not fill {split} split")
    for key in ("family_id", "map", "seed"):
        a, b, c = ({e[key] for e in pool} for pool in (train, val, blind))
        if a & b or a & c or b & c:
            raise AssertionError(f"train/val/OOD overlap on {key}")
    print(f"train={len(train)} val={len(val)} blind={len(blind)} manifest={path} overlap=0", flush=True)
    for split, rows in (("train", train), ("val", val)):
        for role in (1, 2):
            counts = {task: sum(e["attacker"] == role and e["plan"]["task"] == task for e in rows)
                      for task in ("destroy", "hold")}
            print(f"sim=0 split={split} attacker={role} missions={counts}", flush=True)
    return train, val


def train_batches(pool, size, rng):
    while True:
        chunks = []
        for name in spr.SPR_TRAIN_MAPS:
            pairs = [pool[i:i+2] for i in range(0, len(pool), 2) if pool[i]["map"] == name]
            rng.shuffle(pairs)
            entries = [e for pair in pairs for e in pair]
            chunks.extend(entries[i:i+size] for i in range(0, len(entries), size))
        rng.shuffle(chunks)
        yield from chunks


def stall_kwargs(args):
    stall_s = int(getattr(args, "stall_s", 0))
    return dict(
        disable_stall_termination=(stall_s <= 0),
        stall_s=stall_s if stall_s > 0 else 105,
        stall_min_dmg=float(getattr(args, "stall_min_dmg", 0.005)) if stall_s > 0 else 0.0,
    )


def campaign_tracker(roll, *, disable_stall_termination: bool = True):
    return v2.HS.CampaignTracker(roll, disable_stall_termination=bool(disable_stall_termination))


def _val_end_stats(tracker, sl=None):
    st = tracker.stall.bool()
    to = tracker.timeout.bool()
    fin = tracker.frozen.bool() & ~st & ~to
    sec = getattr(tracker, "term_sec", None)
    sec_f = torch.zeros(fin.shape, dtype=torch.float32, device=fin.device) if sec is None else sec.float()
    if sl is not None:
        fin, st, to, sec_f = fin[sl], st[sl], to[sl], sec_f[sl]
    return dict(fin=fin, stall=st, to=to, sec=sec_f)


def _log_val_end(parts):
    if not parts:
        return
    if isinstance(parts, dict):
        parts = [parts]
    fin = torch.cat([p["fin"] for p in parts])
    st = torch.cat([p["stall"] for p in parts])
    to = torch.cat([p["to"] for p in parts])
    sec = torch.cat([p["sec"] for p in parts])
    # Single CPU transfer at end of validation (zero host-sync in rollout loop).
    packed = torch.stack((fin.sum().float(), st.sum().float(), to.sum().float(), sec.clamp_min(0).mean())).cpu().tolist()
    print(f"val_end: fin={int(packed[0])} stall={int(packed[1])} to={int(packed[2])} mean_sec={packed[3]:.1f}",
          flush=True)


def observable_scene(entry, nav, limit=600):
    if nav is None:
        raise ValueError("Missing training terrain")
    zone = spr.SGEN.load_map_zones(entry["map"])[int(entry["swap_z"])]
    own, enemy = scenario_rosters(entry["army"]["sides"])
    ctx = GN.mission(entry["plan"]["task"], entry["attacker"], nav, limit)
    return own, enemy, zone, nav, ctx


def configure_torch_runtime(device, no_compile=False):
    torch.set_num_threads(1)
    if torch.device(device).type == "cuda":
        torch.set_float32_matmul_precision("high")
        if not no_compile:
            os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
            os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
            try:
                import torch._inductor.config as inductor_cfg
                inductor_cfg.compile_threads = int(os.environ.get("TORCHINDUCTOR_COMPILE_THREADS", "4"))
                inductor_cfg.max_fusion_size = 16
                inductor_cfg.fx_graph_cache = True
            except (ImportError, AttributeError):
                pass
            try:
                import torch.fx.experimental._config as fx_exp_cfg
                fx_exp_cfg.use_duck_shape = False
            except (ImportError, AttributeError):
                pass


def _make_runtime_stepper(device, no_compile, compile_b, *, buckets=None, cuda_graph=False):
    if "cuda_graph" in inspect.signature(v2.PR.stepper).parameters:
        return v2.PR.stepper(device, no_compile, compile_b, buckets=buckets, cuda_graph=bool(cuda_graph))
    if cuda_graph:
        from sim import battle
        use = torch.device(device).type == "cuda" and not no_compile
        if use and "cuda_graph" in inspect.signature(battle.stepper).parameters:
            raw = battle.stepper(device, compile=use, cuda_graph=True)
            return v2.PR.fixed_stepper(raw, compile_b, buckets=buckets)
    return v2.PR.stepper(device, no_compile, compile_b, buckets=buckets)


_POLICY_COMPACT_BUCKETS = (4, 8, 16)


def _should_compact(roll_b, live, step):
    if not (0 < live <= roll_b // 2):
        return False
    buckets = getattr(step, "buckets", None)
    if not buckets:
        return True
    min_b = min(buckets)
    max_b = max(buckets)
    min_floor = min(min_b, _POLICY_COMPACT_BUCKETS[0])
    if live < min_floor:
        return False
    if roll_b > max_b:
        return True
    all_targets = sorted({*buckets, *(t for t in _POLICY_COMPACT_BUCKETS if t < min_b)})
    cur_t = next((b for b in all_targets if b >= roll_b), max_b)
    smaller = [b for b in all_targets if b < cur_t]
    return bool(smaller) and live <= max(smaller)


def _resolve_compile_buckets(compile_b, val_sizes, *, joint_val_train, n_val_chunks, mixed_val):
    """Keep physical battle.step buckets strictly capped (<= 2 graphs for joint_val_train via virtual B)."""
    if joint_val_train and n_val_chunks == 1 and mixed_val and val_sizes:
        val_b = next(iter(val_sizes))
        if compile_b >= 96:
            return [32, compile_b], compile_b
        return sorted({min(val_b, compile_b), compile_b}), compile_b
    if val_sizes and max(val_sizes) >= max(1, compile_b // 4):
        return sorted({*val_sizes, compile_b}), compile_b
    return sorted({*v2.PR.default_buckets(compile_b), *val_sizes}), compile_b


def concat_specs(spec_a, spec_b):
    """Concatenate two `_batch_spec` dicts along batch dimension 0 without mutating inputs."""
    st_a, st_b = spec_a["st"], spec_b["st"]
    if st_a.N != st_b.N:
        raise ValueError(f"Cannot concat specs with mismatched N ({st_a.N} vs {st_b.N})")
    if st_a.bounds != st_b.bounds:
        raise ValueError(f"Cannot concat specs with mismatched bounds ({st_a.bounds} vs {st_b.bounds})")
    if st_a.device != st_b.device:
        raise ValueError(f"Cannot concat specs on different devices ({st_a.device} vs {st_b.device})")
    u_a, u_b = dict(st_a.u), dict(st_b.u)
    flank_key = sparring.TRAIN_FLANK_ID
    if flank_key in u_a and flank_key not in u_b:
        u_b[flank_key] = u_b[S.BATTLE_ID].clone()
    elif flank_key in u_b and flank_key not in u_a:
        u_a[flank_key] = u_a[S.BATTLE_ID].clone()
    if set(u_a.keys()) != set(u_b.keys()):
        raise ValueError(f"Mismatched State.u keys: {sorted(set(u_a) ^ set(u_b))}")
    u_cat = {k: torch.cat((u_a[k], u_b[k]), dim=0) for k in u_a}
    st_cat = S.State(
        u=u_cat,
        t=torch.cat((st_a.t, st_b.t), dim=0),
        attacker=torch.cat((st_a.attacker, st_b.attacker), dim=0),
        done=torch.cat((st_a.done, st_b.done), dim=0),
        winner=torch.cat((st_a.winner, st_b.winner), dim=0),
        lord_dead_s=torch.cat((st_a.lord_dead_s, st_b.lord_dead_s), dim=0),
        bounds=st_a.bounds,
        keys=[list(r) for r in st_a.keys] + [list(r) for r in st_b.keys],
        cfg=copy.deepcopy(st_a.cfg),
    )
    from sim import battle as _sim_battle
    if hasattr(st_a, "_active_slots"):
        st_cat._active_slots = st_a._active_slots
    elif hasattr(st_b, "_active_slots"):
        st_cat._active_slots = st_b._active_slots
    if all(hasattr(st_a, name) and hasattr(st_b, name) for name in _sim_battle._MECH_FLAGS):
        for name in _sim_battle._MECH_FLAGS:
            setattr(st_cat, name, bool(getattr(st_a, name) or getattr(st_b, name)))
        for ver_name in ("_trees_ver", "_passable_ver"):
            va = getattr(st_a, ver_name, None)
            vb = getattr(st_b, ver_name, None)
            if va is not None and va == vb:
                setattr(st_cat, ver_name, va)
    out = {
        "st": st_cat,
        "card": torch.cat((spec_a["card"], spec_b["card"]), dim=0),
        "destroy": torch.cat((spec_a["destroy"], spec_b["destroy"]), dim=0),
        "enemy_scripts": list(spec_a["enemy_scripts"]) + list(spec_b["enemy_scripts"]),
        "map_name": spec_a["map_name"] if spec_a["map_name"] == spec_b["map_name"] else "mixed",
        "nav_list": list(spec_a["nav_list"]) + list(spec_b["nav_list"]),
        "plans": list(spec_a["plans"]) + list(spec_b["plans"]),
    }
    if "uid_to_slot" in spec_a and "uid_to_slot" in spec_b:
        out["uid_to_slot"] = [dict(m) for m in spec_a["uid_to_slot"]] + [dict(m) for m in spec_b["uid_to_slot"]]
    return out


class Runtime:
    def __init__(self, args):
        if (min(args.n_train, args.n_val, args.batch_size, args.K) < 2
                or min(args.iters, args.max_sec, args.replay_epochs, args.val_every) < 1):
            raise ValueError("Need positive training duration, at least two branches and both tasks")
        if any(n % 2 for n in (args.n_train, args.n_val, args.batch_size)):
            raise ValueError("Use even split and batch sizes for paired destroy/hold training")
        if not args.smoke and args.max_sec < 600:
            raise ValueError("Production missions require --max-sec >= 600")
        if args.val_drop_patience < 0 or not math.isfinite(args.val_drop_margin) or args.val_drop_margin <= 0:
            raise ValueError("Need nonnegative validation patience and a finite positive drop margin")
        if not math.isfinite(args.min_u_spread) or args.min_u_spread < 0:
            raise ValueError("Invalid --min-u-spread")
        if not math.isfinite(getattr(args, "anchor_kl_coef", 0.)) or getattr(args, "anchor_kl_coef", 0.) < 0:
            raise ValueError("Invalid --anchor-kl-coef")
        if int(getattr(args, "buffer_banks", 1)) < 1:
            raise ValueError("Invalid --buffer-banks")
        if int(getattr(args, "stall_s", 0)) < 0:
            raise ValueError("--stall-s must be >= 0")
        stall_min_dmg = float(getattr(args, "stall_min_dmg", 0.005))
        if not math.isfinite(stall_min_dmg) or stall_min_dmg < 0.0:
            raise ValueError("--stall-min-dmg must be finite and >= 0")
        if args.smoke:
            args.out_dir = args.out_dir/"smoke"
        from sim import compiled
        compiled.FORCE_EAGER = args.no_compile
        self.args = args
        args.out_dir.mkdir(exist_ok=True, parents=True)
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        configure_torch_runtime(args.device, args.no_compile)
        self.P = copy.deepcopy(v2.load_params())
        from sim import battle as _sim_battle
        _sim_battle.freeze_params_cache(self.P, device=args.device)
        bundle = v2.OC.restore_bundle(args.op_ckpt, args.device)
        self.op, self.bb = bundle["net"].eval(), bundle["rel_backbone"]
        # The strict O2 restore synthesizes missing S3 parameters on the live model.
        # Inspect the source state dict, which still distinguishes legacy checkpoints.
        ck = bundle["ck"]
        self.legacy_op_source = (ck["kind"] == "operative_v2" and ck.get("stage") != "stage3"
                                 and "s3_pair_id" not in ck
                                 and not any(k.startswith("stage3.") for k in ck["net"]))
        self.tac = v2.load_frozen_tactic4(args.tac_ckpt, args.device)
        if self.op.kind != "operative_v2" or self.tac.kind != "tactic_v4":
            raise ValueError("Expected O2 + T4")
        v2._verify_bb2_allclose(self.bb, getattr(self.tac, "_bundled_rel_backbone", None), "O2 vs T4")
        bb_compiled = v2.RB2.maybe_compile_forward_tensors(self.bb, device=args.device, no_compile=args.no_compile)
        daf, wave = v2._tactic4_flags(self.tac)
        self.flags = dict(disable_assault_fill=bundle["ck"].get("disable_assault_fill", daf),
                          wave1_retreat_safe=bundle["ck"].get("wave1_retreat_safe", wave))
        train, val = pools(args)
        self.train = train_batches(train, args.batch_size, self.rng)
        chunk_size = min(len(val), args.batch_size * args.K)
        mixed_val = bool(getattr(args, "val_mixed_maps", True)) and not (self.P.sim.get("noise") or {}).get("blows")
        self.val = v2._crn_val_jobs(argparse.Namespace(seed=args.seed, batch_size=chunk_size), val, mixed_maps=mixed_val)
        for name in spr.SPR_TRAIN_MAPS:
            v2.DU.map_id(name)
        compile_b = args.batch_size * args.K
        val_sizes = {len(e) for e, _, _ in self.val}
        joint_val_train = bool(getattr(args, "joint_val_train", True))
        buckets, stepper_b = _resolve_compile_buckets(
            compile_b, val_sizes,
            joint_val_train=joint_val_train, n_val_chunks=len(self.val), mixed_val=mixed_val,
        )
        cuda_graph = bool(getattr(args, "cuda_graph", False))
        self.step = _make_runtime_stepper(args.device, args.no_compile, stepper_b, buckets=buckets, cuda_graph=cuda_graph)
        if torch.device(args.device).type == "cuda" and not args.no_compile:
            print(f"compile_buckets={buckets} cuda_graph={cuda_graph} bf16_nets={bool(getattr(args, 'bf16_nets', False))} "
                  f"check_parcels_train={bool(getattr(args, 'check_parcels_train', False))} "
                  f"joint_val_train={joint_val_train} bb_compiled={bb_compiled}", flush=True)
        self.bid = v2._CRN_TRAIN_BID
        self.flank_counts = [0, 0, 0]

    def _batch_spec(self, entries, val_bid=None):
        per_side = max(
            20,
            max(
                max(len(s.get("units", ())) for s in entry["army"]["sides"].values())
                for entry in entries
            ),
        )
        spec = v2.TV4_TR._build_batch_spec_from_entries(
            entries, self.P, self.args.device, rng=self.rng,
            bid_base=self.bid if val_bid is None else val_bid, per_side=per_side)
        if val_bid is not None:
            return spec
        self.bid += 3*len(entries)
        if getattr(self.args, "rotate_flank_train", False):
            # One offset per new flank_hunter parent, before either CRN expansion.
            rows = [i for i, name in enumerate(spec["enemy_scripts"]) if name == "flank_hunter"]
            offsets = [0]*len(entries)
            for n, i in enumerate(rows, start=sum(self.flank_counts)):
                offsets[i] = n % 3
            u = spec["st"].u
            bids = u[S.BATTLE_ID]
            u[sparring.TRAIN_FLANK_ID] = bids + bids.new_tensor(offsets)[:, None]
            modes = sparring.flank_mode(u)[rows].tolist()
            for mode in modes:
                self.flank_counts[mode] += 1
            print(f"train_flank_modes={modes} cumulative_left_right_both={self.flank_counts}", flush=True)
        return spec

    @torch.no_grad()
    def _plan_spec(self, entries, spec, k=1):
        args = self.args
        rows, scenes = [], []
        for entry, nav in zip(entries, spec["nav_list"], strict=True):
            own, enemy, zone, nav, ctx = observable_scene(entry, nav, args.max_sec)
            rows.append(GN.observation(own, enemy, zone, nav, ctx))
            scenes.append((own, zone, nav, self.P))
        inputs = GN.batch_inputs(rows, args.device)
        if getattr(self.strat, "arch_version", "v3") == "v6":
            # Always run strategist deployment head in FP32 for batch-size determinism and WH3 parity.
            fp32_inputs = tuple(t.float() if t.is_floating_point() else t for t in inputs)
            out = self.strat.plan_batch(fp32_inputs, scenes, k=k)
            plans = out["plans"]
            modes = out["modes"]
            samples = out["traces"]
            indices = out["parent_ids"]
            slots = out["slots"]
            distinct = out["distinct"]
            rejected = out["rejected"]
            fallback = out["fallback"]
            group_counts = out["group_counts"]
        else:
            # Always run strategist deployment head in FP32 for batch-size determinism and WH3 parity.
            logits, means = (t.float().cpu() for t in self.strat(*inputs))
            plans, modes, samples, indices, slots = [], [], [], [], []
            distinct, group_counts, rejected, fallback = [], [], 0, 0
            for i, scene in enumerate(scenes):
                info = GN.roster_info(scene[0], self.P)
                greedy, best = GN.realize_modes(logits[i], means[i], *scene, info=info)
                fallback += int(best < 0)
                seen = set()
                row_groups = []
                for j in range(k):
                    if not j and (best >= 0 or k == 1):
                        plan, mode = greedy, best
                        sample = GN.draw_plan(means[i, max(best, 0)], info, scene[1])[1]
                    else:
                        for _ in range(20):
                            mode = int(torch.distributions.Categorical(logits=logits[i]).sample())
                            proposal, sample = GN.draw_plan(means[i, mode], info, scene[1], sample=True)
                            try:
                                plan = GN.realize_plan(proposal, *scene[:3], params=self.P)
                            except ValueError:
                                rejected += 1
                                continue
                            if (plan.places, plan.groups) not in seen:
                                break
                        else:
                            # Keep a rectangular simulator batch, drop this parent from policy updates.
                            plan, mode = greedy, -1
                    seen.add((plan.places, plan.groups))
                    plans.append(plan)
                    slots.append({u.uid: u.uid for u in scene[0]})
                    modes.append(mode)
                    samples.append(sample)
                    indices.append(i)
                    row_groups.append(len(plan.groups))
                distinct.append(min(modes[-k:]) >= 0 and len(seen) == k)
                group_counts.append(row_groups)
        all_g = [g for row in group_counts for g in row]
        if all_g:
            g_mean = sum(all_g) / len(all_g)
            g_min = min(all_g)
            g_max = max(all_g)
            g_div = sum(len(set(row)) > 1 for row in group_counts) / len(group_counts)
            self.last_group_stats = dict(groups_mean=g_mean, groups_min=g_min, groups_max=g_max,
                                         group_diversity=g_div)
            print(f"groups_mean={g_mean:.2f} groups_min={g_min} groups_max={g_max} "
                  f"group_diversity={g_div:.3f}", flush=True)
        if rejected or fallback:
            print(f"infeasible_proposals={rejected} fallback_layouts={fallback}", flush=True)
        if k > 1:
            spec["st"] = v2.BR._slice_state(spec["st"], indices)
            for key in ("card", "destroy"):
                spec[key] = spec[key][indices]
            for key in ("nav_list", "enemy_scripts"):
                spec[key] = [spec[key][i] for i in indices]
        spec.update(plans=[p if p.places else p.groups for p in plans], uid_to_slot=slots)
        return inputs, modes, samples, distinct

    @torch.no_grad()
    def start(self, entries, k=1, val_bid=None):
        args = self.args
        spec = self._batch_spec(entries, val_bid)
        inputs, modes, samples, distinct = self._plan_spec(entries, spec, k=k)
        bf16 = bool(getattr(args, "bf16_nets", False))
        check_parcels = (val_bid is not None) or bool(getattr(args, "check_parcels_train", False))
        roll = v2.HS.HybridRollout(spec, self.op, self.tac, self.P, args.device, stage3_intent=True,
                                   rel_backbone=self.bb, rel_mix=1., check_parcels=check_parcels,
                                   wave1_retreat_safe=self.flags["wave1_retreat_safe"],
                                   disable_assault_fill=self.flags["disable_assault_fill"],
                                   bf16_nets=bf16, poll_every=5, **stall_kwargs(args))
        roll.distinct_plans = torch.tensor(distinct, device=args.device)
        return roll, inputs, torch.tensor(modes, device=args.device), GN.stack_traces(samples, args.device)

    @torch.no_grad()
    def advance(self, roll, tracker, end, *, terminal=True, observe=None, on_compact=None):
        # Only terminal scores survive compaction. Prefixes and trend/replay buffers
        # need the original rollout. Under torch.compile, compact only across compiled buckets.
        compact = (terminal and observe is None
                   and roll.greedy_op and roll.greedy_tac and "selfplay" not in roll.en_scripts
                   and not (roll.P.sim.get("noise") or {}).get("blows"))
        full, active_rows = tracker, None
        start_sec = roll.sec
        base_poll = max(1, int(getattr(roll, "poll_every", 5)))
        poll_every = base_poll if roll.disable_stall_termination else min(base_poll, int(getattr(roll, "tac_every", 5)))
        compact_wants_rows = False
        if on_compact is not None:
            sig_params = list(inspect.signature(on_compact).parameters.values())
            compact_wants_rows = (
                any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig_params)
                or sum(
                    p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    for p in sig_params
                ) >= 3
            )
        while roll.sec < end:
            if (poll_every <= 1 or roll.sec == start_sec or roll.sec % poll_every == 0) and bool(tracker.frozen.all()):
                break
            roll.step_second(self.step)
            tracker.update(roll, timeout_on_horizon=terminal and roll.sec == end)
            if observe:
                observe(roll, tracker)
            if compact and roll.sec < end and roll.sec % 15 == 0:
                live = int((~tracker.frozen).sum())
                if _should_compact(roll.B, live, self.step):
                    # gather resets audit counters. Check each segment before dropping it.
                    v2._check_crn_errors("Stage 3", roll.parcel_errors, roll.contract_errors)
                    if active_rows is not None:
                        v2.HS.scatter_live(full, tracker, active_rows)
                    roll, tracker, rows = v2.HS.compact_live(roll, tracker)
                    active_rows = rows if active_rows is None else active_rows[rows]
                    if on_compact is not None:
                        if compact_wants_rows:
                            on_compact(tracker, roll, rows)
                        else:
                            on_compact(tracker, roll)
            if roll.sec % 60 == 0:
                total = full.frozen.numel()
                done = total - roll.B + int(tracker.frozen.sum())
                print(f"sim={roll.sec}/{end} terminal={done}/{total}", flush=True)
        v2._check_crn_errors("Stage 3", roll.parcel_errors, roll.contract_errors)
        if active_rows is not None:
            v2.HS.scatter_live(full, tracker, active_rows)
        if terminal and not bool(full.frozen.all()):
            raise RuntimeError("Unfinished CRN labels")
        return full.u_term

    @torch.no_grad()
    def validate(self):
        scores, tasks, end_stats = [], [], []
        dst_off = stall_kwargs(self.args)["disable_stall_termination"]
        for entries, bid, _ in self.val:
            roll = self.start(entries, val_bid=bid)[0]
            trk = campaign_tracker(roll) if dst_off else campaign_tracker(roll, disable_stall_termination=False)
            scores.append(self.advance(roll, trk, self.args.max_sec))
            tasks.append(getattr(roll, "mission_destroy", roll.destroy))
            end_stats.append(_val_end_stats(trk))
        u, destroy = torch.cat(scores), torch.cat(tasks)
        _log_val_end(end_stats)
        return v2._val_macro(float(u.mean()), float(u[~destroy].mean()), float(u[destroy].mean()))


def informative(utility, distinct, args, sec):
    spread = utility.amax(1)-utility.amin(1)
    mask = distinct & utility.isfinite().all(1) & (spread >= args.min_u_spread) & (spread > 0)
    count = int(mask.sum())
    print(f"fork={sec} informative={count}/{len(mask)}", flush=True)
    if not count and sec <= 60 and args.fail_on_dead_early_forks:
        raise RuntimeError(f"No informative parents at early fork {sec}")
    return mask


def informative_actions(mask, k, modes, samples):
    keep = mask.repeat_interleave(k)
    parent = mask.nonzero(as_tuple=True)[0].repeat_interleave(k)
    return parent, modes[keep], {key: value[keep] for key, value in samples.items()}


def preference(delta, utility, destroy):
    p = ((utility-utility.mean(-1, keepdim=True))/.25).softmax(-1)
    per_scene = -(p*(5*delta).log_softmax(-1)).sum(-1)
    return torch.stack([per_scene[m].mean() for m in (destroy, ~destroy) if m.any()]).mean()


def gated_step(opt, objective, cap, kl_weight: float = 1.5):
    params = [p for group in opt.param_groups for p in group["params"] if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    policy, auxiliary, kl = objective()
    # Gate on the preference gradient alone. Auxiliary and KL gradients
    # cannot authorize an AdamW step or reset the zero-policy counter.
    policy.backward(retain_graph=True)
    signal = torch.stack([p.grad.detach().abs().amax() for p in params if p.grad is not None])
    if not bool(signal.amax() > 0) or not any(group["lr"] for group in opt.param_groups):
        return False
    penalty = auxiliary + kl_weight*kl.sum()
    if penalty.requires_grad:
        penalty.backward()
    loss = policy.detach()+auxiliary
    norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
    if not float(norm):
        return False
    saved = [p.detach().clone() for p in params]
    state = copy.deepcopy(opt.state_dict())
    opt.step()
    with torch.no_grad():
        limits = torch.as_tensor(cap, device=kl.device)
        # Backtrack the proposed Adam step within this epoch. A legacy KL
        # rejection should not reduce the learning rate of the new heads.
        previous = dict(zip(params, saved))
        for trial in range(5):
            _, _, post = objective()
            if trial == 0:
                first_post = post
            accepted = bool((post <= limits).all())
            if accepted or trial == 4:
                break
            over_flags = (post > limits).reshape(-1).tolist()
            for gi, group in enumerate(opt.param_groups):
                b_idx = group.get("budget_idx")
                if b_idx == "both":
                    over = any(over_flags)
                elif b_idx is not None:
                    over = over_flags[int(b_idx)]
                elif gi < len(over_flags):
                    over = over_flags[gi]
                else:
                    raise ValueError(f"Missing budget_idx for param_group {gi} with {len(over_flags)} budgets")
                if over:
                    for p in group["params"]:
                        if p.requires_grad:
                            p.lerp_(previous[p], .5)
        if not accepted:
            for param, old in zip(params, saved):
                param.copy_(old)
            opt.load_state_dict(state)
    print(f"loss={float(loss.detach()):.5f} kl={post.tolist()} accepted={accepted} "
          f"kl_pre={kl.detach().tolist()} kl_full_step={first_post.tolist()} "
          f"trial={trial+1} rollback={not accepted}", flush=True)
    return accepted


def train(runtime, update, save, *, joint_val_and_next=None):
    args = runtime.args

    def metadata(iteration, updates, **metrics):
        if getattr(args, "rotate_flank_train", False):
            metrics.update(rotate_flank_train=True, flank_train_counts=list(runtime.flank_counts))
        return dict(iteration=iteration, updates=updates, **metrics)

    best, empty, skipped, updates = -float("inf"), 0, 0, 0
    original = v2.OR.DISABLE_ASSAULT_FILL
    try:
        v2.OR.DISABLE_ASSAULT_FILL = runtime.flags["disable_assault_fill"]
        baseline = best = runtime.validate()
        drops = 0
        print(f"iteration=0 updates=0 val_macro={best:.6f}", flush=True)
        save("best", metadata(0, 0, val_macro=best))
        prefetched = None
        for iteration in range(1, args.iters+1):
            if prefetched is not None:
                bank_iter, bank_data = prefetched
                prefetched = None
                if bank_iter != iteration:
                    raise RuntimeError(f"Misaligned prefetched bank: got {bank_iter}, expected {iteration}")
                if isinstance(bank_data, _DeferredCollectError):
                    raise bank_data.exc
                accepted = update(iteration, prefetched_bank=bank_data)
            else:
                accepted = update(iteration)
            if accepted is None:
                skipped += 1
                print(f"iteration={iteration} accepted_steps=skipped (consecutive_skipped={skipped})", flush=True)
            else:
                print(f"iteration={iteration} accepted_steps={accepted}", flush=True)
                updates += int(accepted)
                skipped = 0
                empty = 0 if accepted else empty+1
            row = metadata(iteration, updates)
            if iteration % args.val_every == 0 or iteration == args.iters:
                if joint_val_and_next is not None and iteration < args.iters and empty < 3:
                    res = joint_val_and_next(iteration + 1)
                    if res is not None:
                        macro, next_bank = res
                        prefetched = (iteration + 1, next_bank)
                    else:
                        macro = runtime.validate()
                else:
                    macro = runtime.validate()
                print(f"iteration={iteration} updates={updates} val_macro={macro:.6f}", flush=True)
                row["val_macro"] = macro
                if args.val_drop_patience:
                    drops = drops+1 if macro <= baseline-args.val_drop_margin else 0
                    print(f"val_drop_streak={drops}/{args.val_drop_patience} "
                          f"threshold={baseline-args.val_drop_margin:.6f}", flush=True)
                if macro > best:
                    best = macro
                    save("best", row)
            save("last", row)
            if hasattr(getattr(runtime, "step", None), "reset"):
                runtime.step.reset()
            gc.collect()
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()
            if args.val_drop_patience and drops >= args.val_drop_patience:
                raise RuntimeError(f"EARLY_STOP: val_macro at least {args.val_drop_margin} below "
                                   f"iteration 0 for {drops} consecutive validations")
            if empty >= 3:
                raise RuntimeError("EARLY_STOP: three consecutive zero-update iterations")
            if skipped >= 6:
                raise RuntimeError("EARLY_STOP: six consecutive skipped empty late forks")
        if not updates:
            raise RuntimeError("No accepted training updates")
    finally:
        v2.OR.DISABLE_ASSAULT_FILL = original


def replay_strat_banks(rt, opt, anchor, banks):
    """Replay a rolling FIFO window of Strategist preference banks with per-iteration KL gate
    against iteration start and optional soft KL anchor to frozen iter-0 policy."""
    args = rt.args
    anchor_kl_coef = float(getattr(args, "anchor_kl_coef", 0.0))

    def _eval(model, bank):
        return model.evaluate_traces(bank["inputs"], bank["parent"], bank["modes"], bank["samples"])

    # Keep GenericStrategistNet/V6 and anchor in FP32 to match Runtime.start() (Op/Tac still use bf16_nets).
    with torch.no_grad():
        for i in reversed(range(len(banks))):
            bank = banks[i]
            if bool((bank["modes"] < 0).any()):
                del banks[i]
                continue
            bank["start"] = _eval(rt.strat, bank)
            if "ref" not in bank:
                bank["ref"] = _eval(anchor, bank) if anchor is not None else None
            if "collect_behavior" not in bank:
                bank["collect_behavior"] = bank["start"]
                bank["lp0"], _ = GN.action_stats(
                    bank["collect_behavior"], bank["collect_behavior"],
                    bank["parent"], bank["modes"], bank["samples"],
                )
            else:
                _, drift = GN.action_stats(
                    bank["start"], bank["collect_behavior"],
                    bank["parent"], bank["modes"], bank["samples"],
                )
                if float(drift.mean()) > 2.0 * args.kl_cap:
                    del banks[i]
                    continue
    if not banks:
        return 0

    def objective():
        losses, aux_list, kls = [], [], []
        for bank in banks:
            cur = _eval(rt.strat, bank)
            lp, kl_step = GN.action_stats(cur, bank["start"], bank["parent"], bank["modes"], bank["samples"])
            losses.append(preference((lp - bank["lp0"]).view_as(bank["u"]), bank["u"], bank["destroy"]))
            if bank["ref"] is not None and anchor_kl_coef > 0.:
                _, kl_anchor = GN.action_stats(cur, bank["ref"], bank["parent"], bank["modes"], bank["samples"])
                aux_list.append(anchor_kl_coef * kl_anchor.mean())
            kls.append(kl_step.mean())
        aux = torch.stack(aux_list).mean() if aux_list else 0.
        return torch.stack(losses).mean(), aux, torch.stack(kls).amax(0)

    return sum(gated_step(opt, objective, args.kl_cap, kl_weight=.1)
               for _ in range(args.replay_epochs))


def main(argv=None):
    args = parser().parse_args(argv)
    rt = Runtime(args)
    if args.init_strat_ckpt:
        rt.strat = GN.load_generic_strategist(args.init_strat_ckpt, args.device).train()
    elif args.arch == "v6":
        rt.strat = GN.GenericStrategistNetV6().to(args.device)
    else:
        rt.strat = GN.GenericStrategistNet().to(args.device)
    opt = torch.optim.AdamW(rt.strat.parameters(), lr=args.lr)

    anchor = copy.deepcopy(rt.strat).eval().requires_grad_(False) if args.init_strat_ckpt else None
    banks = deque(maxlen=int(getattr(args, "buffer_banks", 1)))

    def update(iteration):
        roll, inputs, modes, samples = rt.start(next(rt.train), args.K)
        dst_off = stall_kwargs(args)["disable_stall_termination"]
        trk = campaign_tracker(roll) if dst_off else campaign_tracker(roll, disable_stall_termination=False)
        u = rt.advance(roll, trk, args.max_sec).view(-1, args.K)
        mask = informative(u, roll.distinct_plans, args, 0)
        if not bool(mask.any()):
            return 0
        destroy = getattr(roll, "mission_destroy", roll.destroy)[::args.K][mask]
        del roll
        parent, modes, samples = informative_actions(mask, args.K, modes, samples)
        u = u[mask]
        banks.append(dict(inputs=inputs, parent=parent, modes=modes, samples=samples, u=u, destroy=destroy))
        accepted = replay_strat_banks(rt, opt, anchor, banks)
        if int(getattr(args, "buffer_banks", 1)) > 1:
            print(f"strat_banks={len(banks)}", flush=True)
        return accepted

    def save(name, meta):
        GN.save_generic_strategist(args.out_dir/(name+".pt"), rt.strat, meta)

    train(rt, update, save)


if __name__ == "__main__":
    main()
