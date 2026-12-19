"""Stage 3 terminal CRN training and shared rollout/checkpoint machinery."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from net.common import train_spr_v2 as spr
from net.operative import train_operative_v2 as v2
from net.strategist import generic_net as GN
from net.strategist.realizer import DeployUnit


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-sec", type=int, default=600)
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
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--ood-pool", type=Path)
    p.add_argument("--n-train", type=int, default=96)
    p.add_argument("--n-val", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--kl-cap", type=float, default=.015)
    p.add_argument("--replay-epochs", "--inner-steps", type=int, default=4)
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--init-strat-ckpt", type=Path, default=None)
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
    # Reserve one complete map in addition to the SPR family hash split.
    train_maps, val_maps = spr.SPR_TRAIN_MAPS[:-1], spr.SPR_TRAIN_MAPS[-1:]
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


def campaign_tracker(roll):
    return v2.HS.CampaignTracker(roll, disable_stall_termination=True)


def observable_scene(entry, nav, limit=600):
    if nav is None:
        raise ValueError("Missing training terrain")
    zone = spr.SGEN.load_map_zones(entry["map"])[int(entry["swap_z"])]
    sides = entry["army"]["sides"]
    units = sorted(sides[1]["units"], key=lambda u: not u.get("general"))
    own = [DeployUnit(i, u["key"], (u["x"], u["z"]), u.get("width")) for i, u in enumerate(units)]
    enemy = [DeployUnit(i, u["key"], (0., 0.)) for i, u in enumerate(sides[2]["units"])
             if u.get("vis", u.get("v", False))]
    ctx = GN.mission(entry["plan"]["task"], entry["attacker"], nav, limit)
    return own, enemy, zone, nav, ctx


class Runtime:
    def __init__(self, args):
        if (min(args.n_train, args.n_val, args.batch_size, args.K) < 2
                or min(args.iters, args.max_sec, args.replay_epochs, args.val_every) < 1):
            raise ValueError("Need positive training duration, at least two branches and both tasks")
        if any(n % 2 for n in (args.n_train, args.n_val, args.batch_size)):
            raise ValueError("Use even split and batch sizes for paired destroy/hold training")
        if not args.smoke and args.max_sec < 600:
            raise ValueError("Production missions require --max-sec >= 600")
        if not math.isfinite(args.min_u_spread) or args.min_u_spread < 0:
            raise ValueError("Invalid --min-u-spread")
        if args.smoke:
            args.out_dir = args.out_dir/"smoke"
        from sim import compiled
        compiled.FORCE_EAGER = args.no_compile
        self.args = args
        args.out_dir.mkdir(exist_ok=True, parents=True)
        self.rng = random.Random(args.seed)
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        self.P = v2.load_params()
        bundle = v2.OC.restore_bundle(args.op_ckpt, args.device)
        self.op, self.bb = bundle["net"].eval(), bundle["rel_backbone"]
        self.tac = v2.load_frozen_tactic4(args.tac_ckpt, args.device)
        if self.op.kind != "operative_v2" or self.tac.kind != "tactic_v4":
            raise ValueError("Expected O2 + T4")
        v2._verify_bb2_allclose(self.bb, getattr(self.tac, "_bundled_rel_backbone", None), "O2 vs T4")
        daf, wave = v2._tactic4_flags(self.tac)
        self.flags = dict(disable_assault_fill=bundle["ck"].get("disable_assault_fill", daf),
                          wave1_retreat_safe=bundle["ck"].get("wave1_retreat_safe", wave))
        train, val = pools(args)
        self.train = train_batches(train, args.batch_size, self.rng)
        chunk_size = min(len(val), args.batch_size * args.K)
        self.val = v2._crn_val_jobs(argparse.Namespace(seed=args.seed, batch_size=chunk_size), val)
        for name in spr.SPR_TRAIN_MAPS:
            v2.DU.map_id(name)
        self.step = v2.PR.stepper(args.device, args.no_compile, args.batch_size*args.K)
        self.bid = v2._CRN_TRAIN_BID

    @torch.no_grad()
    def start(self, entries, k=1, val_bid=None):
        args = self.args
        spec = v2.TV4_TR._build_batch_spec_from_entries(
            entries, self.P, args.device, rng=self.rng, bid_base=self.bid if val_bid is None else val_bid)
        if val_bid is None:
            self.bid += 3*len(entries)
        rows, scenes = [], []
        for entry, nav in zip(entries, spec["nav_list"], strict=True):
            own, enemy, zone, nav, ctx = observable_scene(entry, nav, args.max_sec)
            rows.append(GN.observation(own, enemy, zone, nav, ctx))
            scenes.append((own, zone, nav, self.P))
        inputs = GN.batch_inputs(rows, args.device)
        logits, means = (t.cpu() for t in self.strat(*inputs))
        plans, modes, samples, indices, slots = [], [], [], [], []
        distinct, rejected, fallback = [], 0, 0
        for i, scene in enumerate(scenes):
            info = GN.roster_info(scene[0], self.P)
            greedy, best = GN.realize_modes(logits[i], means[i], *scene, info=info)
            fallback += int(best < 0)
            seen = set()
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
            distinct.append(min(modes[-k:]) >= 0 and len(seen) == k)
        if rejected or fallback:
            print(f"infeasible_proposals={rejected} fallback_layouts={fallback}", flush=True)
        if k > 1:
            spec["st"] = v2.BR._slice_state(spec["st"], indices)
            for key in ("card", "destroy"):
                spec[key] = spec[key][indices]
            for key in ("nav_list", "enemy_scripts"):
                spec[key] = [spec[key][i] for i in indices]
        spec.update(plans=[p if p.places else p.groups for p in plans], uid_to_slot=slots)
        roll = v2.HS.HybridRollout(spec, self.op, self.tac, self.P, args.device, stage3_intent=True,
                                   rel_backbone=self.bb, rel_mix=1., check_parcels=True,
                                   wave1_retreat_safe=self.flags["wave1_retreat_safe"])
        roll.distinct_plans = torch.tensor(distinct, device=args.device)
        return roll, inputs, torch.tensor(modes, device=args.device), GN.stack_traces(samples, args.device)

    @torch.no_grad()
    def advance(self, roll, tracker, end, *, terminal=True, observe=None, on_compact=None):
        # Only terminal scores survive compaction. Prefixes and trend/replay buffers
        # need the original rollout. Compiled kernels specialize on batch size.
        compact = (terminal and observe is None and self.args.no_compile
                   and roll.greedy_op and roll.greedy_tac and "selfplay" not in roll.en_scripts
                   and not (roll.P.sim.get("noise") or {}).get("blows"))
        full, active_rows = tracker, None
        while roll.sec < end and not bool(tracker.frozen.all()):
            roll.step_second(self.step)
            tracker.update(roll, timeout_on_horizon=terminal and roll.sec == end)
            if observe:
                observe(roll, tracker)
            if compact and roll.sec < end and roll.sec % 15 == 0:
                live = int((~tracker.frozen).sum())
                if 0 < live <= roll.B // 2:
                    # gather resets audit counters. Check each segment before dropping it.
                    v2._check_crn_errors("Stage 3", roll.parcel_errors, roll.contract_errors)
                    if active_rows is not None:
                        v2.HS.scatter_live(full, tracker, active_rows)
                    roll, tracker, rows = v2.HS.compact_live(roll, tracker)
                    active_rows = rows if active_rows is None else active_rows[rows]
                    if on_compact is not None:
                        on_compact(tracker)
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
        scores, tasks = [], []
        for entries, bid, _ in self.val:
            roll = self.start(entries, val_bid=bid)[0]
            scores.append(self.advance(roll, campaign_tracker(roll), self.args.max_sec))
            tasks.append(roll.destroy)
        u, destroy = torch.cat(scores), torch.cat(tasks)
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
            accepted = bool((post <= limits).all())
            if accepted or trial == 4:
                break
            for group, over in zip(opt.param_groups, (post > limits).reshape(-1).tolist(), strict=True):
                if over:
                    for p in group["params"]:
                        if p.requires_grad:
                            p.lerp_(previous[p], .5)
        if not accepted:
            for param, old in zip(params, saved):
                param.copy_(old)
            opt.load_state_dict(state)
    print(f"loss={float(loss.detach()):.5f} kl={post.tolist()} accepted={accepted}", flush=True)
    return accepted


def train(runtime, update, save):
    args = runtime.args
    best, empty, updates = -float("inf"), 0, 0
    original = v2.OR.DISABLE_ASSAULT_FILL
    try:
        v2.OR.DISABLE_ASSAULT_FILL = runtime.flags["disable_assault_fill"]
        best = runtime.validate()
        print(f"iteration=0 updates=0 val_macro={best:.6f}", flush=True)
        save("best", dict(iteration=0, updates=0, val_macro=best))
        for iteration in range(1, args.iters+1):
            accepted = update(iteration)
            print(f"iteration={iteration} accepted_steps={accepted}", flush=True)
            updates += int(accepted)
            empty = 0 if accepted else empty+1
            row = dict(iteration=iteration, updates=updates)
            if iteration % args.val_every == 0 or iteration == args.iters:
                macro = runtime.validate()
                print(f"iteration={iteration} updates={updates} val_macro={macro:.6f}", flush=True)
                row["val_macro"] = macro
                if macro > best:
                    best = macro
                    save("best", row)
            save("last", row)
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()
            if empty >= 3:
                raise RuntimeError("EARLY_STOP: three consecutive zero-update iterations")
        if not updates:
            raise RuntimeError("No accepted training updates")
    finally:
        v2.OR.DISABLE_ASSAULT_FILL = original


def main(argv=None):
    args = parser().parse_args(argv)
    rt = Runtime(args)
    rt.strat = (GN.load_generic_strategist(args.init_strat_ckpt, args.device).train()
                if args.init_strat_ckpt else GN.GenericStrategistNet().to(args.device))
    opt = torch.optim.AdamW(rt.strat.parameters(), lr=args.lr)

    anchor = copy.deepcopy(rt.strat).eval().requires_grad_(False) if args.init_strat_ckpt else None

    def update(iteration):
        roll, inputs, modes, samples = rt.start(next(rt.train), args.K)
        u = rt.advance(roll, campaign_tracker(roll), args.max_sec).view(-1, args.K)
        mask = informative(u, roll.distinct_plans, args, 0)
        if not bool(mask.any()):
            return 0
        destroy = roll.destroy[::args.K][mask]
        del roll
        parent, modes, samples = informative_actions(mask, args.K, modes, samples)
        u = u[mask]
        with torch.no_grad():
            behavior = rt.strat(*inputs)
            ref = anchor(*inputs) if anchor is not None else behavior
            lp0, _ = GN.action_stats(behavior, ref, parent, modes, samples)

        def objective():
            lp, kl = GN.action_stats(rt.strat(*inputs), ref, parent, modes, samples)
            loss = preference((lp-lp0).view_as(u), u, destroy)
            return loss, 0., kl.mean()

        return sum(gated_step(opt, objective, args.kl_cap, kl_weight=.1)
                   for _ in range(args.replay_epochs))

    def save(name, meta):
        GN.save_generic_strategist(args.out_dir/(name+".pt"), rt.strat, meta)

    train(rt, update, save)


if __name__ == "__main__":
    main()
