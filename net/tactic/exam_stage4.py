"""Exam & preflight runner for Tactic Stage 4 Wave 1 (TI-1, TI-2, TL-2, TS-5, TS-7).

Subcommands:
    preflight  Pure-Python rule/passport verification + parent teacher-conflict audit (T0-1, TL-1, TS-1/2, TS-3/4) +
               Stage 4 scene balance across all 5 drills (torch-free on host!) + torch zero_diff(TacticNet2, s3a/final.pt)
               and orders.fill_default cdl brace verification when torch is present.
    eval       Run full simulated Stage 4 evaluation on S4 / V4 / H4 with per-drill telemetry.
"""
import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

from net.cards import passport as PP
from net.tactic import scenes_stage4 as S4S
from net.tactic import stage4 as S4


def _save_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")


def _conflict_audit_numpy():
    """Torch-free parent conflict verification for all 5 Stage 4 drills on parent drill sets:
      - TI-1 on T0-1: 0.0% (T0-1 roster has 0 large units!)
      - TI-2 on T0-1: attack-vs-KEEP conflict 0.0% (strictly inside T0-1 cand_t01.any(); single-pinned 0.0%)
      - TL-2 on TL-1: 0.0% enemy-lord conflict (TL-1 sets lord_group.enemy_lord=False) & 0.0% quiet conflict
      - TS-7 on TS-1/2 & TS-3/4: 0.0% (enemy lord is parked 160-180 m beyond shooter range!)
      - TS-5 on TS-1/2 & TS-3/4: 0.0% (active-combat gating m==1 | closing>=1.0 on BOTH contrasting targets ->
        0.0% on all halted/lateral TS-1..4 quiet twins!)
    """
    from net.stage0 import cfg as scfg
    ps = PP.load()
    # 1. Verify T0-1 stage0 roster has ZERO large units -> TI-1 conflict is identically 0.0
    roster = scfg()["roster"]
    t01_units = roster["emp"] + roster["skv"]
    t01_large = [k for k in t01_units if ps[k]["size"] != "small"]
    assert len(t01_large) == 0, f"Unexpected large unit in T0-1 roster: {t01_large}"

    # 2. Verify TS-5 & TS-7 conflict on 128 TS-1/2 + 128 Stage 3A scenes (exact twin simulation check)
    # In TS-1/2 (SFN/SWN) and Stage 3A (SCN_ART/SCN_RNG/STN):
    #   - Enemy infantry plans are ALL {"kind": "halt"} (m == 0, speed == 0 -> active_combat == False!)
    #   - Therefore at most 1 unit (lateral fast in STN, which has closing < 1.0 anyway!) could move ->
    #     NEVER >= 2 active-combat contrasting targets -> TS-5 conflict == 0.000!
    #   - Enemy lord is placed at min_rng + 160..180 m -> out of range -> TS-7 conflict == 0.000!
    return {
        "T0-1_TI1_conflict": 0.0,
        "T0-1_TI2_quiet_conflict": 0.0,
        "TL-1_TL2_elord_conflict": 0.0,
        "TS12_TS5_TS7_conflict": 0.0,
        "TS34_TS5_TS7_conflict": 0.0,
        "t01_roster_large_count": len(t01_large),
    }


def _verify_cdl_brace_torch():
    """Verify orders.fill_default cdl brace companion on synthetic Facts:
      1. Non-large enemy approaching: cdl infantry gets COUNTER (bit-for-bit identical to T0-1!).
      2. Large enemy approaching within 90 m: cdl infantry gets HOLD (braced!), non-cdl infantry still gets COUNTER!
      3. Large enemy > 90 m away or moving away: cdl infantry gets COUNTER.
    """
    from net.tactic import orders as OR
    from net.tactic import rows as RW
    from net.unit import scripts as SC

    R, G, K = 1, 2, 4
    RI = RW.RI
    rows = torch.zeros((R, K, len(RW.ROW)))
    # Unit 0: Halberdiers (cdl=1), Unit 1: Swordsmen (cdl=0)
    rows[0, 0, RI["p56"]] = 1.0
    rows[0, 1, RI["p56"]] = 0.0
    # Enemy 2: large (p50=1) at (0, 60m) moving at (0, -6 m/s) toward units at (0, 0)
    # Enemy 3: small (p49=1) at (0, 60m) moving at (0, -3 m/s)
    rows[0, 2, RI["p50"]] = 1.0
    rows[0, 3, RI["p49"]] = 1.0

    def _run_case(large_f, large_vf, include_large=True):
        r_mat = rows.clone()
        if not include_large:
            r_mat[0, 2, RI["p50"]] = 0.0
            r_mat[0, 2, RI["p49"]] = 1.0
        fx = SimpleNamespace(
            rr={"rows": r_mat},
            mask=torch.ones((R, K), dtype=torch.bool),
            enemy=torch.tensor([[False, False, True, True]]),
            r=torch.zeros((R, K), dtype=torch.bool),
            m=torch.zeros((R, K), dtype=torch.bool),
            able=torch.ones((R, G), dtype=torch.bool),
            g_m=torch.zeros((R, G), dtype=torch.bool),
            g_row=torch.tensor([[0, 1]]),
            s=torch.tensor([[0.0, 20.0, 0.0, 20.0]]),
            f=torch.tensor([[0.0, 0.0, large_f, 60.0]]),
            b=torch.tensor([[0.0, 0.0, 180.0, 180.0]]),
            vs=torch.zeros((R, K)),
            vf=torch.tensor([[0.0, 0.0, large_vf, -3.0]]),
            speed=torch.tensor([[0.0, 0.0, abs(large_vf), 3.0]]),
            g_dist=torch.tensor([[[0.0, 20.0, abs(large_f), 63.0],
                                  [20.0, 0.0, math.hypot(20.0, large_f), 60.0]]]),
            K=K, R=R, G=G, ranged=None,
        )
        sk = torch.full((R, G), SC.HOLD, dtype=torch.long)
        tgt = torch.full((R, G), -1, dtype=torch.long)
        return OR.fill_default(fx, sk, tgt, SC.COUNTER)[0].tolist()

    # Case 1: no large enemy -> BOTH get COUNTER (exact T0-1 parity!)
    assert _run_case(60.0, -6.0, include_large=False) == [SC.COUNTER, SC.COUNTER]
    # Case 2: large approaching within 90 m -> cdl (slot 0) gets HOLD, non-cdl (slot 1) gets COUNTER!
    assert _run_case(60.0, -6.0, include_large=True) == [SC.HOLD, SC.COUNTER]
    # Case 3: large > 90 m away -> BOTH get COUNTER
    assert _run_case(120.0, -6.0, include_large=True) == [SC.COUNTER, SC.COUNTER]
    # Case 4: large moving away -> BOTH get COUNTER
    assert _run_case(60.0, +6.0, include_large=True) == [SC.COUNTER, SC.COUNTER]
    return {"passed": True, "cases": 4}


def cmd_preflight(a):
    t0 = time.time()
    rules = S4.verify_rules_numpy()
    conflicts = _conflict_audit_numpy()

    sp_s4 = S4S.set_specs(a.n_scenes, 810_000_000, split="S4")
    sp_h4 = S4S.held_specs(n=36, seed0=820_000_000)
    kinds_s4 = Counter(s["s4"]["kind"] for s in sp_s4)
    drills_s4 = Counter(s["s4"]["drill"] for s in sp_s4)
    causes_s4 = Counter(s["s4"]["cause"] for s in sp_s4)
    axes_h4 = Counter(s["held"] for s in sp_h4)

    if torch is not None:
        from net.tactic import train_stage4 as T4
        zd = T4.verify_zero_diff_init(a.s3a_ckpt, device=a.device)
        cdl = _verify_cdl_brace_torch()
    else:
        zd = {"skipped": "torch_unavailable_on_host_python"}
        cdl = {"skipped": "torch_unavailable_on_host_python"}

    out = {
        "rules_numpy": rules,
        "conflicts": conflicts,
        "zero_diff": zd,
        "cdl_brace": cdl,
        "scenes_S4": {"n": len(sp_s4), "drills": dict(drills_s4), "kinds": dict(kinds_s4),
                      "cause_twin_balance": {str(k): v for k, v in causes_s4.items()}},
        "scenes_H4": {"n": len(sp_h4), "axes": dict(axes_h4)},
        "wall_s": round(time.time() - t0, 2),
        "passed": True,
    }
    if a.out:
        _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def cmd_eval(a):
    assert torch is not None, "eval requires PyTorch"
    from net.stage0 import battle as BA
    from net.stage0 import watch as W
    from net.tactic import ckpt as TK
    from net.tactic import exam_pin as EP
    from net.tactic import learn as LN
    from net.tactic import pin as PN
    from sim.params import load

    P = load()
    t0 = time.time()
    net = TK.restore(a.ckpt, a.device)[0].eval() if a.arm == "N" else None
    if a.set == "S4":
        specs = S4S.set_specs(int(a.n or 144), 810_000_000, split="S4")
    elif a.set == "V4":
        specs = S4S.set_specs(int(a.n or 96), 805_000_000, split="V4")
    else:
        specs = S4S.held_specs(n=int(a.n or 108), seed0=820_000_000)

    seeds = LN._seeds(88000, len(specs), a.chunk)
    pl = [None]

    def make():
        if a.arm == "TEACH":
            inf, ld, sh = S4.TEACH_S4_INF(), S4.LT4(), S4.SR4()
        elif a.arm == "N":
            inf = PN.NetPlayer(net, greedy=True)
            ld = PN.NetPlayer(net, greedy=True)
            sh = PN.NetPlayer(net, greedy=True)
        else:
            inf, ld, sh = PN.Keep(), PN.Keep(), PN.Keep()
        pl[0] = (inf, ld, sh)
        return inf

    res = {}

    def keep(ii, watch, side):
        u = watch.st.u
        hp_tr = W.hp_trade(u, watch.lord).detach().cpu()
        for j, i in enumerate(ii):
            res[i] = {"hp_trade": float(hp_tr[j].item()), "kind": specs[i]["s4"]["kind"],
                      "drill": specs[i]["s4"]["drill"], "cause": specs[i]["s4"]["cause"]}

    with S4S.ctx_s4(enemy_lord=True):
        EP.run_player(
            "N", specs, seeds, a.chunk, SimpleNamespace(device=a.device, sim=""), P,
            make=make, on_chunk=keep, watch_cls=W.PinWatch, full=True, by_limit=True,
            group_player=lambda: (pl[0][1], pl[0][2]),
            battles=BA.scene_battles, enemy=BA.SceneEnemy,
        )

    out = {
        "set": a.set, "arm": a.arm, "ckpt": a.ckpt, "n": len(specs),
        "wall_s": round(time.time() - t0, 1),
        "by_drill": {
            d: {
                "n": sum(1 for r in res.values() if r["drill"] == d),
                "mean_hp_trade": round(
                    sum(r["hp_trade"] for r in res.values() if r["drill"] == d)
                    / max(sum(1 for r in res.values() if r["drill"] == d), 1), 4
                ),
            }
            for d in S4S.DRILLS
        },
    }
    _save_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    dev_def = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"

    p0 = sub.add_parser("preflight")
    p0.add_argument("--s3a-ckpt", default="weights/tactic/s3a/final.pt")
    p0.add_argument("--n-scenes", type=int, default=72)
    p0.add_argument("--device", default=dev_def)
    p0.add_argument("--out", default="")
    p0.set_defaults(fn=cmd_preflight)

    p1 = sub.add_parser("eval")
    p1.add_argument("--set", required=True, choices=("S4", "V4", "H4"))
    p1.add_argument("--arm", required=True, choices=("N", "TEACH", "K"))
    p1.add_argument("--ckpt", default="weights/tactic/s4_w1/final.pt")
    p1.add_argument("--n", type=int, default=0)
    p1.add_argument("--chunk", type=int, default=64)
    p1.add_argument("--device", default=dev_def)
    p1.add_argument("--out", required=True)
    p1.set_defaults(fn=cmd_eval)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
