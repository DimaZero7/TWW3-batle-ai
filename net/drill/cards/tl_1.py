"""Card TL-1 'бей связанного, не свободного' (strike the bound one, not the free one): the first drill of the lord stage
through the COMMON tactic pointer (tmp/unified_stages/STAGES.md sections 6, 7, 9; tmp/lord_stage/STAGE.md situation 1).
Situation: our infantry binds an enemy, our lord (MOLOT, a group of one anchored to the infantry - tactic/side.Side group
mode) is free. Foolish: stand at the post, or strike late / a free one. Right: ATTACK the nearest enemy bound by our
infantry inside his group's mask; otherwise keep (net/tactic/lordgrp.py LT, stateless). Level tactic in group mode
(net/drill/levels/tactic_group.py); network heads.TacticNet2 fine-tuned from T0-1's accepted weights - no new head, no
new output; the side channel's kind tactic_v4 is refused (levels/tactic_group.net_parent, tactic/side.Side). Infantry
rows keep T0-1's own teacher labels (TEACH) in every battle of the mix.

    card()     the run's data (cards/__init__.py)
    CARD       the exam card - written BEFORE any training (STAGES.md section 7): metric, scenes, line; the teacher
               passes it first (tmp/lord_drill1, pre-flight 7); read by net/tactic/exam_lordgrp.py's tables
    marks(v)   the stop's marks on V (net/tactic/exam_lordgrp on the V set, network at the wheel, LT labelling the same
               states by being a function of them): MAKES, QUIET false, REACHES
"""
CARD = {
    "MAKES": {"metric": "LT's move within +-1 tick (5 s) of the teacher's first move (the first tick he is free with "
                        "a bound enemy) - a NEW attack on a bound enemy that is LT's choice, no false attack before",
              "scenes": "exam:S 512 scenes_lord.set_specs (~256 cause episodes); network at the wheel",
              "line": (">=", 0.85)},
    "QUIET": {"metric": "kind (a), the line: episodes where he decided with an open legal enemy and nothing bound (a "
                        "real decision) - share with a new attack on such a tick; reported beside it: (b) episodes "
                        "with a bound and another open legal enemy - an attack on the free one / not LT's; (c) the "
                        "twins among (a), and the twins that offered no decision (not counted). Fewer than 32 "
                        "episodes: not judged",
              "scenes": "exam:S", "line": ("<=", "teacher + 0.03, kinds a and b each")},
    "REACHES": {"metric": "the episode's qualifying attack (its first, when it is the correct one - MAKES) ends in his "
                          "melee with THAT target (simulator target = it and contact_s > 0) within drills.lord.reach_s "
                          "= 30 s of the order; otherwise a miss. MAKES also fails on a premature attack (nothing bound "
                          "at its tick) and on a first attack on a wrong slot",
                "scenes": "exam:S cause episodes", "line": (">=", "teacher - 0.10"),
                "teacher_floor": 0.6},
    "AXES": {"metric": "MAKES on each held value: factions skv-skv, pace walk, unit stormvermin, size 5/7 (T0-1's), "
                       "lord_back_m 30-45, worn_l3 0.3-0.4, enemy_lord holds (trained: fights); passport NOT an axis "
                       "(two passports, both in training - STAGES.md section 1)",
             "scenes": "exam:H 128 scenes an axis; scored only where the held value was realised (worn_l3: L3 scenes) "
                       "and on >= 32 cause episodes, else not judged", "line": (">=", 0.75), "gap_to_train": 0.10},
    "ORDERS": {"metric": "orders delivered to the game (reissue's rule) per lord-minute standing in a running battle",
               "scenes": "exam:S", "line": ("<=", "1.5 x teacher")},
    "TRAPS": {"metric": "each named trap scene without a failure (lordgrp.trap_fails)",
              "scenes": "exam:traps 20 scenes a trap: 1 free nearer than bound (a timely strike on the bound one "
                        "REQUIRED; scenes without a cause counted untested), 19 nothing bound (hold the post), 11 "
                        "binder routs on the run-in and none other, hp low health 0.30 at start (no new target), 8 the "
                        "enemy lord walks past inside the mask's reach (never his target)",
              "line": ("==", 0)},
    "HOLDS": {"metric": "T0-1's own exam (net.drill.reexam --drills T0-1 --lord-mode group) of the candidate against "
                        "the PARENT in group mode on the same seeds - two reads compared by exam_lordgrp holds "
                        "(seeds, n, chunks, lord mode group, buttons off, sim key must match; never the journal)",
              "line": "drop >= 0.10 fail; 0.05-0.10 replay 192 more and judge at 0.05; < 0.05 pass"},
    "HARM": {"metric": "256 pairs of general stage battles (exam:G), candidate minus parent, both group mode, trade at "
                       "contact + 300 s and at the end; exam_lordgrp harm --cand ... --parent ... refuses unpaired "
                       "files, other arms than N, partial cover", "line": ("<=", -0.02, "fail; no plus required"),
             "caveat": "the simulator's lord strike is not settled (2.42 bodies a swing in probe lanes against 1.29 in "
                       "whole battles, tmp/lordstrike/STRIKE.md): the sign of HARM is read with this caveat, not acted on"},
}

QB = "QUIET false b (free and bound open)"
MARK_MIN = {"MAKES": {"N": 50}, "QUIET false": {"N": 30}, "REACHES": {"N": 50}, QB: {"N": 30}}
_MIN_WHY = "V 128 scenes: ~64 cause episodes, ~32 twins (config stage0.json drills.lord.sets.V)"
LINES = {"MAKES": (">=", 0.85), "REACHES": (">=", 0.6), "QUIET false": ("<=", 0.03), QB: ("<=", 0.03)}
# (QUIET b is a line too: the 'nearest in the mask' check arm passes MAKES at 0.848 and fails only b, 0.386 - f4_arms)
_LINES_WHY = ("the card's absolute lines on V (network at the wheel); QUIET's teacher is 0 by construction (no attack "
              "without a bound enemy), so teacher + 0.03 = 0.03; REACHES' teacher floor 0.6 (STAGES.md section 6)")


REFERENCE = {
    "path": "weights/tactic/tl_1/final.pt",
    "sha256": "f3592fe4351c86c6abbfb82aeeec0c67d681ad0d37526b33e2c66d3801ed74ae",
    "why": "TL-1 accepted 28.11 (commit b4ea67f, net/drills.json); round_02.pt certified as parent for subsequent tactic drills",
}


def marks(tv):
    t = (tv or {}).get("table") or {}
    return {k: {"N": t.get(k) if isinstance(t.get(k), dict) and "share" in (t.get(k) or {}) else None}
            for k in LINES}


def card():
    from net.drill.cards import Card
    return Card(
        id="TL-1", words="strike the bound one, not the free one",
        cause="his group's mask holds an enemy bound by our infantry and he is free", level="tactic_group",
        parent="t0_1", stage="target", teacher="LT", disturb=None,
        arms={"LT": "the lord's teacher on his group row (lordgrp.LT)", "N": "the network on every row",
              "K": "the network's infantry, KEEP on his row (control)"},
        below={"unit": "the unit scripts", "lord": "net/unit/lord.py mode group, buttons off"},
        opponent=("the scene enemy (its lord by ai_game's rule)", "the general battles' scripts"),
        scenes=None, sets={}, mass=1.0, classes=None, band_share_max=None, masks_changed={},
        files=("net/drill/levels/tactic_group.py", "net/tactic/scenes_lord.py", "net/tactic/lordgrp.py",
               "net/tactic/exam_lordgrp.py"),
        level_args={"drill": "attack", "tags": ["T0-1", "TL-1"]},
        stages={"teacher": "TEACH on the infantry rows, LT on his row (round 1); from round 2 half the battles the "
                           "network drives every row, the teachers labelling", "scenes": "tactic_group.specs_round",
                "general": True, "net_share": "train.learn.net_share from round 2"},
        masks={"pointer": "tactic_pointer"},
        census={"pointer": {"attack": 50, "keep": 50}, "lord": {"attack": 50, "keep": 50}},
        dont_care_max={"pointer": {"attack": 0.35, "keep": 0.20}}, marks=marks, marks_lines=LINES,
        mark_min=MARK_MIN, reference=REFERENCE)
