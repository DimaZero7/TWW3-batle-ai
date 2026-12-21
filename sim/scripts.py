"""Scripted opponents in the simulator (docs/en/training/training.md). The game's AI takes no part
in training: it stays an independent check.

Each is policy(state) -> Orders for every unit of both sides; the rollout keeps only the orders
of the side it plays.

    nearest     every unit attacks the nearest standing enemy, running (missile units close to
                their range and shoot)
    hold_shoot  hold and shoot at will; a melee unit counter-charges the nearest enemy once it is
                within `react_m`; as the attacker, after `patience_s` everyone attacks (or the
                attacker would just lose on time)
    hold        every unit holds (shoots at will, fights back when attacked)
    ai_like     modelled on the game's AI in the recorded gate battles (tmp/old-build/gate-analysis, tmp/old-build/ail): a
                line that marches together at its slowest unit's pace (at a run), missile units that halt
                at range and shoot (the enemy lord first, in melee too), step back only from enemy melee units
                within 20 m and break off melee, after the first fight walk up only to a post 25 m behind the
                line, the lord and the nearest free melee unit cut off an enemy closing on own missile units
                (the guard), the lord 20 m behind the line, never first, a charge or
                counter-charge from ~95-100 m, melee targets chosen as the game AI does (distance with a
                fixed random part, enemies already fighting elsewhere, not the lord, spread over the
                enemies), after the first fight every unit goes in; before contact the line widens to lap
                the enemy's line, and free units go round to the rear of enemies already fighting (Line
                below has the numbers and where they come from)
    human       modelled on the human's battles against the general g31 and g34 (tmp/old-build/human/runs/20261023-163812,
                20261024-012850; tmp/old-build/diag_human_g31, tmp/old-build/diag_human_g34): a defence in depth - a line of
                infantry (line_share of the melee units) wider than the enemy's (widen x its span, inside the map)
                stands, steps once to meet the enemy (step_m when its melee units come within step_far_m) and takes
                the blow; the rest (~42 %) wait in reserve behind it until an enemy unit routs, then go in one at a
                time where the line is worst (health x morale of its units in melee); the shooters shoot the enemy's
                shooters in range first, else stand beyond the nearer end of the line and, once the melee begins,
                walk forward along that flank and shoot from the side; no attack of its own before contact. As the
                attacker (Human.attack; BY THE MANUAL, game/manual.md - the human defended in all his battles): the
                line walks on together at a run, its leaders waiting for its rearmost unit; each line unit has its own
                enemy (matched across the front: pairs, never all on one) and attacks it at a run within its charge
                distance; the reserve follows behind the centre, sends one unit at a time round the flank-most enemy
                fighting the line, and after the enemy's first rout one to where the line is worst. Human below has
                the numbers (mine, from those battles: no fit; the attack's from the manual and the database)
"""
import math
from dataclasses import dataclass, replace

import torch

from sim import orders as O
from sim import replay

REACT_M = 80.0
PATIENCE_S = 300.0
BIG = 1e9


def _nearest(st):
    """(index [B, N] of the nearest standing enemy, its distance [B, N]; 1e9 when none)."""
    u = st.u
    standing = (u["side"] > 0) & (u["men"] > 0) & ~u["gone"] & ~u["r"]
    dx = u["x"][:, None, :] - u["x"][:, :, None]
    dz = u["z"][:, None, :] - u["z"][:, :, None]
    d = torch.sqrt(dx * dx + dz * dz)
    # (a hidden enemy is not seen: sim/stealth.py)
    enemy = (u["side"][:, :, None] != u["side"][:, None, :]) & (standing & _seen(u))[:, None, :]
    d = torch.where(enemy, d, torch.full_like(d, 1e9))
    return d.argmin(2), d.min(2).values


def _seen(u):
    """[B, N] the units the other side sees (sim/stealth.py: not hidden; all without stealth): the scripts
    pick only among enemies they see, as the game's AI."""
    return ~u["hid"] if "hid" in u else torch.ones_like(u["side"] > 0)


def nearest(st):
    return replay.nearest_attack(st)


def hold(st):
    return O.hold(st.B, st.N, st.device)


def hold_shoot(st, react_m=REACT_M, patience_s=PATIENCE_S):
    u = st.u
    near, dist = _nearest(st)
    has = dist < 1e9
    missile = (u["range"] > 0) & (u["a"] > 0)
    attacker = u["side"] == st.attacker[:, None]
    late = attacker & (st.t[:, None] >= patience_s)
    charge = has & ((~missile & ((dist <= react_m) | u["m"])) | late)
    o = O.hold(st.B, st.N, st.device)
    o.kind = torch.where(charge, torch.full_like(o.kind, O.ATTACK), o.kind)
    o.target = torch.where(charge, near, o.target)
    o.run = charge
    return o


@dataclass(frozen=True)
class Line:
    """The numbers of `ai_like`: from the four gate battles against the game's AI (tmp/old-build/gate-analysis:
    timeline.py, missile_duty.py, target_rank.py) and the game AI's play in the network's gate battles
    (03.10.2026, tmp/old-build/ail: the 16 battles of the two a1_simbatch/m25 gates and all 110 net-vs-game-AI
    recordings, "pool") where they show it, else ours ("ours")."""
    counter_m: float = 100.0      # defender: a melee unit counter-charges an enemy this close (battles 1 and 3: the
    #                               defender's line and lord went out at ~100 m, 78-87 s into the battle; pool: the
    #                               defender's first targets at 100 m median)
    charge_m: float = 95.0        # attacker: charges from this far (pool: an attacking melee unit's first target taken
    #                               at 87 m median, q10-q90 68-105 m, against 73 m for ai_like at 80)
    shaken_m: float = 150.0       # ours: an enemy that wavers is charged from this far
    join_m: float = 150.0         # ours: once own units have fought, the rest of the line joins enemies this close
    missile_stop: float = 0.9     # attacking missile units halt at this share of their range (battles 3 and 4: the
    #                               game's missile units halted and shot first at 108-134 m)
    lord_back_m: float = 20.0     # the lord keeps this far behind the line's centre (pool: 20-22 m behind the centre
    #                               before contact, 45-50 m from the first contact when it happens, his first melee
    #                               12 s after it; ai_like at 10 m: 16 m, 29 m, 3 s; at 20 m: 27 m, 50 m, 6 s)
    lord_back_after_m: float = 0.0  # ... and once his side has fought, this far behind it: at the line (0). The game
    #                               AI's lord in the gate recordings it1-it8 (64 battles, tmp/old-build/fable/lord2.py): out
    #                               of contact (nearest enemy beyond 15 m) after the first contact he stands at the
    #                               line's centre, 6 m AHEAD of it (median; p25-p75 -17..57 m), 47 m from the nearest
    #                               enemy, moving 92 % of the time; ai_like with the 20 m post: 16 m behind (-31..10),
    #                               37 m from the enemy. By geometry his fight matches the game already: within 8 m of
    #                               an enemy 0.60 of his standing time (game 0.65), losing 0.23 % HP/s there (0.21),
    #                               first within 8 m 17 s after the first contact (12); he never dies in either, he
    #                               routs at 0.29 health (0.33) - more often in the twins (0.60 of battles, game 0.25-
    #                               0.38) because the battle lasts longer and his army breaks (own units standing at
    #                               his rout 0.60, game 0.90). The melee flag (0.74 vs 0.39) misleads: the game's
    #                               flickers off 40-50 % of a lord's seconds in contact
    lord_join_m: float = 50.0     # ours: the lord attacks an enemy this close that is already fighting own units
    lord_charge_m: float = 90.0   # ... or, once his line goes in, his target this close (pool: the lord's first target
    #                               at 90 m median, 6 s before the first contact; ai_like at join_m 150: 136 m, 10 s)
    lord_retreat_hp: float = 0.3  # ours: a lord in melee below this share of health withdraws behind the line
    cover_m: float = 60.0         # ours: an enemy this close to an own missile unit draws the free melee units
    skirmish_targeted: bool = True  # the trigger of the step back: an enemy melee unit (the lord too) out of melee
    #                               whose attack order is on this shooter and that closes (>= guard_closing m/s), within
    #                               targeted_m; one hop of hop_m at a run, kept until it arrives, a new one only if the
    #                               trigger still holds then. Measured on the game AI's shooters (tmp/old-build/missile/skirmish,
    #                               one approach definition on the 28 gate battles of sim/evidence/evade and the 123-battle
    #                               pool of sim/evidence/missile2): they back off in 39 % / 53 % of approaches, starting 48 / 60 m
    #                               from the enemy, for 7 s at 2.7-3.0 m/s (~19-21 m), shooting on the way 4-10 %; the
    #                               chance to start a second is 31-57 % with an enemy that attacks them and closes within
    #                               50 m, 3-7 % at 60-80 m, 1-7 % with one closing on someone else. As a predictor of a
    #                               start this trigger hits 0.15-0.20 of them, the old one (any enemy melee unit within
    #                               20 m) 0.03-0.05, at the same false alarms. The ai_like twin on the 28 battles' starts
    #                               (6 copies, with this rule and the shooting rules of 06.10.2026): backs off in 25 % of
    #                               approaches (old rule 17 %, game 39 %: OPEN), from 50 m (game 48), hops of 5 s (7),
    #                               fires 54 / 59 % of the seconds at 20-40 / 40-60 m (old rule 87 / 85 %, game 33 / 54 %).
    #                               False: the old rule (any enemy melee unit within skirmish_m, withdraw_m every call)
    targeted_m: float = 50.0
    hop_m: float = 19.0
    skirmish_m: float = 20.0      # the old rule (skirmish_targeted False; its 79 / 63 % firing shares below came from
    #                               a looser approach definition: with tmp/old-build/missile/skirmish's one the game fires 33 / 54
    #                               %): missile units keep shooting at a closing enemy melee unit and step back only from
    #                               one this close (sim/evidence/evade, 28 gate battles of the 5 ownloss gates, ai_like x 6
    #                               copies: the game's approached missile units fire 79 % of the seconds at 20-40 m
    #                               (n 7 battles) and 63 % at 40-60 m (n 14), move away in 24 % of the approaches;
    #                               ai_like at 50 m fired 9 / 44 % and moved away in 56 %, with these rules 58 / 77 %
    #                               and 18 %. Was 50 from the pool's "moves away 52-58 % within 40 m". The step back
    #                               stays "away from it and back": straight away sent the units in front of their
    #                               line (their depth behind it -55 m against -5, game +27; sim/evidence/evade "shoot")
    step_m: float = 30.0          # the advance: a point this far ahead
    advance_run: bool = True      # the advance runs: the game's attacker covered 110 m in its first 30 s (battle 4,
    #                               3.6 m/s; the simulator's infantry walks 1.5, runs 3-3.4), 83 m in the next 30
    #                               (the line keeping together); the defender of battle 2 2.7 m/s
    slack_m: float = 15.0         # a unit more than this ahead of its line's rearmost free melee unit waits for it
    #                               (pool, the game's attacking Empire line: every unit marched at 2.8-2.9 m/s, the
    #                               greatswords' pace, 16-17 m deep; ai_like waiting on the line's centre: 3.0-3.6 m/s,
    #                               27-29 m deep, contact 8 s sooner)
    step_around: bool = False     # a move whose point lies on 'cannot stand' ground (the game refuses it: sim ground.blocked)
    #                               goes to the nearest free point beside it (across, then shorter): the game AI paths
    #                               round such ground. On ksl_plains_01 a patch at x 140-160, z -120..0 lies 30 m in front
    #                               of the AI's M1 centre: its march points there were refused, the line waited for those
    #                               units and stopped after 47 m (the game: 190 m in 3 min; sim/evidence/diag_m1/night.md 28).
    #                               Off: as before (the old arenas have no such ground)
    fast_free: bool = False       # the game AI's fast units run ahead alone (the user's M1-M3, sim/evidence/diag_m1/night.md 31:
    #                               the wolf rats / knights ran from 15-60 s at 4-5 m/s, first melee 82-121 s, killed
    #                               first): a melee unit of run speed >= fast_run_ms, out of the march, attacks the
    #                               nearest enemy at a run from fast_go_s. Off: as before (they march with the line)
    fast_run_ms: float = 6.0
    fast_go_s: float = 30.0
    start_wait_s: float = 0.0     # the line stands this long before the march (the user's battles: the AI's line moved
    #                               12-25 m in its first 60 / 120 / 30 s of M1 / M2 / M3, then 1.7-2.6 m/s); 0: off
    switch_m: float = 15.0        # target hysteresis: a new target must score this much better
    # Melee targets: score = distance - bonuses + penalties - pick_noise_m * Gumbel (lowest wins). The numbers are
    # a conditional logit fitted on the game AI's 3,397 new targets of melee units out of melee in the pool
    # (tmp/old-build/ail/choice.py; utility -d / 27 m + features, each worth these metres): the game AI takes the
    # nearest only 41-48 % of the time (ai_like before: 76-83 %), prefers enemies already in melee somewhere
    # else, avoids the lord, does not prefer missile units nor enemies near its own missile units.
    engaged_bonus_m: float = 20.0   # an enemy in melee (fit: +20 m; was 30, battle 3-4 retargets)
    crowd_m: float = 30.0           # ... unless the unit stands within 40 m of an own fight (fit: -32 m)
    missile_bonus_m: float = 0.0    # enemy missile units (fit: -2 m; was 25)
    cover_bonus_m: float = 0.0      # enemies within cover_m of own missile units (fit: -1 m; was 60)
    lord_penalty_m: float = 25.0    # the enemy lord, for units but the lord (fit: -26 m; the lords' duels stay: the game
    #                                 AI's lord on ours 28 % (16 battles) / 50 % (pool) of his targeted time, ai_like 33-36 %)
    taken_m: float = 6.0            # each other own unit already on that enemy, up to 3 (fit: -6 m a unit)
    ahead_bonus_m: float = 10.0     # times the cosine between the side's forward and the enemy (fit: +10 m)
    wavering_m: float = 15.0        # a wavering enemy (fit: -15 m; the trigger still reaches it from shaken_m)
    pick_noise_m: float = 27.0      # the fit's distance scale: a fixed Gumbel draw per (battle row, unit, enemy) times
    #                                 this (the game AI's picks are that spread; 0: deterministic)
    withdraw_m: float = 50.0      # how far a missile unit steps back
    escape_s: float = 15.0        # a missile unit caught in melee breaks off (WITHDRAW, away from its enemy) for this
    #                               long, then fights; (pool: the game's missile units in melee move 52 % of their
    #                               first 5 s, 34 % at 5-10 s, 23 % later; spells 11 s median, 23 s mean when alone,
    #                               against 16 / 44 s for ai_like that never left)
    flank_m: float = 12.0         # a free unit goes for an engaged enemy via a point this far beside its flank
    #                               (0: straight at it); the simulator's tactic scan (simulator.md)
    wrap_back_m: float = 35.0     # ... and this far behind its centre (its own facing), straight at it once the unit
    #                               stands wrap_deg or more off the enemy's facing (behind it); tmp/old-build/wrap: the
    #                               game AI's melee entries from the rear / flank 0.224 / 0.266, ai_like with
    #                               the point beside the flank only 0.126 / 0.416, with this 0.187 / 0.360
    wrap_deg: float = 140.0
    # The line widens before contact to lap the enemy's line by overlap_m at both ends (each unit shifts aside
    # in proportion to its place in the line, at most lap_space_m between neighbouring units' centres).
    # tmp/old-build/wrap (the 162 fair net-vs-game-AI recordings): the game AI's melee line widened from 170 m (60 s
    # before contact) to 191 m at contact against the network's 157-165 m, 2.4 units beyond the network's end
    # unit at contact (31 m beyond, mean), which then went round (level with the network's line 40 s later);
    # its centres 33-35 m apart. ai_like before: 175 -> 162 m against 166, 0-1 units beyond.
    overlap_m: float = 30.0
    lap_space_m: float = 40.0
    focus_lord: bool = True       # missile units shoot the enemy lord when it is in range (by lord_share below)
    lord_in_melee: bool = True    # ... in melee too (the game: 46 % of the ammo while he is in melee, 51 % free)
    # The lord or another: a missile unit out of melee with the enemy lord standing within its range (centre to
    # centre) draws every lord_redraw_s whether it shoots him - a fixed draw per (battle row, unit, period) below
    # lord_share (lord the nearest standing enemy / another enemy nearer); else it shoots the nearest other enemy in
    # range that is in melee, else the nearest other in range. tmp/old-build/shotgap/lord_rule.py, lord_per_shooter.py,
    # lord_else.py (the 40 game recordings of the gate sets it1-it5, 08.10.2026; the game AI's shooters, our lord in
    # range, 8,756 firing seconds): on him 49 % of the ammo (42 % of the seconds); the lord the nearest 57 %, another
    # nearer 45 %; by distance <40 / 40-70 / 70-100 / 100+ m 47 / 67 / 47 / 47 %; it keeps its target from second to
    # second (98 %) in runs of 17 s on average on him and elsewhere (median 6-7 s), so a shooter mixes both (of 129
    # shooter-battles 30 % almost never on him, 25 % almost always); a draw every 8 s at p 0.5 gives runs of 16 s.
    # Not on him (else_choice.py), with both an enemy in melee and a free one in range: into melee 76 % (the nearest
    # free 14 %). The old rule (always the lord, 89 % of the firing seconds in the gate battles of 02.10.2026) made
    # the twin of it3-it5 shoot him 81-93 % of those seconds and 50 % of all its ammo (the game 26 %); with this rule
    # the it5 twin (tmp/old-build/shotgap/it5_after) 28 % of all its ammo (the game 29 %), 39-48 % with him in range (game
    # 46-51 %). (1.0, 1.0): the old rule.
    lord_share: tuple = (0.57, 0.45)
    lord_redraw_s: float = 16.0
    # The target is kept (since 09.10.2026): a free missile unit keeps the target of its attack order while that
    # stands (not routing) within its reach (range; + fire_move_reach_m 25 for the militia's pistols and the stars,
    # sim/config/sim.json); the lord-or-other choice above is made only when the period's draw says 'lord' and he is
    # in reach, or the kept target is the lord and the draw says 'other' - so the target changes only on a period
    # boundary (every lord_redraw_s) or when the target is lost. tmp/old-build/shotgap/tchange.py, tchange2.py (the game
    # recordings of the gate sets it1-it7; the game AI's shooters out of melee, 49,450 s with a target): 3.06 changes
    # per 100 s with the old target alive, standing and in reach while our lord is in reach, 1.45 otherwise (forced:
    # dead / routing / out of reach 0.69 / 2.02); a target held 12 s median, 25 s mean. The twin of it7 with the draw
    # every 8 s and the 'other' re-taken each step: 9.94 / 2.23 free changes per 100 s, held 8 s median / 15 s mean.
    # 16 s: a draw at p ~0.5 flips about every other period, 0.5 / 16 s = 3.1 per 100 s (the game's 3.06).
    fire_move_reach_m: float = 25.0   # = sim/config/sim.json missile.fire_move_reach_m (the kept target's reach)
    advance_without_missiles: bool = True   # battle 2: a defender with no missile units met the attacker half-way
    advance_after_contact: bool = True      # once own units have fought (in melee now, or a melee unit has kills),
    #                                         the free units go forward and join enemies within join_m (missile
    #                                         units up to their range): the game AI's units after the first contact
    #                                         stand idle 1.6 % (melee) / 8.7 % (missile, enemy 61 m away: reloading) of
    #                                         the time, ai_like's without it 5.5-6.3 % / 20-27 % (enemy 150-175 m away)
    flank_post_m: float = 60.0    # missile units that fire whilst moving (direct fire: the militia's pistols, the
    flank_back_m: float = 40.0    # throwing stars) keep, out of melee, to a post flank_post_m beyond the nearer end of
    #                               their melee line (across the side's forward) and flank_back_m behind its centre,
    #                               instead of walking up to range (0: off). tmp/old-build/shotgap/flank_runs.py,
    #                               flank_short.py (the game recordings of the gate sets it1-it7; it5-it7 against
    #                               their twins): the game AI's short-range shooters (range < 100 m) stand beyond their
    #                               line's end 56 / 44 / 71 m (it6 / it7 / it5, medians at the first melee; 86 % of
    #                               them outside it, it1-it7), 48 / 13 / 38 m behind its centre, walking 24 deg outward
    #                               before it (outward +0.36, forward +0.81 of the distance); the long-range ones -11 /
    #                               -19 / 0 m (43 % outside), 13 deg. ai_like before: the short ones -43 / +33 / -34 m
    #                               beyond the end, 10 / -1 / 12 m behind, 30 s before the first melee 3-9 m IN FRONT
    #                               of their line (the walk up to 0.9 of the range) where the game's stood 50 m behind;
    #                               they shot their targets from 55-74 m (the game's 77-88 m).
    missile_post_m: float = 25.0  # ... but a missile unit walks up to range only as far as a post this far behind its
    #                               line's centre (0: off). sim/evidence/evade + tmp/old-build/archers (28 gate battles x 6 copies):
    #                               the game's free missile units stand 27 m behind their melee centre after the first
    #                               fight (battle medians; 56-63 m in its first 120 s), ai_like's 5 m IN FRONT: they
    #                               walked on to range past their own line (the walk-up was half of the orders of
    #                               those in front; 43 m in front after 120 s). With this and the guard: 19 m behind
    #                               (post 55: 20 m, the same; post 25 kept ai_like's trade and routs where they were,
    #                               55 raised its routs 1.13 -> 1.21, game 0.68)
    # The guard: an enemy melee unit (the lord too) out of melee that closes (>= guard_closing m/s) on an own free
    # missile unit within guard_m of it is counter-charged by the own lord when within guard_lord_m of him (out of
    # melee, health >= lord_retreat_hp) and by the own free melee unit nearest to it within guard_unit_m; only once
    # the side has fought (the lord never goes first). tmp/old-build/evade/guard.py (28 gate battles): the game AI takes an
    # enemy that chases one of its missile units when it is 73 m (lord) / 82 m (melee units) from it; our melee
    # units' chases of its missile units last 13 s (median), an approacher ends in melee with an AI unit 80 % (with
    # the AI lord 37 %); ai_like without the guard (it took them at 45-50 m, its lord at 25 m): 31 s, 62 %, 20 %;
    # with the guard and the rules above (tmp/old-build/archers): 17 s, 69 %, 21 %
    guard_m: float = 80.0         # 0: off
    guard_lord_m: float = 90.0
    guard_unit_m: float = 100.0
    guard_closing: float = 0.5
    flee_straight: bool = False   # a missile unit out of melee steps back straight away from the enemy (False: away
    #                               from it and back, towards its own side)
    # The pursuit: a melee unit (not the lord) whose attack target routs keeps attacking it - a fixed draw per (battle
    # row, unit, router) below pursue_share of the nearest OTHER standing enemy's distance - for a fixed exponential
    # time of mean pursue_mean_s from the rout's start (another draw), while the router stays within pursue_drop_m of
    # it (centre to centre); else it takes a new target as before. tmp/old-build/routgap/ai_chase.py, ai_chase2.py (all fair
    # recordings, the game AI's 2,587 melee units whose melee target routed): still on the router at +5 / +10 / +15 s
    # 0.26 / 0.21 / 0.17 (from +5 s about 4 % give up a second: mean 24 s); at +5 s by the nearest other standing enemy
    # within 30 / 30-60 / 60-100 / beyond 100 m 0.16 / 0.20 / 0.24 / 0.61 (1,054 / 702 / 419 / 412 routs); the router
    # 12-14 m from its chaser (median) through the first 25 s of a chase; 858 chases of 3 s or more given up with the
    # router alive and routing at 10 / 15 / 25 / 41 m (p25 / 50 / 75 / 90): pursue_drop_m 40 (~p90). ai_like before:
    # 0.12 / 0.04 / 0.01 at +5 / +8 / +15 s (the twin of the 8 it3 gate battles, tmp/old-build/routgap/auto_pursue.py; the
    # game there 0.27 / 0.26 / 0.21). pursue_drop_m 0: off.
    pursue_share: tuple = ((30.0, 0.16), (60.0, 0.20), (100.0, 0.24), (BIG, 0.61))
    pursue_mean_s: float = 24.0
    pursue_drop_m: float = 40.0
    # ai_game.approach (sim/config/sim.json; sim/evidence/ai_approach). New fields go here, at the end (positional
    # construction keeps its meaning).
    step_beyond: tuple = ()       # with step_around: the line's own march point (the infantry's advance at the enemy,
    #                               not a post, a flank point or a withdrawal) on 'cannot stand' ground goes first to
    #                               the first free point further along the same way inside the field (these shares of
    #                               the way), the detour (sim/detour.py) walking round the ground on the way; then
    #                               AROUND; none free: the nearest free point short of it on the way (STEP_SHORT), else
    #                               the unit holds where it stands. Every other order: AROUND as before. (): off
    wait_all: bool = False        # start_wait_s holds every standing unit of the side out of melee (shooters and the
    #                               lord too), not only the melee line's moves. False: as before
    endgame_shooters: bool = False  # when own melee line is completely gone (~has_line), attacking/active shooters
    #                                 advance into firing range instead of freezing behind an empty line's post


_ARANGE_CACHE = {}
_EYE_CACHE = {}
_FRAMES_CACHE = {}
_BOUNDS_CACHE = {}
_COMPILED_SCRIPTS = {}


def _bounds_tensor_cached(val, dev, dt):
    fval = float(val)
    key = (dev, dt, fval)
    t = _BOUNDS_CACHE.get(key)
    if t is None:
        if len(_BOUNDS_CACHE) >= 128:
            _BOUNDS_CACHE.clear()
        with torch.inference_mode(False):
            t = torch.tensor(fval, device=dev, dtype=dt)
        _BOUNDS_CACHE[key] = t
    return t


def _arange_cached(n, device):
    key = (device, n)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.arange(n, device=device)
        _ARANGE_CACHE[key] = t
    return t


def _eye_cached(n, device):
    key = (device, n)
    t = _EYE_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False):
            t = torch.eye(n, dtype=torch.bool, device=device)[None]
        _EYE_CACHE[key] = t
    return t


def _frames_tab_cached(dev):
    from sim import terrain
    n_maps = max(len(terrain._MAPS), 1)
    key = (dev, terrain._FRAMES_VERSION, n_maps)
    tab = _FRAMES_CACHE.get(key)
    if tab is None:
        with torch.inference_mode(False):
            tab = torch.tensor(
                [terrain.FRAMES.get(k, (0.0, 0.0, 0.0, 0.0)) for k in range(n_maps)],
                device=dev,
                dtype=torch.float32,
            )
        _FRAMES_CACHE[key] = tab
    return tab


def _centroid(x, z, mask):
    w = mask.float()
    n = w.sum(1).clamp(min=1)
    return (x * w).sum(1) / n, (z * w).sum(1) / n


def _ids(ids, B, device):
    """[B] the battles' ids for the hash draws (the state's `row`: the same in any batch; None: the rows)."""
    return _arange_cached(B, device) if ids is None else ids.long()


def _pick_uniform_at(B, N, j, device, salt=12345, ids=None):
    """[B, N] exact pick_uniform hash evaluated ONLY at enemy slot j [B, N] (avoids N x wasted [B, N, N] hash)."""
    b = _ids(ids, B, device)[:, None]
    i = _arange_cached(N, device)[None, :]
    h = (b * 1000003 + i * 7919 + j.long() * 104729 + salt) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h = ((h ^ (h >> 16)) * 668265263) & 0x7FFFFFFF
    h = h ^ (h >> 15)
    return ((h & 0xFFFFFF).float() + 0.5) / float(1 << 24)


def pick_uniform(B, N, device, salt=12345, ids=None):
    """[B, N, N] a fixed uniform (0, 1) draw per (battle id, unit, enemy slot): an integer hash, the same
    every step (no flip-flop between steps, nothing random to replay; a restarted row puts other units in
    the slots). Another salt: an independent draw. ids [B]: the battles' ids (st.u["row"][:, 0]: a battle draws
    the same whatever batch it runs in; None: the rows)."""
    b = _ids(ids, B, device)[:, None, None]
    ar = _arange_cached(N, device)
    i = ar[None, :, None]
    j = ar[None, None, :]
    h = (b * 1000003 + i * 7919 + j * 104729 + salt) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h = ((h ^ (h >> 16)) * 668265263) & 0x7FFFFFFF
    h = h ^ (h >> 15)
    return ((h & 0xFFFFFF).float() + 0.5) / float(1 << 24)


def battle_ids(st):
    """[B] the battles' ids for the hash draws: the state's `row` (None for a state without it: the rows)."""
    return st.u["row"][:, 0] if "row" in st.u else None


def pick_noise(B, N, device, ids=None):
    """[B, N, N] a fixed standard Gumbel draw per (battle id, unit, enemy slot) (pick_uniform)."""
    return -torch.log(-torch.log(pick_uniform(B, N, device, ids=ids)))


def tick_uniform(B, N, k, device, salt=24680, ids=None):
    """[B, N] a uniform (0, 1) draw per (battle id, unit, period k [B] (an integer)): pick_uniform's hash with the
    period in the enemy slot's place - the same within a period, a new one in the next."""
    b = _ids(ids, B, device)[:, None]
    i = _arange_cached(N, device)[None, :]
    h = (b * 1000003 + i * 7919 + k.long()[:, None] * 104729 + salt) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0x7FFFFFFF
    h = ((h ^ (h >> 16)) * 668265263) & 0x7FFFFFFF
    h = h ^ (h >> 15)
    return ((h & 0xFFFFFF).float() + 0.5) / float(1 << 24)


def lord_or_other(st, p, free_shooter, foe, lord, fighting, d, ld, li):
    """(mask [B, N], target [B, N]): the attack orders of free missile units (Line lord_share, lord_redraw_s): with
    the enemy lord within range, on him by the period's draw below the share (him the nearest standing enemy /
    another nearer), else on the kept target (the attack order's, standing and within reach, not the lord), else on
    the nearest other enemy in range that is in melee, else the nearest other in range (none: no order); without the
    lord in range, on the kept target (none: no order, fire at will)."""
    u = st.u
    rng = u["range"]
    reach = rng + float(p.fire_move_reach_m) * (u["direct"] & u["fire_move"]).float()
    cur = u["order_target"].clamp(min=0)
    cur_ok = (free_shooter & (u["order_kind"] == O.ATTACK) & (u["order_target"] >= 0)
              & foe.gather(2, cur[:, :, None]).squeeze(2) & (d.gather(2, cur[:, :, None]).squeeze(2) <= reach))
    cur_other = cur_ok & ~lord.gather(1, cur)
    in_reach = free_shooter & (ld <= rng)
    d_foe = torch.where(foe, d, torch.full_like(d, BIG))
    lord_nearest = ld <= d_foe.min(2).values
    share = torch.where(lord_nearest, torch.full_like(ld, float(p.lord_share[0])),
                        torch.full_like(ld, float(p.lord_share[1])))
    period = torch.floor(st.t / max(float(p.lord_redraw_s), 1e-6))
    on_lord = tick_uniform(st.B, st.N, period, ld.device, ids=battle_ids(st)) < share
    other = foe & ~lord[:, None, :] & (d <= rng[:, :, None])
    od_m = torch.where(other & fighting[:, None, :], d, torch.full_like(d, BIG)).min(2)
    od_a = torch.where(other, d, torch.full_like(d, BIG)).min(2)
    alt = torch.where(od_m.values < BIG, od_m.indices, od_a.indices)
    has_alt = od_a.values < BIG
    alt = torch.where(cur_other, cur, alt)
    has_alt = has_alt | cur_other
    mask = (in_reach & (on_lord | has_alt)) | (~in_reach & cur_other)
    return mask, torch.where(in_reach & (on_lord | ~has_alt), li, alt)


def _side_mask(side, sides):
    """[B, N] bool mask for active sides, or None when both sides (1, 2) are active."""
    if 1 in sides and 2 in sides:
        return None
    if len(sides) == 1:
        return side == sides[0]
    m = torch.zeros_like(side, dtype=torch.bool)
    for s in sides:
        m = m | (side == s)
    return m


def lap_shift(st, p, fx, fz, cx, cz, line, foe, missile, lord, sides=(1, 2)):
    """[B, N] the shift aside (m, along the side's left (-fz, fx)) that takes a unit of the line to its place
    in a line lapping the enemy's line (its melee units, else all its standing units) by p.overlap_m at both
    ends: each line unit keeps its share of the way along its line, the line at most p.lap_space_m between
    neighbouring centres; 0 for other units, a line of one unit or one narrower than 5 m, no enemy."""
    u = st.u
    x, z, side = u["x"], u["z"], u["side"]
    lx, lz = -fz, fx
    lat = (x - cx) * lx + (z - cz) * lz                         # across the side's forward, from its centre
    elat = (x[:, None, :] - cx[:, :, None]) * lx[:, :, None] + (z[:, None, :] - cz[:, :, None]) * lz[:, :, None]
    eb = foe & ~(missile | lord)[:, None, :]
    eb = torch.where(eb.any(2, keepdim=True), eb, foe)
    has_e = eb.any(2)
    elo = torch.where(eb, elat, torch.full_like(elat, BIG)).min(2).values
    ehi = torch.where(eb, elat, torch.full_like(elat, -BIG)).max(2).values
    lo, hi, n = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
    for s in sides:
        mine = side == s
        ln = line & mine
        lo = torch.where(mine, torch.where(ln, lat, torch.full_like(lat, BIG)).min(1, keepdim=True).values, lo)
        hi = torch.where(mine, torch.where(ln, lat, torch.full_like(lat, -BIG)).max(1, keepdim=True).values, hi)
        n = torch.where(mine, ln.sum(1, keepdim=True).to(x.dtype), n)
    ok = line & has_e & (n >= 2) & (hi - lo >= 5.0)
    lo, hi = torch.where(ok, lo, torch.zeros_like(lo)), torch.where(ok, hi, torch.ones_like(hi))
    elo, ehi = torch.where(ok, elo, lo), torch.where(ok, ehi, hi)
    out_lo = (lo - (elo - p.overlap_m)).clamp(min=0.0)          # how far each end has to go out
    out_hi = ((ehi + p.overlap_m) - hi).clamp(min=0.0)
    room = ((n - 1) * p.lap_space_m - (hi - lo)).clamp(min=0.0)
    k = (room / (out_lo + out_hi).clamp(min=1e-6)).clamp(max=1.0)
    dlo, dhi = lo - out_lo * k, hi + out_hi * k
    frac = (lat - lo) / (hi - lo)
    return torch.where(ok, dlo + frac * (dhi - dlo) - lat, torch.zeros_like(lat))


def _ai_like_core(
    p, sides,
    bounds,
    t, attacker_b,
    side, x, z, men, gone, r, hid,
    u_range, u_a, u_lord, u_m, u_k, u_w, u_b, u_width,
    order_kind, order_target, target_u, ox, oz,
    direct, fire_move, rout_s, contact_s, vx, vz, hp, u_run,
    ids,
    counter_m_t, join_m_t, aac_t,
    ar_n, eye_n,
    terr_id, tpx, tpz, tpr, tcos, tsin,
    blk_grid, g_R, g_C, g_X0, g_Z0, g_S, frames_tab,
    around_shares, around_sides, around_k_idx,
    march_shares, march_sides, march_is_last, march_k_idx,
):
    B, N = x.shape[0], x.shape[1]
    dev = x.device
    dt = x.dtype
    s_mask = _side_mask(side, sides)
    alive = (side > 0) & (men > 0) & ~gone
    standing = alive & ~r
    seen = (~hid) if hid is not None else torch.ones_like(standing)
    dx = x[:, None, :] - x[:, :, None]                         # [b, i, j]: from i to j
    dz = z[:, None, :] - z[:, :, None]
    d = torch.sqrt(dx * dx + dz * dz)
    foe = (side[:, :, None] != side[:, None, :]) & (side[:, :, None] > 0) & (standing & seen)[:, None, :]
    d_foe = torch.where(foe, d, BIG)
    near_d = d_foe.min(2).values
    has = near_d < BIG
    missile = (u_range > 0) & (u_a > 0)
    lord = u_lord
    body = standing & ~lord
    line = body & ~missile
    attacker = side == attacker_b[:, None]
    fighting = u_m & standing

    # The side's forward (its line's centre to the enemy's centre), the line's centre, per unit.
    fx, fz, cx, cz = (torch.zeros_like(x) for _ in range(4))
    side_fought = torch.zeros_like(standing)                   # own melee units have killed (the fight began)
    melee_kills = alive & ~missile & ~lord & (u_k > 0)
    has_line = torch.zeros_like(standing)
    has_missile = torch.zeros_like(standing)
    has_body = torch.zeros_like(standing)
    threat = torch.zeros_like(d, dtype=torch.bool)             # [b, i, j]: j threatens a missile unit of i's side
    near_missile = (missile & standing & ~fighting)[:, :, None] & foe & (d <= p.cover_m)
    for s in sides:
        mine = side == s
        ref = line & mine
        ref = torch.where(ref.any(1, keepdim=True), ref, body & mine)
        ref = torch.where(ref.any(1, keepdim=True), ref, standing & mine)
        ox_c, oz_c = _centroid(x, z, ref)
        ex, ez = _centroid(x, z, standing & seen & (side == 3 - s))
        vx_s, vz_s = ex - ox_c, ez - oz_c
        n_s = torch.sqrt(vx_s * vx_s + vz_s * vz_s).clamp(min=1e-6)
        fx = torch.where(mine, (vx_s / n_s)[:, None], fx)
        fz = torch.where(mine, (vz_s / n_s)[:, None], fz)
        cx = torch.where(mine, ox_c[:, None], cx)
        cz = torch.where(mine, oz_c[:, None], cz)
        side_fought = torch.where(mine, ((fighting | melee_kills) & mine).any(1, keepdim=True), side_fought)
        has_line = torch.where(mine, (line & mine).any(1, keepdim=True), has_line)
        has_missile = torch.where(mine, (missile & standing & mine).any(1, keepdim=True), has_missile)
        has_body = torch.where(mine, (body & mine).any(1, keepdim=True), has_body)
        thr = (near_missile & mine[:, :, None]).any(1)          # [b, j]
        threat = threat | (mine[:, :, None] & thr[:, None, :])
    ahead = (x - cx) * fx + (z - cz) * fz                     # along forward, from the line's centre

    # Melee targets: the game AI's choice.
    e_fight = fighting[:, None, :].float()
    e_missile = missile[:, None, :].float()
    same = (side[:, :, None] == side[:, None, :]) & (side[:, :, None] > 0)
    eye = eye_n
    on = ((order_kind == O.ATTACK) & (order_target >= 0)) | (fighting & (target_u >= 0))
    on_j = torch.where(order_kind == O.ATTACK, order_target, target_u).clamp(min=0)
    att = torch.zeros_like(d).scatter(2, on_j[:, :, None], on[:, :, None].float())        # [b, i', j]: i' is on j
    taken = torch.bmm((same & ~eye & standing[:, None, :]).float(), att).clamp(max=3.0)   # [b, i, j]
    own_fight = same & ~eye & fighting[:, None, :] & (d <= 40.0)
    crowded = own_fight.any(2)                                 # [b, i]: an own fight within 40 m
    cos_ahead = (dx * fx[:, :, None] + dz * fz[:, :, None]) / d.clamp(min=1e-6)
    score = (d_foe - p.engaged_bonus_m * e_fight + p.crowd_m * (crowded[:, :, None].float() * e_fight)
             - p.missile_bonus_m * e_missile - p.cover_bonus_m * threat.float()
             + p.lord_penalty_m * (~lord[:, :, None] & lord[:, None, :]).float() + p.taken_m * taken - p.ahead_bonus_m * cos_ahead
             + p.wavering_m * u_w[:, None, :].float())
    if p.pick_noise_m > 0:
        b_id = (torch.arange(B, device=dev) if ids is None else ids.long())[:, None, None]
        i_id = ar_n[None, :, None]
        j_id = ar_n[None, None, :]
        h_n = (b_id * 1000003 + i_id * 7919 + j_id * 104729 + 12345) & 0x7FFFFFFF
        h_n = ((h_n ^ (h_n >> 13)) * 1274126177) & 0x7FFFFFFF
        h_n = ((h_n ^ (h_n >> 16)) * 668265263) & 0x7FFFFFFF
        h_n = h_n ^ (h_n >> 15)
        u_n = ((h_n & 0xFFFFFF).float() + 0.5) / float(1 << 24)
        score = score - p.pick_noise_m * (-torch.log(-torch.log(u_n)))
    score = torch.where(foe, score, BIG)
    best_sc, best = score.min(2)
    cur = order_target.clamp(min=0)
    cur_ok = (order_kind == O.ATTACK) & (order_target >= 0) & foe.gather(2, cur[:, :, None]).squeeze(2)
    cur_sc = score.gather(2, cur[:, :, None]).squeeze(2)
    tgt = torch.where(cur_ok & (cur_sc <= best_sc + p.switch_m), cur, best)
    opp = target_u.clamp(min=0)                                # the enemy a unit fights now
    opp_ok = fighting & (target_u >= 0) & foe.gather(2, opp[:, :, None]).squeeze(2)
    tgt = torch.where(opp_ok, opp, tgt)
    tgt_d = d_foe.gather(2, tgt[:, :, None]).squeeze(2)
    t_wavers = u_w.gather(1, tgt)
    t_threat = threat.gather(2, tgt[:, :, None]).squeeze(2)

    if counter_m_t is not None:
        trigger = torch.where(attacker, p.charge_m, counter_m_t)
    else:
        trigger = torch.where(attacker, p.charge_m, p.counter_m)
    trigger = torch.where(t_wavers, trigger.clamp(min=p.shaken_m), trigger)
    if join_m_t is not None:
        trigger = torch.where(side_fought | t_threat, torch.maximum(trigger, join_m_t), trigger)
    else:
        trigger = torch.where(side_fought | t_threat, trigger.clamp(min=p.join_m), trigger)
    trigger = torch.where(cur_ok | fighting, BIG, trigger)
    lone_lord = lord & standing & ~has_body
    charge = (line | lone_lord) & has & (tgt_d <= trigger)

    if aac_t is not None:
        advance_side = attacker | (~has_missile & p.advance_without_missiles) | (side_fought & aac_t)
    else:
        advance_side = attacker | (~has_missile & p.advance_without_missiles) | (side_fought & p.advance_after_contact)
    # The march: a unit more than slack_m ahead of its line's rearmost free melee unit waits.
    free_line = line & ~fighting & ~cur_ok
    rear = torch.where(free_line, ahead, BIG)
    rear_s = torch.zeros_like(ahead)
    for s in sides:
        mine = side == s
        r_s = torch.where(mine, rear, BIG).min(1, keepdim=True).values
        rear_s = torch.where(mine, torch.where(r_s < BIG, r_s, 0.0), rear_s)
    behind = (ahead - rear_s <= p.slack_m) | side_fought
    kind = torch.full((B, N), O.HOLD, dtype=torch.int64, device=dev)
    tx = x.clone()
    tz = z.clone()
    target = torch.full((B, N), -1, dtype=torch.int64, device=dev)
    run = torch.zeros((B, N), dtype=torch.bool, device=dev)
    march = torch.zeros_like(standing)

    def put(mask, k, px=None, pz=None, tg=None, r_val=False):
        nonlocal kind, tx, tz, target, run, march
        march = march & ~mask
        kind = torch.where(mask, k, kind)
        if px is not None:
            tx, tz = torch.where(mask, px, tx), torch.where(mask, pz, tz)
        if tg is not None:
            target = torch.where(mask, tg, target)
        run = torch.where(mask, r_val, run)

    fwd_x, fwd_z = x + fx * p.step_m, z + fz * p.step_m
    walk = (line | lone_lord) & has & ~charge & advance_side & behind
    put(walk, O.MOVE, fwd_x, fwd_z, r_val=p.advance_run)
    march = walk & line
    if p.overlap_m > 0:
        lx_l, lz_l = -fz, fx
        lat_l = (x - cx) * lx_l + (z - cz) * lz_l
        elat = (x[:, None, :] - cx[:, :, None]) * lx_l[:, :, None] + (z[:, None, :] - cz[:, :, None]) * lz_l[:, :, None]
        eb = foe & ~(missile | lord)[:, None, :]
        eb = torch.where(eb.any(2, keepdim=True), eb, foe)
        has_e = eb.any(2)
        elo = torch.where(eb, elat, BIG).min(2).values
        ehi = torch.where(eb, elat, -BIG).max(2).values
        lo, hi, n_l = torch.zeros_like(x), torch.zeros_like(x), torch.zeros_like(x)
        for s in sides:
            mine = side == s
            ln = line & mine
            lo = torch.where(mine, torch.where(ln, lat_l, BIG).min(1, keepdim=True).values, lo)
            hi = torch.where(mine, torch.where(ln, lat_l, -BIG).max(1, keepdim=True).values, hi)
            n_l = torch.where(mine, ln.sum(1, keepdim=True).to(dt), n_l)
        ok_l = line & has_e & (n_l >= 2) & (hi - lo >= 5.0)
        lo, hi = torch.where(ok_l, lo, 0.0), torch.where(ok_l, hi, 1.0)
        elo, ehi = torch.where(ok_l, elo, lo), torch.where(ok_l, ehi, hi)
        out_lo = (lo - (elo - p.overlap_m)).clamp(min=0.0)
        out_hi = ((ehi + p.overlap_m) - hi).clamp(min=0.0)
        room = ((n_l - 1) * p.lap_space_m - (hi - lo)).clamp(min=0.0)
        k_l = (room / (out_lo + out_hi).clamp(min=1e-6)).clamp(max=1.0)
        dlo, dhi = lo - out_lo * k_l, hi + out_hi * k_l
        frac = (lat_l - lo) / (hi - lo)
        shift = torch.where(ok_l, dlo + frac * (dhi - dlo) - lat_l, 0.0)
        free = line & has & ~charge & ~fighting & ~cur_ok & ~side_fought
        sh = shift.clamp(-p.step_m / 2, p.step_m / 2)
        put(walk & free, O.MOVE, fwd_x - fz * sh, fwd_z + fx * sh, r_val=p.advance_run)
        march = march | (walk & free & line)
        side_step = free & ~walk & (shift.abs() > 3.0)
        sh = shift.clamp(-8.0, 8.0)
        put(side_step, O.MOVE, x - fz * sh, z + fx * sh, r_val=False)
    put(charge, O.ATTACK, tg=tgt, r_val=True)
    if p.flank_m > 0:
        bj = torch.deg2rad(u_b)
        rx, rz = torch.cos(bj), -torch.sin(bj)
        hx, hz = torch.sin(bj), torch.cos(bj)
        off = u_width / 2 + p.flank_m
        bx, bz = x - hx * p.wrap_back_m, z - hz * p.wrap_back_m
        p1x, p1z = (bx + rx * off).gather(1, tgt), (bz + rz * off).gather(1, tgt)
        p2x, p2z = (bx - rx * off).gather(1, tgt), (bz - rz * off).gather(1, tgt)
        d1 = torch.sqrt((p1x - x) ** 2 + (p1z - z) ** 2)
        d2 = torch.sqrt((p2x - x) ** 2 + (p2z - z) ** 2)
        gx, gz = torch.where(d1 <= d2, p1x, p2x), torch.where(d1 <= d2, p1z, p2z)
        vx_, vz_ = x - x.gather(1, tgt), z - z.gather(1, tgt)
        cos_off = (vx_ * hx.gather(1, tgt) + vz_ * hz.gather(1, tgt)) / torch.sqrt(vx_ * vx_ + vz_ * vz_).clamp(min=1e-6)
        behind_it = cos_off <= math.cos(math.radians(p.wrap_deg))
        via = (charge & ~fighting & fighting.gather(1, tgt) & (torch.minimum(d1, d2) > 8.0) & (tgt_d > p.flank_m)
               & ~behind_it)
        put(via, O.MOVE, gx, gz, r_val=True)

    if p.pursue_drop_m > 0:
        # Exact pick_uniform hash evaluated ONLY at j = ot (N x faster than [B, N, N] gather).
        ot = order_target.clamp(min=0)
        enemy_t = (side.gather(1, ot) != side) & (side.gather(1, ot) > 0)
        on_router = ((order_kind == O.ATTACK) & (order_target >= 0) & enemy_t
                     & alive.gather(1, ot) & r.gather(1, ot))
        rd = d.gather(2, ot[:, :, None]).squeeze(2)
        share = torch.full_like(near_d, float(p.pursue_share[-1][1]))
        for lim, sh in reversed(p.pursue_share[:-1]):
            share = torch.where(near_d <= lim, float(sh), share)
        b_p = (torch.arange(B, device=dev) if ids is None else ids.long())[:, None]
        i_p = ar_n[None, :]
        h_d = (b_p * 1000003 + i_p * 7919 + ot.long() * 104729 + 54321) & 0x7FFFFFFF
        h_d = ((h_d ^ (h_d >> 13)) * 1274126177) & 0x7FFFFFFF
        h_d = ((h_d ^ (h_d >> 16)) * 668265263) & 0x7FFFFFFF
        h_d = h_d ^ (h_d >> 15)
        draw = ((h_d & 0xFFFFFF).float() + 0.5) / float(1 << 24)
        h_l = (b_p * 1000003 + i_p * 7919 + ot.long() * 104729 + 98765) & 0x7FFFFFFF
        h_l = ((h_l ^ (h_l >> 13)) * 1274126177) & 0x7FFFFFFF
        h_l = ((h_l ^ (h_l >> 16)) * 668265263) & 0x7FFFFFFF
        h_l = h_l ^ (h_l >> 15)
        life = -p.pursue_mean_s * torch.log(((h_l & 0xFFFFFF).float() + 0.5) / float(1 << 24))
        pursue = (line & on_router & ~opp_ok & (rd <= p.pursue_drop_m) & (draw < share)
                  & (rout_s.gather(1, ot) < life))
        put(pursue, O.ATTACK, tg=ot, r_val=True)

    # Missile units
    shooter = missile & standing & ~lord
    aim = lord if p.lord_in_melee else lord & ~fighting
    lord_d = torch.where(foe & aim[:, None, :], d, BIG)
    ld, li = lord_d.min(2)
    closer = shooter & has & ~fighting & advance_side & behind & (near_d > p.missile_stop * u_range)
    if p.missile_post_m > 0:
        hold_post = (side_fought & has_line & (ahead >= -p.missile_post_m)) if p.endgame_shooters else (side_fought & (ahead >= -p.missile_post_m))
        closer = closer & ~hold_post
    put(closer, O.MOVE, fwd_x, fwd_z, r_val=p.advance_run)
    if p.flank_post_m > 0:
        lx, lz = -fz, fx
        lat = (x - cx) * lx + (z - cz) * lz
        half = torch.zeros_like(x)
        for s in sides:
            mine = side == s
            h = torch.where(line & mine, lat.abs(), 0.0).max(1, keepdim=True).values
            half = torch.where(mine, h, half)
        off = torch.where(lat >= 0, half + p.flank_post_m, -(half + p.flank_post_m))
        px, pz = cx + lx * off - fx * p.flank_back_m, cz + lz * off - fz * p.flank_back_m
        skirm = shooter & direct & fire_move & ~fighting & has_line
        away = torch.sqrt((px - x) ** 2 + (pz - z) ** 2) > 8.0
        put(skirm & away, O.MOVE, px, pz, r_val=p.advance_run)
        put(skirm & ~away, O.HOLD, x, z)
    if p.focus_lord:
        free_shooter = shooter & ~fighting
        reach = u_range + float(p.fire_move_reach_m) * (direct & fire_move).float()
        cur_ok_s = (free_shooter & (order_kind == O.ATTACK) & (order_target >= 0)
                    & foe.gather(2, cur[:, :, None]).squeeze(2) & (d.gather(2, cur[:, :, None]).squeeze(2) <= reach))
        cur_other = cur_ok_s & ~lord.gather(1, cur)
        in_reach = free_shooter & (ld <= u_range)
        lord_nearest = ld <= near_d
        share_l = torch.where(lord_nearest, float(p.lord_share[0]), float(p.lord_share[1]))
        period = torch.floor(t / max(float(p.lord_redraw_s), 1e-6))
        b_t = (torch.arange(B, device=dev) if ids is None else ids.long())[:, None]
        i_t = ar_n[None, :]
        h_t = (b_t * 1000003 + i_t * 7919 + period.long()[:, None] * 104729 + 24680) & 0x7FFFFFFF
        h_t = ((h_t ^ (h_t >> 13)) * 1274126177) & 0x7FFFFFFF
        h_t = ((h_t ^ (h_t >> 16)) * 668265263) & 0x7FFFFFFF
        h_t = h_t ^ (h_t >> 15)
        on_lord = (((h_t & 0xFFFFFF).float() + 0.5) / float(1 << 24)) < share_l
        other = foe & ~lord[:, None, :] & (d <= u_range[:, :, None])
        od_m = torch.where(other & fighting[:, None, :], d, BIG).min(2)
        od_a = torch.where(other, d, BIG).min(2)
        alt = torch.where(od_m.values < BIG, od_m.indices, od_a.indices)
        has_alt = od_a.values < BIG
        alt = torch.where(cur_other, cur, alt)
        has_alt = has_alt | cur_other
        go = (in_reach & (on_lord | has_alt)) | (~in_reach & cur_other)
        tg_lo = torch.where(in_reach & (on_lord | ~has_alt), li, alt)
        put(go, O.ATTACK, tg=tg_lo)
    melee_foe = foe & ~missile[:, None, :] & ~fighting[:, None, :]
    if p.skirmish_targeted:
        me = ar_n[None, :, None]
        on_me = (order_kind[:, None, :] == O.ATTACK) & (order_target[:, None, :] == me)
        clos_j = -(vx[:, None, :] * dx + vz[:, None, :] * dz) / d.clamp(min=1e-6)
        melee_foe = melee_foe & on_me & (clos_j >= p.guard_closing)
    md, mi = torch.where(melee_foe, d, BIG).min(2)
    opp_i = torch.where(opp_ok, opp, d_foe.min(2).indices)
    from_i = torch.where(fighting, opp_i, mi)
    ax, az = x - x.gather(1, from_i), z - z.gather(1, from_i)
    an = torch.sqrt(ax * ax + az * az).clamp(min=1e-6)
    wx, wz = ax / an - fx, az / an - fz
    if p.flee_straight:
        wx, wz = torch.where(fighting, wx, ax / an), torch.where(fighting, wz, az / an)
    wn = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
    wx, wz = torch.where(wn > 1e-3, wx / wn, -fx), torch.where(wn > 1e-3, wz / wn, -fz)
    if p.skirmish_targeted:
        left = torch.sqrt((ox - x) ** 2 + (oz - z) ** 2)
        hopping = (shooter & ~fighting & (order_kind == O.WITHDRAW) & (contact_s <= 0)
                   & (left > 2.0) & (left <= p.hop_m + 1.0))
        put(hopping, O.WITHDRAW, ox, oz, r_val=True)
        put(shooter & ~fighting & ~hopping & (md <= p.targeted_m), O.WITHDRAW, x + wx * p.hop_m, z + wz * p.hop_m,
            r_val=True)
        put(shooter & fighting & (contact_s < p.escape_s), O.WITHDRAW, x + wx * p.withdraw_m,
            z + wz * p.withdraw_m, r_val=True)
    else:
        back = shooter & ((~fighting & (md <= p.skirmish_m)) | (fighting & (contact_s < p.escape_s)))
        put(back, O.WITHDRAW, x + wx * p.withdraw_m, z + wz * p.withdraw_m, r_val=True)

    # The lord
    the_lord = lord & standing & ~lone_lord
    back_l = torch.where(side_fought, p.lord_back_after_m, p.lord_back_m)
    post_x, post_z = cx - fx * back_l, cz - fz * back_l
    far = torch.sqrt((post_x - x) ** 2 + (post_z - z) ** 2) > 8.0
    put(the_lord & far & ~fighting, O.MOVE, post_x, post_z, r_val=p.advance_run)
    going = line & (charge | cur_ok | fighting)
    line_goes = torch.zeros_like(standing)
    for s in sides:
        mine = side == s
        line_goes = torch.where(mine, (going & mine).any(1, keepdim=True), line_goes)
    busy = torch.where(foe & (fighting[:, None, :] | fighting[:, :, None]), d, BIG)
    bd, bi = busy.min(2)
    join = the_lord & ((bd <= p.lord_join_m) | (line_goes & (tgt_d <= p.lord_charge_m)) | cur_ok)
    put(join, O.ATTACK, tg=torch.where(bd <= p.lord_join_m, bi, tgt), r_val=True)
    hurt = the_lord & fighting & (hp < p.lord_retreat_hp) & has_line
    put(hurt, O.WITHDRAW, post_x - fx * p.lord_back_m, post_z - fz * p.lord_back_m, r_val=True)

    if p.guard_m > 0:
        dn = d.clamp(min=1e-6)
        clos = -(vx[:, None, :] * dx + vz[:, None, :] * dz) / dn
        raider = standing & ~missile & ~fighting
        thr = foe & (shooter & ~fighting)[:, :, None] & raider[:, None, :] & (d <= p.guard_m) & (clos >= p.guard_closing)
        may = foe & thr.any(1)[:, None, :]
        gd, gi = torch.where(may, d, BIG).min(2)
        lord_go = the_lord & ~fighting & (hp >= p.lord_retreat_hp) & side_fought & (gd <= p.guard_lord_m)
        free_line = line & ~fighting & side_fought
        dl = torch.where(may & free_line[:, :, None], d, BIG)
        nearest_i = dl.min(1).indices
        pick = torch.zeros_like(may).scatter(1, nearest_i[:, None, :], True) & (dl <= p.guard_unit_m)
        ud, ui = torch.where(pick, d, BIG).min(2)
        unit_go = free_line & (ud <= p.guard_unit_m)
        put(lord_go, O.ATTACK, tg=gi, r_val=True)
        put(unit_go, O.ATTACK, tg=ui, r_val=True)

    ok = standing & has
    if s_mask is not None:
        ok = ok & s_mask
    kind = torch.where(ok | (kind == O.HOLD), kind, O.HOLD)
    target = torch.where(kind == O.ATTACK, target, -1)
    wait_all = getattr(p, "wait_all", False)
    beyond = getattr(p, "step_beyond", ())
    if p.start_wait_s > 0:
        if wait_all:
            fwd = (tx - x) * fx + (tz - z) * fz > 0
            wait = ((t[:, None] < p.start_wait_s) & standing & ~fighting
                    & (((kind == O.MOVE) & fwd) | ((kind == O.ATTACK) & ~missile)))
            target = torch.where(wait, -1, target)
        else:
            wait = (t[:, None] < p.start_wait_s) & line & (kind == O.MOVE) & ~fighting
        kind = torch.where(wait, O.HOLD, kind)
        tx, tz = torch.where(wait, x, tx), torch.where(wait, z, tz)
    if p.fast_free:
        go_s = max(p.fast_go_s, p.start_wait_s) if wait_all else p.fast_go_s
        fast = line & (u_run >= p.fast_run_ms) & standing & has & (t[:, None] >= go_s)
        if s_mask is not None:
            fast = fast & s_mask
        fast = fast & ~((kind == O.ATTACK) & (target >= 0)) & ~(kind == O.WITHDRAW)
        ni = d_foe.argmin(2)
        kind = torch.where(fast, O.ATTACK, kind)
        target = torch.where(fast, ni, target)
        run = run | fast
    if blk_grid is not None:
        Rm, Cm = blk_grid.shape[1], blk_grid.shape[2]
        blk_flat = blk_grid.reshape(-1)
        around_K = len(AROUND)
        if p.step_around and beyond:
            mv = march & (kind == O.MOVE)
            march_K = len(beyond) + around_K + len(STEP_SHORT)
            kind, tx, tz = _march_and_around_core(
                blk_flat, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, frames_tab,
                terr_id, tpx, tpz, tpr, tcos, tsin,
                kind, x, z, tx, tz, ox, oz, order_kind, mv, bounds,
                march_shares, march_sides, march_is_last, march_k_idx, march_K,
                len(beyond), around_k_idx, around_K,
            )
        elif p.step_around:
            tx, tz = _around_core(
                blk_flat, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S,
                terr_id, tpx, tpz, tcos, tsin,
                kind, x, z, tx, tz,
                around_shares, around_sides, around_k_idx, around_K,
            )
    return kind, tx, tz, target, run & ((kind == O.ATTACK) | (kind == O.MOVE) | (kind == O.WITHDRAW))


def ai_like(st, p=Line(), sides=(1, 2), *, counter_m=None, join_m=None, advance_after_contact=None):
    """Orders [B, N] of the game-like line for `sides` (default both `(1, 2)`; see Line).
    Optional per-battle tensor overrides (`counter_m`, `join_m`, `advance_after_contact`, shape [B] or [B, 1])
    let mixed batches merge `ai_train`, `ai_defend_hold`, and `flank_hunter` base into a single call."""
    u = st.u
    x = u["x"]
    dev = x.device
    dt = x.dtype
    B, N = st.B, st.N
    sides_t = tuple(sides)
    hid = u["hid"] if "hid" in u else None
    ids = u["row"][:, 0] if "row" in u else None
    cm_t = None if counter_m is None else (counter_m if counter_m.dim() == 2 else counter_m[:, None]).to(device=dev, dtype=dt)
    jm_t = None if join_m is None else (join_m if join_m.dim() == 2 else join_m[:, None]).to(device=dev, dtype=dt)
    aac_t = None if advance_after_contact is None else (advance_after_contact if advance_after_contact.dim() == 2 else advance_after_contact[:, None]).to(device=dev, dtype=torch.bool)
    beyond = getattr(p, "step_beyond", ())
    gctx = _ground_ctx(u, dev) if p.step_around else None
    if gctx is not None:
        blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, frames_tab, terr_id, tpx, tpz, tpr, tcos, tsin = gctx
        blk_grid_3d = blk_grid.view(-1, Rm, Cm)
        a_shares, a_sides, a_k_idx, _a_K = _around_tensors(dev, dt)
        if beyond:
            m_shares, m_sides, m_is_last, m_k_idx, _m_K = _march_tensors(beyond, dev, dt)
        else:
            m_shares = m_sides = m_is_last = m_k_idx = None
    else:
        blk_grid_3d = g_R = g_C = g_X0 = g_Z0 = g_S = frames_tab = terr_id = tpx = tpz = tpr = tcos = tsin = None
        a_shares = a_sides = a_k_idx = m_shares = m_sides = m_is_last = m_k_idx = None

    from sim import compiled as C
    use_compile = dev.type == "cuda" and not C.FORCE_EAGER and B >= 2 and N >= 2
    if use_compile:
        # Normalize per-battle override tensors so standalone val and fused mixed train share one graph.
        if cm_t is None:
            cm_t = torch.full((B, 1), float(p.counter_m), dtype=dt, device=dev)
        if jm_t is None:
            jm_t = torch.full((B, 1), float(p.join_m), dtype=dt, device=dev)
        if aac_t is None:
            aac_t = torch.full((B, 1), bool(p.advance_after_contact), dtype=torch.bool, device=dev)
        bounds_arg = _bounds_tensor_cached(st.bounds, dev, dt)
    else:
        bounds_arg = float(st.bounds)

    ar_n = _arange_cached(N, dev)
    eye_n = _eye_cached(N, dev)
    args = (
        bounds_arg,
        st.t, st.attacker,
        u["side"], x, u["z"], u["men"], u["gone"], u["r"], hid,
        u["range"], u["a"], u["lord"], u["m"], u["k"], u["w"], u["b"], u["width"],
        u["order_kind"], u["order_target"], u["target"], u["ox"], u["oz"],
        u["direct"], u["fire_move"], u["rout_s"], u["contact_s"], u["vx"], u["vz"], u["hp"], u["run"],
        ids,
        cm_t, jm_t, aac_t,
        ar_n, eye_n,
        terr_id, tpx, tpz, tpr, tcos, tsin,
        blk_grid_3d, g_R, g_C, g_X0, g_Z0, g_S, frames_tab,
        a_shares, a_sides, a_k_idx,
        m_shares, m_sides, m_is_last, m_k_idx,
    )
    if use_compile:
        key = (
            "ai_like", p, sides_t, hid is not None, ids is not None,
            cm_t is not None, jm_t is not None, aac_t is not None,
            blk_grid_3d is not None, tpx is not None, tcos is not None,
        )
        fn = _COMPILED_SCRIPTS.get(key)
        if fn is None:
            def _wrap(*targs):
                return _ai_like_core(p, sides_t, *targs)
            fn = C.compiled(_wrap, dynamic=True)
            _COMPILED_SCRIPTS[key] = fn
        kind, tx, tz, target, run = fn(*args)
    else:
        kind, tx, tz, target, run = _ai_like_core(p, sides_t, *args)
    return O.Orders(kind=kind, x=tx, z=tz, target=target, run=run)


ai_like._supports_sides = True


AROUND = ((1.0, 0.0), (1.0, 15.0), (1.0, -15.0), (1.0, 30.0), (1.0, -30.0), (1.0, 45.0), (1.0, -45.0),
          (0.5, 0.0), (0.5, 30.0), (0.5, -30.0), (1.0, 60.0), (1.0, -60.0))

_AROUND_CACHE = {}
_MARCH_CACHE = {}


def _around_tensors(dev, dt):
    key = (dev, dt)
    val = _AROUND_CACHE.get(key)
    if val is None:
        with torch.inference_mode(False):
            shares = torch.tensor([s for s, _ in AROUND], device=dev, dtype=dt)
            sides = torch.tensor([m for _, m in AROUND], device=dev, dtype=dt)
            k_idx = torch.arange(len(AROUND), device=dev, dtype=torch.long)
        val = (shares, sides, k_idx, len(AROUND))
        _AROUND_CACHE[key] = val
    return val


def _march_tensors(beyond, dev, dt):
    bt = tuple(float(s) for s in beyond)
    key = (bt, dev, dt)
    val = _MARCH_CACHE.get(key)
    if val is None:
        tries = ([(s, 0.0, False) for s in bt] + [(s, m, False) for s, m in AROUND]
                 + [(s, 0.0, True) for s in STEP_SHORT])
        with torch.inference_mode(False):
            shares = torch.tensor([s for s, _, _ in tries], device=dev, dtype=dt)
            sides = torch.tensor([m for _, m, _ in tries], device=dev, dtype=dt)
            is_last = torch.tensor([last for _, _, last in tries], device=dev, dtype=torch.bool)
            k_idx = torch.arange(len(tries), device=dev, dtype=torch.long)
        val = (shares, sides, is_last, k_idx, len(tries))
        _MARCH_CACHE[key] = val
    return val


def _ground_ctx(u, dev):
    """Pre-resolve ground & terrain tensors once outside compiled kernels (None when passable layer is off)."""
    from sim import ground, terrain
    if not (ground.on(u) and ground.has_passable()):
        return None
    out, Rm, Cm = ground._device(dev)
    _, R, C, X0, Z0, S, _, _ = terrain._device(dev)
    frames_tab = _frames_tab_cached(dev)
    terr_id = u["terr"][:, 0]
    tpx = u["tpx"][:, 0] if "tpx" in u else None
    tpz = u["tpz"][:, 0] if "tpz" in u else None
    tpr = u["tpr"][:, 0] if "tpr" in u else None
    if "_tcos" in u and "_tsin" in u:
        tcos = u["_tcos"][:, 0]
        tsin = u["_tsin"][:, 0]
    elif tpr is not None:
        a_r = tpr * (math.pi / 180)
        tcos = torch.cos(a_r)
        tsin = torch.sin(a_r)
    else:
        tcos = None
        tsin = None
    return (out["blk"], Rm, Cm, R, C, X0, Z0, S, frames_tab, terr_id, tpx, tpz, tpr, tcos, tsin)


def _blocked_from_ctx(blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin, x, z):
    """Pure-tensor ground.blocked with zero dict lookups or imports (safe inside torch.compile)."""
    sh = (-1,) + (1,) * (x.dim() - 1)
    if tpx is not None:
        if tcos is not None and tsin is not None:
            c, s = tcos.view(sh), tsin.view(sh)
        else:
            a = torch.zeros_like(tpx).view(sh)
            c, s = torch.cos(a), torch.sin(a)
        xm = x * c + z * s + tpx.view(sh)
        zm = -x * s + z * c + tpz.view(sh)
    else:
        xm, zm = x, z
    flat = terr_id < 0
    m = terr_id.clamp(min=0)
    i = torch.floor((xm - g_X0[m].view(sh)) / g_S[m].view(sh)).long()
    j = torch.floor((zm - g_Z0[m].view(sh)) / g_S[m].view(sh)).long()
    i = torch.minimum(i.clamp(min=0), g_C[m].view(sh) - 1)
    j = torch.minimum(j.clamp(min=0), g_R[m].view(sh) - 1)
    idx = ((m.view(sh) * Rm + j) * Cm + i).reshape(-1)
    v = blk_grid[idx].view(x.shape)
    return (~flat.view(sh)) & (v > 0)


def _in_field_from_ctx(frames_tab, terr_id, tpx, tpz, tpr, x, z, bounds):
    """Pure-tensor in_field using cached frames_tab (0 H2D copy per call)."""
    flat = (x.abs() <= bounds) & (z.abs() <= bounds)
    if tpx is None:
        return flat
    ids = terr_id.long().clamp(min=0)
    f = frames_tab[ids]
    cx, cz = (f[:, 0] + f[:, 1]) / 2, (f[:, 2] + f[:, 3]) / 2
    front, depth = f[:, 1] - f[:, 0], f[:, 3] - f[:, 2]
    px, pz, a = tpx.float(), tpz.float(), tpr.float()
    t = a * (math.pi / 180)
    c_p, s_p = torch.cos(t), torch.sin(t)
    dx_p, dz_p = cx - px, cz - pz
    fcx, fcz = dx_p * c_p - dz_p * s_p, dx_p * s_p + dz_p * c_p
    fb = torch.remainder(-a, 360.0)
    sh = (-1,) + (1,) * (x.dim() - 1)
    tb = (fb * (math.pi / 180)).view(sh)
    c, s = torch.cos(tb), torch.sin(tb)
    dx, dz = x - fcx.view(sh), z - fcz.view(sh)
    across, along = dx * c - dz * s, dx * s + dz * c
    inside = (across.abs() <= (front / 2).view(sh)) & (along.abs() <= (depth / 2).view(sh))
    return torch.where((terr_id >= 0).view(sh), inside, flat)


def _around_core(blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin,
                 kind, x, z, tx, tz, shares, sides, k_idx, K):
    point = (kind == O.MOVE) | (kind == O.WITHDRAW)
    vx, vz = tx - x, tz - z
    n = torch.sqrt(vx * vx + vz * vz).clamp(min=1e-6)
    ax, az = -vz / n, vx / n
    cx = x[..., None] + vx[..., None] * shares + ax[..., None] * sides
    cz = z[..., None] + vz[..., None] * shares + az[..., None] * sides
    all_x = torch.cat([tx[..., None], cx], dim=-1)
    all_z = torch.cat([tz[..., None], cz], dim=-1)
    blk = _blocked_from_ctx(blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin, all_x, all_z)
    bad = point & blk[..., 0]
    free_k = ~blk[..., 1:]
    best_k = torch.where(free_k, k_idx, K).argmin(dim=-1)
    take = bad & free_k.any(dim=-1)
    idx_g = best_k[..., None]
    nx = torch.where(take, cx.gather(2, idx_g).squeeze(2), tx)
    nz = torch.where(take, cz.gather(2, idx_g).squeeze(2), tz)
    return nx, nz


def _march_and_around_core(
    blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, frames_tab,
    terr_id, tpx, tpz, tpr, tcos, tsin,
    kind, x, z, tx, tz, ox, oz, ik, mv, bounds,
    march_shares, march_sides, march_is_last, march_k_idx, march_K,
    n_beyond, around_k_idx, n_around,
):
    """Fused _march_round + _around sharing a SINGLE ground.blocked pass (AROUND is a subset of march tries!)."""
    vx, vz = tx - x, tz - z
    n = torch.sqrt(vx * vx + vz * vz).clamp(min=1e-6)
    ax, az = -vz / n, vx / n
    cx = x[..., None] + vx[..., None] * march_shares + ax[..., None] * march_sides
    cz = z[..., None] + vz[..., None] * march_shares + az[..., None] * march_sides
    all_x = torch.cat([tx[..., None], cx, ox[..., None]], dim=-1)
    all_z = torch.cat([tz[..., None], cz, oz[..., None]], dim=-1)
    blk = _blocked_from_ctx(blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin, all_x, all_z)
    inf = _in_field_from_ctx(frames_tab, terr_id, tpx, tpz, tpr, all_x[..., 1:], all_z[..., 1:], bounds)
    # Branch 1: march units (_march_round)
    bad_m = mv & blk[..., 0]
    free_m = ~blk[..., 1:-1] & inf[..., :-1]
    ox_ok = ~blk[..., -1] & inf[..., -1]
    best_m = torch.where(free_m, march_k_idx, march_K).argmin(dim=-1)
    found_m = free_m.any(dim=-1)
    take_m = bad_m & found_m
    left_m = bad_m & ~found_m
    idx_m = best_m[..., None]
    mx = torch.where(take_m, cx.gather(2, idx_m).squeeze(2), tx)
    mz = torch.where(take_m, cz.gather(2, idx_m).squeeze(2), tz)
    keep_m = left_m & ((ik == O.MOVE) | (ik == O.WITHDRAW)) & ox_ok
    out_kind = torch.where(keep_m, ik, torch.where(left_m, O.HOLD, kind))
    mx = torch.where(keep_m, ox, torch.where(left_m, x, mx))
    mz = torch.where(keep_m, oz, torch.where(left_m, z, mz))
    # Branch 2: non-march units (_around) reusing blk[..., 1 + n_beyond : 1 + n_beyond + n_around]
    a_start = n_beyond
    a_end = n_beyond + n_around
    acx = cx[..., a_start:a_end]
    acz = cz[..., a_start:a_end]
    a_free = ~blk[..., 1 + a_start:1 + a_end]
    a_kind = torch.where(mv, O.HOLD, out_kind)
    a_point = (a_kind == O.MOVE) | (a_kind == O.WITHDRAW)
    a_bad = a_point & blk[..., 0]
    best_a = torch.where(a_free, around_k_idx, n_around).argmin(dim=-1)
    take_a = a_bad & a_free.any(dim=-1)
    idx_a = best_a[..., None]
    ax_o = torch.where(take_a, acx.gather(2, idx_a).squeeze(2), tx)
    az_o = torch.where(take_a, acz.gather(2, idx_a).squeeze(2), tz)
    return out_kind, torch.where(mv, mx, ax_o), torch.where(mv, mz, az_o)


def _around(u, kind, x, z, tx, tz):
    """Line.step_around: a MOVE / WITHDRAW point on 'cannot stand' ground -> the first free of AROUND (the way's share,
    a shift across it in m) from the unit's place; none free: the point as it was. Batched single pass (0 host syncs)."""
    gctx = _ground_ctx(u, x.device)
    if gctx is None:
        return tx, tz
    blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, _frames_tab, terr_id, tpx, tpz, _tpr, tcos, tsin = gctx
    shares, sides, k_idx, K = _around_tensors(x.device, x.dtype)
    return _around_core(blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin,
                        kind, x, z, tx, tz, shares, sides, k_idx, K)


STEP_SHORT = (0.75, 0.25)       # Line.step_beyond's last resort: shares of the way short of the blocked point, straight


def in_field(u, x, z, bounds):
    """[B, ...] points x, z (the battle's frame) inside the playable field: a battle on a map - its field (terrain.FRAMES,
    terrain.frame_local), where movement.clamp_to_map keeps the standing units; a flat one - |x|, |z| <= bounds."""
    flat = (x.abs() <= bounds) & (z.abs() <= bounds)
    if not ("tpx" in u and "terr" in u):
        return flat
    frames_tab = _frames_tab_cached(x.device)
    return _in_field_from_ctx(frames_tab, u["terr"][:, 0], u["tpx"][:, 0], u["tpz"][:, 0], u["tpr"][:, 0], x, z, bounds)


def _march_round(u, kind, x, z, tx, tz, mv, beyond, bounds):
    """Line.step_beyond: the line's march points mv [B, N] (MOVE) on 'cannot stand' ground -> the first free point inside
    the field of: the way straight on at the shares beyond, AROUND, the way short of it at STEP_SHORT; none: the order
    in force if it is a move / withdrawal to a free point in the field, else HOLD where it stands. Returns kind, x, z and
    the masks short (a STEP_SHORT point taken) and held (HOLD given). Batched single pass (0 host syncs)."""
    from sim import ground
    if not (ground.on(u) and ground.has_passable()):
        none = torch.zeros_like(mv)
        return kind, tx, tz, none, none
    vx, vz = tx - x, tz - z
    n = torch.sqrt(vx * vx + vz * vz).clamp(min=1e-6)
    ax, az = -vz / n, vx / n                                    # across the way
    shares, sides, is_last, k_idx, K = _march_tensors(beyond, x.device, x.dtype)
    cx = x[..., None] + vx[..., None] * shares + ax[..., None] * sides
    cz = z[..., None] + vz[..., None] * shares + az[..., None] * sides
    ox, oz = u["ox"], u["oz"]
    all_x = torch.cat([tx[..., None], cx, ox[..., None]], dim=-1)
    all_z = torch.cat([tz[..., None], cz, oz[..., None]], dim=-1)
    blk = ground.blocked(u, all_x, all_z)
    inf = in_field(u, all_x[..., 1:], all_z[..., 1:], bounds)
    bad = mv & blk[..., 0]
    free_k = ~blk[..., 1:-1] & inf[..., :-1]
    ox_ok = ~blk[..., -1] & inf[..., -1]
    # Strict first-valid index in tries order (unique keys 0..K-1)
    best_k = torch.where(free_k, k_idx, K).argmin(dim=-1)
    found = free_k.any(dim=-1)
    take = bad & found
    left = bad & ~found
    idx_g = best_k[..., None]
    nx = torch.where(take, cx.gather(2, idx_g).squeeze(2), tx)
    nz = torch.where(take, cz.gather(2, idx_g).squeeze(2), tz)
    short = take & is_last[best_k]
    # none free: the order in force goes on when it is a move / withdrawal to a free point inside the field (as before,
    # when the refused point left it in force); else the unit holds where it stands
    ik = u["order_kind"]
    keep = left & ((ik == O.MOVE) | (ik == O.WITHDRAW)) & ox_ok
    kind = torch.where(keep, ik, torch.where(left, torch.full_like(kind, O.HOLD), kind))
    nx, nz = torch.where(keep, ox, torch.where(left, x, nx)), torch.where(keep, oz, torch.where(left, z, nz))
    return kind, nx, nz, short, left & ~keep


GAME = Line(step_around=True, fast_free=True, start_wait_s=60.0)


_APPROACH = {}


def game_line(st=None):
    """GAME, or with sim/config/sim.json ai_game.approach on its start_wait_s, step_beyond and slack_m, every unit
    waiting alike (sim/evidence/ai_approach). The switch is read from the config the battle was built with (st.cfg:
    sim.scenario.build's params.sim); a state without one (or none given): sim.params.load()'s."""
    cfg = getattr(st, "cfg", None)
    if cfg is None:
        from sim.params import load
        cfg = load().sim
    a = (cfg.get("ai_game") or {}).get("approach") or {}
    if not a.get("on"):
        return GAME
    slack = a.get("slack_m", GAME.slack_m)                     # (null: nobody waits for the line)
    key = (float(a["start_wait_s"]), tuple(float(s) for s in a["beyond"]), BIG if slack is None else float(slack))
    if key not in _APPROACH:
        _APPROACH[key] = replace(GAME, start_wait_s=key[0], step_beyond=key[1], slack_m=key[2], wait_all=True)
    return _APPROACH[key]


def ai_game(st, sides=(1, 2)):
    """ai_like for the user's matchups (tools/nn/matchup; sim/evidence/diag_m1/night.md 28, 31): the same line, stepping round
    'cannot stand' ground, standing its first start_wait_s, its fast units running ahead alone (ai_game.approach: game_line)."""
    return ai_like(st, game_line(st), sides=sides)


ai_game._supports_sides = True


@dataclass(frozen=True)
class Human:
    """The numbers of `human` (the human's battles against g31 and g34, tmp/old-build/diag_human_g31, tmp/old-build/diag_human_g34: his
    line stood wider than the enemy's, his reserve waited until the enemy's first rout and went in where his line
    bent, his shooters shot the enemy's shooters first and then walked along a flank; the numbers are mine, from those
    two battles - not a fit)."""
    line_share: float = 0.58      # the line: this share of the side's melee units (not the lord), by slot order; the
    #                               rest (42 %: against g34 6-7 of 15 melee units) is the reserve
    widen: float = 1.3            # the line's span across = this x the enemy's (its standing units' centres; g34: 351 m
    #                               against 270 m), at least its units side by side, inside the map
    line_gap_m: float = 5.0       # ... its units at least their frontage + this apart
    map_margin_m: float = 30.0    # ... posts at least this inside the map's edge
    step_m: float = 57.0          # the line's one step to meet the enemy (g34: 45-65 m together, 85-127 s) ...
    step_far_m: float = 175.0     # ... when the nearest standing enemy melee unit comes within this of the line's centre
    #                               (g34: 174 m, 29 s before the first melee) ...
    step_near_m: float = 120.0    # ... and is still farther than this (closer: no step - it is there; a step brings it
    #                               within, so the line steps once)
    reserve_back_m: float = 60.0  # the reserve's (and the lord's) post this far behind the line's centre
    reserve_space_m: float = 40.0  # ... the reserve units this far apart across the side's forward
    flank_m: float = 50.0         # shooters: a post this far beyond the nearer end of the line, level with it ...
    flank_fwd_m: float = 65.0     # ... once our melee units fight: this far forward along that flank (g34: the handguns
    #                               walked along the north flank and shot from the side, 9 moves of 19-49 m)
    skirmish_m: float = 40.0      # ... a free shooter steps back (away and back) from an enemy melee unit this close
    withdraw_m: float = 30.0      # ... this far
    lord_fight_m: float = 40.0    # the lord attacks an enemy this close
    patience_s: float = PATIENCE_S  # an attacker that has not fought by this time: everyone attacks (or it loses on time)
    post_slack_m: float = 8.0     # a unit within this of its post holds there
    # The attack (the side that attacks, st.attacker; attack False: it defends as above). BY THE MANUAL (game/manual.md
    # 2 'Ход боя', 'Строй и способ боя'), NOT FROM THE HUMAN'S BATTLES - he defended in all of them:
    attack: bool = True
    adv_m: float = 15.0           # the line walks on together: every free line unit's post this far ahead of its
    #                               rearmost free unit (along the side's forward) - the leaders wait for the slowest
    #                               (ours: well inside stage 0's line depth, net/config/stage0.json line_depth_m 40) ...
    keep_m: float = 60.0          # ... the rearmost among the free line units within this of the foremost and not stuck
    #                               (under a move, standing off its point): one farther back no longer holds the line
    #                               (ours: stage 0's enemy rows stand 40 m apart, net/config/stage0.json enemy_rank_m)
    adv_run: bool = True          # ... at a run ('в бой идут бегом'; the run is almost free: sim/config/sim.json fatigue)
    reach_m: float = 15.0         # each line unit attacks its own enemy at a run once their centres are within its
    #                               charge distance (the database's charge_distance_commence_run, u charge_dist: 30 m)
    #                               + this (two half depths of 6-8 ranks: their fronts at ~30 m) - the charge's run-up
    flank_gap_m: float = 20.0     # the reserve's flank blow: a free reserve unit runs to a point this far beyond the
    #                               outer side of the flank-most enemy fighting our line ...
    flank_arrive_m: float = 15.0  # ... and attacks it within this of the point (net/config/stage0.json behaviours:
    #                               flank_gap_m 20, arrive_m 15 - the tactician's scripted flank)
    flank_far_m: float = 30.0     # (a reserve unit whose move point is this far off its post is on its flank run)
    endgame_commit: bool = False  # when attacking and the front line is wiped out, commit remaining reserve/shooters
    #                               cleanly instead of freezing 60m behind; empty-quiver shooters stop kiting forever


def _human_core(
    p, sides,
    bounds,
    t, attacker_b,
    side, x, z, men, gone, r, hid,
    u_range, u_a, u_lord, u_m, u_k, u_width, u_charge_dist,
    order_kind, order_target, target_u, ox, oz,
    vx, vz, hp, mp,
    ar_n,
    blk_grid, g_R, g_C, g_X0, g_Z0, g_S,
    terr_id, tpx, tpz, tcos, tsin,
    around_shares, around_sides, around_k_idx,
):
    B, N = x.shape[0], x.shape[1]
    dev = x.device
    dt = x.dtype
    s_mask = _side_mask(side, sides)
    alive = (side > 0) & (men > 0) & ~gone
    standing = alive & ~r
    seen = (~hid) if hid is not None else torch.ones_like(standing)
    dx = x[:, None, :] - x[:, :, None]
    dz = z[:, None, :] - z[:, :, None]
    d = torch.sqrt(dx * dx + dz * dz)
    foe = (side[:, :, None] != side[:, None, :]) & (side[:, :, None] > 0) & (standing & seen)[:, None, :]
    d_foe = torch.where(foe, d, BIG)
    near_d, near_i = d_foe.min(2)
    has = near_d < BIG
    lord = u_lord
    shooter_slot = (side > 0) & (u_range > 0) & ~lord
    melee_slot = (side > 0) & (u_range <= 0) & ~lord
    fighting = u_m & standing
    attacker = side == attacker_b[:, None]
    line_slot = torch.zeros_like(melee_slot)
    for s in sides:
        mine = melee_slot & (side == s)
        rank = torch.cumsum(mine.long(), 1) - 1
        n_m = mine.sum(1, keepdim=True)
        line_slot = line_slot | (mine & (rank < torch.ceil(p.line_share * n_m.float()).long()))
    line = line_slot & standing
    reserve = melee_slot & ~line_slot & standing
    if p.endgame_commit:
        for s in sides:
            mine = side == s
            att_s = (attacker & mine).any(1, keepdim=True)
            no_line = ~(line & mine).any(1, keepdim=True)
            promote = att_s & no_line & reserve & mine
            line = line | promote
            reserve = reserve & ~promote
    shooter = shooter_slot & standing
    fx, fz, cx, cz, fought, engaged, routed = (torch.zeros_like(x) for _ in range(7))
    frames = {}
    lat_by_side = {}
    for s in sides:
        mine = side == s
        ref = line & mine
        ref = torch.where(ref.any(1, keepdim=True), ref, standing & ~lord & mine)
        ref = torch.where(ref.any(1, keepdim=True), ref, standing & mine)
        ox_c, oz_c = _centroid(x, z, ref)
        ex, ez = _centroid(x, z, standing & seen & (side == 3 - s))
        vx_s, vz_s = ex - ox_c, ez - oz_c
        n_s = torch.sqrt(vx_s * vx_s + vz_s * vz_s).clamp(min=1e-6)
        sfx, sfz = (vx_s / n_s)[:, None], (vz_s / n_s)[:, None]
        sx, sz = ox_c[:, None], oz_c[:, None]
        frames[s] = (sx, sz, sfx, sfz)
        lat_by_side[s] = (x - sx) * -sfz + (z - sz) * sfx
        fx = torch.where(mine, sfx, fx)
        fz = torch.where(mine, sfz, fz)
        cx = torch.where(mine, sx, cx)
        cz = torch.where(mine, sz, cz)
        fought = torch.where(mine, ((fighting | (alive & (u_k > 0))) & mine).any(1, keepdim=True).float(), fought)
        engaged = torch.where(mine, (fighting & ~shooter_slot & mine).any(1, keepdim=True).float(), engaged)
        theirs = side == 3 - s
        rout = theirs & ((men <= 0) | gone | r)
        routed = torch.where(mine, rout.any(1, keepdim=True).float(), routed)
    fought, engaged, routed = fought > 0, engaged > 0, routed > 0
    lx, lz = -fz, fx
    lat = (x - cx) * lx + (z - cz) * lz
    kind = torch.full((B, N), O.HOLD, dtype=torch.int64, device=dev)
    tx, tz = x.clone(), z.clone()
    target = torch.full((B, N), -1, dtype=torch.int64, device=dev)
    run = torch.zeros((B, N), dtype=torch.bool, device=dev)

    def put(mask, k, px=None, pz=None, tg=None, r_val=False):
        nonlocal kind, tx, tz, target, run
        kind = torch.where(mask, k, kind)
        if px is not None:
            tx, tz = torch.where(mask, px, tx), torch.where(mask, pz, tz)
        if tg is not None:
            target = torch.where(mask, tg, target)
        run = torch.where(mask, r_val, run)

    def go_to(mask, px, pz, r_val=True):
        away = torch.sqrt((px - x) ** 2 + (pz - z) ** 2) > p.post_slack_m
        put(mask & away, O.MOVE, px, pz, r_val=r_val)
        put(mask & ~away, O.HOLD, x, z)

    lim = (bounds - p.map_margin_m).clamp(min=0.0) if torch.is_tensor(bounds) else max(bounds - p.map_margin_m, 0.0)
    clamp = (lambda v: v.clamp(-lim, lim))
    opp = target_u.clamp(min=0)
    opp_ok = fighting & (target_u >= 0) & foe.gather(2, opp[:, :, None]).squeeze(2)
    opp_i = torch.where(opp_ok, opp, near_i)
    ar = ar_n
    span_e = torch.zeros_like(x)
    n_line = torch.zeros_like(x)
    gap = torch.zeros_like(x)
    for s in sides:
        mine = side == s
        theirs = standing & (side == 3 - s)
        lat_s = lat_by_side[s]
        hi = torch.where(theirs, lat_s, -BIG).max(1, keepdim=True).values
        lo = torch.where(theirs, lat_s, BIG).min(1, keepdim=True).values
        span_e = torch.where(mine, torch.where(hi >= lo, hi - lo, 0.0), span_e)
        lm = line & mine
        nl = lm.sum(1, keepdim=True).to(dt)
        n_line = torch.where(mine, nl, n_line)
        wmean = (torch.where(lm, u_width.to(dt), 0.0).sum(1, keepdim=True) / nl.clamp(min=1))
        gap = torch.where(mine, wmean + p.line_gap_m, gap)
    width = torch.maximum(p.widen * span_e, (n_line - 1).clamp(min=0) * gap)
    same = line[:, :, None] & line[:, None, :] & (side[:, :, None] == side[:, None, :])
    ar_cmp = ar[None, None, :] < ar[None, :, None]
    before = same & ((lat[:, None, :] < lat[:, :, None]) | ((lat[:, None, :] == lat[:, :, None]) & ar_cmp))
    lrank = before.sum(2).to(dt)
    post_lat = torch.where(n_line > 1, -width / 2 + lrank * width / (n_line - 1).clamp(min=1), 0.0)
    lpx, lpz = clamp(cx + lx * post_lat), clamp(cz + lz * post_lat)
    melee_foe_c = torch.full_like(x, BIG)
    for s in sides:
        mine = side == s
        theirs = standing & (side == 3 - s) & (u_range <= 0)
        sx, sz, _, _ = frames[s]
        dc = torch.sqrt((x - sx) ** 2 + (z - sz) ** 2)
        m_d = torch.where(theirs, dc, BIG).min(1, keepdim=True).values
        melee_foe_c = torch.where(mine, m_d, melee_foe_c)
    free_line = line & ~fighting & has
    step_now = free_line & ~engaged & (melee_foe_c <= p.step_far_m) & (melee_foe_c > p.step_near_m)
    fwd_left = (ox - x) * fx + (oz - z) * fz
    stepping = free_line & (order_kind == O.MOVE) & (fwd_left > p.step_m / 2) & ~engaged
    go_to(free_line & ~step_now & ~stepping, lpx, lpz)
    put(step_now & ~stepping, O.MOVE, clamp(lpx + fx * p.step_m), clamp(lpz + fz * p.step_m), r_val=False)
    put(stepping, O.MOVE, ox, oz, r_val=False)
    put(line & fighting & has, O.ATTACK, tg=opp_i, r_val=True)
    att = attacker if p.attack else torch.zeros_like(attacker)
    if s_mask is not None:
        att = att & s_mask
    if p.attack:
        own_e = torch.zeros_like(near_i)
        f_pos = (x - cx) * fx + (z - cz) * fz
        lead = torch.zeros_like(x)
        for s in sides:
            mine = side == s
            _sx, _sz, sfx, sfz = frames[s]
            lat_s = lat_by_side[s]
            ours = line & mine
            theirs = standing & seen & (side == 3 - s) & ~lord
            lat_ord = (lat_s[:, None, :] < lat_s[:, :, None]) | ((lat_s[:, None, :] == lat_s[:, :, None]) & ar_cmp)
            r_o = (ours[:, None, :] & lat_ord).sum(2).to(dt)
            r_e = (theirs[:, None, :] & lat_ord).sum(2)
            n_o = ours.sum(1, keepdim=True).to(dt)
            n_e = theirs.sum(1, keepdim=True)
            want = torch.round(r_o * (n_e.to(dt) - 1).clamp(min=0) / (n_o - 1).clamp(min=1))
            want = torch.where(n_o > 1, want, torch.round((n_e.to(dt) - 1).clamp(min=0) / 2))
            hit = theirs[:, None, :] & (r_e[:, None, :] == want.long()[:, :, None])
            pick = hit.float().argmax(2)
            own_e = torch.where(ours & hit.any(2), pick, own_e)
            free_s = ours & ~fighting
            front = torch.where(free_s, f_pos, -BIG).max(1, keepdim=True).values
            free_s = free_s & (f_pos >= front - p.keep_m)
            v_fwd = vx * sfx + vz * sfz
            at_post = torch.sqrt((ox - x) ** 2 + (oz - z) ** 2) <= 2 * p.post_slack_m
            free_s = free_s & ((v_fwd > 0.5) | at_post | (order_kind != O.MOVE))
            lf = torch.where(free_s, f_pos, BIG).min(1, keepdim=True).values
            lead = torch.where(mine, torch.where(lf < BIG, lf, 0.0), lead)
        has_e = foe.gather(2, own_e[:, :, None]).squeeze(2)
        own_e = torch.where(has_e, own_e, near_i)
        d_own = d.gather(2, own_e[:, :, None]).squeeze(2)
        a_line = att & line & ~fighting & has
        apx, apz = clamp(cx + lx * post_lat + fx * (lead + p.adv_m)), clamp(cz + lz * post_lat + fz * (lead + p.adv_m))
        go_to(a_line, apx, apz, r_val=p.adv_run)
        cur_t = order_target.clamp(min=0)
        keep_t = (a_line & (order_kind == O.ATTACK) & (order_target >= 0)
                  & foe.gather(2, cur_t[:, :, None]).squeeze(2))
        go = a_line & ~keep_t & (d_own <= u_charge_dist + p.reach_m)
        put(go, O.ATTACK, tg=own_e, r_val=True)
        put(keep_t, O.ATTACK, tg=cur_t, r_val=True)
    rrank = torch.zeros_like(x)
    rn = torch.zeros_like(x)
    for s in sides:
        mine = reserve & (side == s)
        rrank = torch.where(mine, (torch.cumsum(mine.long(), 1) - 1).to(dt), rrank)
        rn = torch.where(side == s, mine.sum(1, keepdim=True).to(dt), rn)
    off = (rrank - (rn - 1) / 2) * p.reserve_space_m
    bx, bz = clamp(cx - fx * p.reserve_back_m), clamp(cz - fz * p.reserve_back_m)
    cur = order_target.clamp(min=0)
    sent = (order_kind == O.ATTACK) & (order_target >= 0) & foe.gather(2, cur[:, :, None]).squeeze(2)
    committed = reserve & (sent | fighting)
    free_res = reserve & ~committed
    go_to(free_res & has, clamp(bx + lx * off), clamp(bz + lz * off))
    put(committed & fighting & has, O.ATTACK, tg=opp_i, r_val=True)
    put(committed & ~fighting & sent, O.ATTACK, tg=cur, r_val=True)
    cond = hp.float() * mp.float().clamp(0.0, 1.0)
    for s in sides:
        mine = side == s
        on_way = (committed & ~fighting & mine).any(1)
        bad = torch.where(line & fighting & mine & opp_ok, cond, BIG)
        worst_c, worst = bad.min(1)
        need = (worst_c < BIG) & ~on_way & (routed & mine).any(1)
        wx, wz = x.gather(1, worst[:, None]), z.gather(1, worst[:, None])
        dr = torch.where(free_res & mine, torch.sqrt((x - wx) ** 2 + (z - wz) ** 2), BIG)
        rd, ri = dr.min(1)
        pick = (ar[None, :] == ri[:, None]) & (need & (rd < BIG))[:, None]
        put(pick, O.ATTACK, tg=opp_i.gather(1, worst[:, None]).expand_as(opp_i), r_val=True)
    if p.attack:
        rpx, rpz = clamp(bx + lx * off), clamp(bz + lz * off)
        on_run = (att & free_res & (order_kind == O.MOVE)
                  & (((ox - rpx) ** 2 + (oz - rpz) ** 2) > p.flank_far_m ** 2))
        for s in sides:
            mine = att & (side == s)
            _sx, _sz, sfx, sfz = frames[s]
            lat_s = lat_by_side[s]
            vs_line = torch.zeros_like(opp_i).scatter_add(1, opp_i, (line & fighting & opp_ok & (side == s)).long()) > 0
            cand = vs_line & standing & (side == 3 - s)
            wide = torch.where(cand, lat_s.abs(), -1.0)
            wv, wi = wide.max(1)
            ok_b = wv >= 0
            ex_, ez_ = x.gather(1, wi[:, None]), z.gather(1, wi[:, None])
            sg = torch.where(lat_s.gather(1, wi[:, None]) >= 0, 1.0, -1.0)
            reach = u_width.gather(1, wi[:, None]) / 2 + p.flank_gap_m
            fpx, fpz = clamp(ex_ + (-sfz) * sg * reach), clamp(ez_ + sfx * sg * reach)
            runs = on_run & mine
            busy = (runs | (committed & ~fighting & mine)).any(1)
            near_pt = torch.sqrt((x - fpx) ** 2 + (z - fpz) ** 2) <= p.flank_arrive_m
            put(runs & ok_b[:, None] & ~near_pt, O.MOVE, fpx.expand_as(x), fpz.expand_as(z), r_val=True)
            put(runs & ok_b[:, None] & near_pt, O.ATTACK, tg=wi[:, None].expand_as(opp_i), r_val=True)
            dr = torch.where(free_res & mine & ~runs, torch.sqrt((x - fpx) ** 2 + (z - fpz) ** 2), BIG)
            rd, ri = dr.min(1)
            new = (ar[None, :] == ri[:, None]) & (ok_b & ~busy & (rd < BIG))[:, None]
            put(new, O.MOVE, fpx.expand_as(x), fpz.expand_as(z), r_val=True)
    half = torch.zeros_like(x)
    for s in sides:
        mine = side == s
        h = torch.where(line & mine, lat.abs(), 0.0).max(1, keepdim=True).values
        half = torch.where(mine, torch.maximum(h, torch.where(n_line > 1, width / 2, 0.0)), half)
    sgn = torch.where(lat >= 0, 1.0, -1.0)
    ahead = torch.where(engaged, p.flank_fwd_m, 0.0)
    px = clamp(cx + lx * sgn * (half + p.flank_m) + fx * ahead)
    pz = clamp(cz + lz * sgn * (half + p.flank_m) + fz * ahead)
    go_to(shooter & ~fighting & has, px, pz)
    if p.endgame_commit:
        has_any_mel = torch.zeros_like(standing)
        for s in sides:
            mine = side == s
            has_any_mel = torch.where(mine, (melee_slot & standing & mine).any(1, keepdim=True), has_any_mel)
        sh_ammo = u_a > 0
        sh_no_mel = shooter & ~fighting & has & ~has_any_mel
        sh_hold_fire = sh_no_mel & sh_ammo & (near_d <= 0.9 * u_range)
        put(sh_hold_fire, O.HOLD, x, z)
        sh_close = att & sh_no_mel & sh_ammo & (near_d > 0.9 * u_range)
        put(sh_close, O.MOVE, clamp(x + fx * 30.0), clamp(z + fz * 30.0), r_val=True)
        sh_empty_go = att & sh_no_mel & ~sh_ammo
        put(sh_empty_go, O.ATTACK, tg=near_i, r_val=True)
    foe_sh = foe & (u_range > 0)[:, None, :] & (d <= u_range[:, :, None])
    sd, si = torch.where(foe_sh, d, BIG).min(2)
    put(shooter & ~fighting & (sd < BIG), O.ATTACK, tg=si, r_val=False)
    melee_foe = foe & (u_range <= 0)[:, None, :] & ~fighting[:, None, :]
    md, mi = torch.where(melee_foe, d, BIG).min(2)
    ax, az = x - x.gather(1, mi), z - z.gather(1, mi)
    an = torch.sqrt(ax * ax + az * az).clamp(min=1e-6)
    wx, wz = ax / an - fx, az / an - fz
    wn = torch.sqrt(wx * wx + wz * wz).clamp(min=1e-6)
    wx, wz = torch.where(wn > 1e-3, wx / wn, -fx), torch.where(wn > 1e-3, wz / wn, -fz)
    sk_ok = (shooter & ~fighting & (md <= p.skirmish_m) & (u_a > 0)) if p.endgame_commit else (shooter & ~fighting & (md <= p.skirmish_m))
    put(sk_ok, O.WITHDRAW, clamp(x + wx * p.withdraw_m), clamp(z + wz * p.withdraw_m), r_val=True)
    the_lord = lord & standing
    go_to(the_lord & ~fighting & has, bx, bz)
    put(the_lord & has & (fighting | (near_d <= p.lord_fight_m)), O.ATTACK, tg=opp_i, r_val=True)
    late = attacker & ~fought & (t[:, None] >= p.patience_s) & standing & has & ~shooter
    put(late, O.ATTACK, tg=opp_i, r_val=True)

    ok = standing & has
    if s_mask is not None:
        ok = ok & s_mask
    kind = torch.where(ok | (kind == O.HOLD), kind, O.HOLD)
    target = torch.where(kind == O.ATTACK, target, -1)
    if p.attack and blk_grid is not None:
        Rm, Cm = blk_grid.shape[1], blk_grid.shape[2]
        blk_flat = blk_grid.reshape(-1)
        att_kind = torch.where(att, kind, O.HOLD)
        ax_, az_ = _around_core(blk_flat, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, terr_id, tpx, tpz, tcos, tsin,
                                att_kind, x, z, tx, tz, around_shares, around_sides, around_k_idx, len(AROUND))
        tx, tz = torch.where(att, ax_, tx), torch.where(att, az_, tz)
    return kind, tx, tz, target, run & ((kind == O.ATTACK) | (kind == O.MOVE) | (kind == O.WITHDRAW))


def human(st, p=Human(), sides=(1, 2)):
    """Orders [B, N] of the defence in depth for `sides` (default both `(1, 2)`; see Human and the module doc)."""
    u = st.u
    x = u["x"]
    dev = x.device
    dt = x.dtype
    B, N = st.B, st.N
    sides_t = tuple(sides)
    hid = u["hid"] if "hid" in u else None
    gctx = _ground_ctx(u, dev) if p.attack else None
    if gctx is not None:
        blk_grid, Rm, Cm, g_R, g_C, g_X0, g_Z0, g_S, _frames_tab, terr_id, tpx, tpz, _tpr, tcos, tsin = gctx
        blk_grid_3d = blk_grid.view(-1, Rm, Cm)
        a_shares, a_sides, a_k_idx, _a_K = _around_tensors(dev, dt)
    else:
        blk_grid_3d = g_R = g_C = g_X0 = g_Z0 = g_S = terr_id = tpx = tpz = tcos = tsin = None
        a_shares = a_sides = a_k_idx = None

    from sim import compiled as C
    use_compile = dev.type == "cuda" and not C.FORCE_EAGER and B >= 2 and N >= 2
    bounds_arg = _bounds_tensor_cached(st.bounds, dev, dt) if use_compile else float(st.bounds)
    ar_n = _arange_cached(N, dev)
    args = (
        bounds_arg,
        st.t, st.attacker,
        u["side"], x, u["z"], u["men"], u["gone"], u["r"], hid,
        u["range"], u["a"], u["lord"], u["m"], u["k"], u["width"], u["charge_dist"],
        u["order_kind"], u["order_target"], u["target"], u["ox"], u["oz"],
        u["vx"], u["vz"], u["hp"], u["mp"],
        ar_n,
        blk_grid_3d, g_R, g_C, g_X0, g_Z0, g_S,
        terr_id, tpx, tpz, tcos, tsin,
        a_shares, a_sides, a_k_idx,
    )
    if use_compile:
        key = (
            "human", p, sides_t, hid is not None,
            blk_grid_3d is not None, tpx is not None, tcos is not None,
        )
        fn = _COMPILED_SCRIPTS.get(key)
        if fn is None:
            def _wrap(*targs):
                return _human_core(p, sides_t, *targs)
            fn = C.compiled(_wrap, dynamic=True)
            _COMPILED_SCRIPTS[key] = fn
        kind, tx, tz, target, run = fn(*args)
    else:
        kind, tx, tz, target, run = _human_core(p, sides_t, *args)
    return O.Orders(kind=kind, x=tx, z=tz, target=target, run=run)


human._supports_sides = True


AI_TRAIN = Line(step_around=True, step_beyond=(1.5, 2.0, 3.0), start_wait_s=0.0, endgame_shooters=True)
HUMAN_TRAIN = Human(endgame_commit=True)


def ai_train(st, sides=(1, 2)):
    """Training sparring `ai_like` on real terrain maps: paths around blocked rocks/cliffs and finishes endgame."""
    return ai_like(st, AI_TRAIN, sides=sides)


ai_train._supports_sides = True


def human_train(st, sides=(1, 2)):
    """Training sparring `human`: commits attacking reserve/shooters when front line falls instead of freezing."""
    return human(st, HUMAN_TRAIN, sides=sides)


human_train._supports_sides = True


SCRIPTS = {
    "nearest": nearest,
    "hold_shoot": hold_shoot,
    "hold": hold,
    "ai_like": ai_like,
    "ai_game": ai_game,
    "ai_train": ai_train,
    "human": human,
    "human_train": human_train,
}
