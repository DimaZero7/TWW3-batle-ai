"""The operative's network (plan.md; design/tactic "Зона оперативника").

    Encoder      'Анализ отряда' 185 -> 256 -> 128 and the squeeze 128 -> 8 (tactic/net.py, frozen from
                 weights/tactic/card8/card8.pt, as at the tactician); the cards painted into the field map,
                 'Анализ карты' 33 -> 48 -> 64 -> 64 (tactic/net.Stack: the vector 128 by mean and max, the map
                 64 x 32 x 32); 'Запись отряда': the card + place 3 + the last groups 14 -> 128; 'Токен группы': a
                 learned vector of the group's number (the empty ones differ by it) + (the mean of its members' records,
                 the mean of its target's records, its numbers 10) -> 128; the summary: the map's vector + the numbers
                 1 + the command 7 -> 128; the council: tactic/decide.Council (2 x unit.net.Block, 128, 4 heads) over
                 the rows (40), the tokens (6) and the summary
    Heads        per non-empty group 'keep / move / re-form' (3; zero weights, a bias on 'keep' at the start); per free
                 unit in slot order a pointer at the open groups (the re-formed and the empty ones; a full one, 10, is
                 closed); per group with a new task: form (square / line) -> target (a pointer: a seen enemy as the seed
                 or 'none'; the code grows it, target.py) -> turn (16 sectors from the bearing on the target; the
                 sectors breaking the target's rules closed) -> cell (1024: where the zone should go; the cells whose
                 zone leaves the field closed; the code makes the step, step.clamp) -> verb (4) -> pace (3) (the
                 closed ones: config verbs_open, paces_open)
    choose()     the walk: the one for the sampling, the update (act: the same choices again) and the teacher's term
                 (labels: the cross-entropies against the formula's choices, the formula's earlier choices in force)
    OperativeNet, OperativeCritic (its own encoder; the value of the summary's seat; not used in the game)
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.operative import cfg
from net.operative import groups as GR
from net.operative import inputs as IN
from net.operative import step as SP
from net.operative import target as TG
from net.tactic import cfg as tcfg
from net.tactic import decide as DC
from net.tactic import net as NT
from net.tactic import raw as TR
from net.unit import zmap as Z
from net.unit.net import NEG

FORMS = ("square", "line")
SQUARE, LINE = 0, 1
Q = 64                       # the pointers' key width
GR_TOK_DIM = GR.NUMBERS + GR.COMBAT_NUMBERS


def _tok_numbers(inp):
    t = inp["tokens"]
    gc = inp.get("group_combat")
    if gc is None:
        gc = torch.zeros((t.shape[0], t.shape[1], GR.COMBAT_NUMBERS), dtype=t.dtype, device=t.device)
    return torch.cat([t, gc], -1)


def _w():
    return int(tcfg()["council"]["width"])


class Encoder(nn.Module):
    def __init__(self, card=True):
        super().__init__()
        W = _w()
        G = int(cfg()["groups"])
        k = int(tcfg()["card"])
        self.analysis = NT.UnitAnalysis()
        self.squeeze = NT.CardSqueeze()
        self.map = NT.Stack((len(IN.layers(k)), 48, 64, 64), 128)
        self.record = nn.Linear(int(tcfg()["analysis"]["out"]) + 3 + GR.PREV, W)
        self.number = nn.Parameter(torch.randn(G, W) * 0.1)
        self.token = nn.Linear(2 * W + GR_TOK_DIM, W)
        self.summary = nn.Linear(128 + 1 + len(DC.VERBS) + len(DC.PACES), W)
        self.council = DC.Council()
        from net.common.rel_backbone import ZeroInitRelProj
        self.rel_proj = ZeroInitRelProj(128, W)
        if card:
            ck = torch.load(DC.CARD_CKPT, map_location="cpu", weights_only=False)
            self.analysis.load_state_dict(ck["analysis"])
            self.squeeze.load_state_dict(ck["squeeze"])
            for p in list(self.analysis.parameters()) + list(self.squeeze.parameters()):
                p.requires_grad_(False)

    def forward(self, inp):
        mask = inp["mask"]
        zero = torch.zeros((), device=mask.device)
        cards = self.analysis(inp["rows"], mask)
        card8 = torch.where(mask[..., None], self.squeeze(cards), zero)
        m = inp["map"]
        k = card8.shape[-1]
        i, j = IN.LI["card_mine0"], IN.LI["card_enemy0"]
        m = torch.cat([m[:, :i], NT.paint_cards(card8, inp["cover"], inp["own"]),
                       NT.paint_cards(card8, inp["cover"], inp["enemy"]), m[:, j + k:]], 1)
        vec, fmap = self.map(m)
        rec = torch.where(mask[..., None], F.relu(self.record(torch.cat([cards, inp["place"], inp["prev"]], -1))), zero)
        rel_h = inp.get("rel_h")
        if rel_h is not None:
            rel_mix = float(inp.get("rel_mix", 0.0))
            rel_add = self.rel_proj(rel_h, inp["slot"], mask)
            rec = ((1.0 - rel_mix) * rec + rel_add) if rel_mix > 0.0 else (rec + rel_add)
        tok = self.tokens(rec, inp["members"], inp["targets"], _tok_numbers(inp))
        s = self.summary(torch.cat([vec, inp["numbers"], inp["command"]], 1))
        B, K = mask.shape
        x = torch.cat([rec, tok], 1)
        # the council: the rows, the groups with a task and the summary; an empty group's token sits out (it carries only
        # its number) and keeps its own vector for the pointers - the council grows with the groups in use, not with
        # config groups (40)
        busy = inp["tokens"][..., 0] > 0.5
        mm = torch.cat([mask, busy], 1)
        after, sm = self.council(x, s, mm)
        toks = torch.where(busy[..., None], after[:, K:], tok)
        return {"units": after[:, :K], "tokens": toks, "summary": sm, "map": fmap, "mask": mask}

    def tokens(self, rec, members, targets, numbers):
        G = numbers.shape[1]                        # (the groups given: up to config groups)
        return F.relu(self.token(torch.cat([_mean(rec, members), _mean(rec, targets), numbers], -1))) + \
            self.number[None, :G]


def _mean(x, sel):
    """[B, G, W]: the mean of x [B, K, W] over the rows sel [B, G, K] (zeros where none)."""
    w = sel.float()
    return torch.einsum("bgk,bkw->bgw", w, x) / w.sum(2, keepdim=True).clamp(min=1)


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        c = cfg()
        W = _w()
        S = int(c["sectors"])
        C = int(c["cells"])
        h = int(c["council_extra"]["hidden"])
        self.keep_in = nn.Linear(W + GR_TOK_DIM, h)
        self.keep = nn.Linear(h, 3)
        with torch.no_grad():
            self.keep.weight.zero_()
            self.keep.bias.zero_()
            self.keep.bias[GR.KEEP] = float(c["council_extra"]["keep_bias"])
        self.cq, self.ck = nn.Linear(W, Q), nn.Linear(W, Q)
        self.mix = nn.Linear(W, W)
        self.form = nn.Linear(W, len(FORMS))
        self.form_emb = nn.Embedding(len(FORMS), W)
        self.tq, self.tk, self.tnone = nn.Linear(W, Q), nn.Linear(W, Q), nn.Linear(W, 1)
        self.tmix = nn.Linear(W, W)
        self.turn = nn.Linear(W, S)
        self.turn_emb = nn.Embedding(S, W)
        self.where_core = nn.Linear(W, 64)
        self.where_a = nn.Conv2d(64 + 2 + 4, 32, 3, padding=1)  # +1 live placed-zones occ +1 per-group fire-reach (0-init!)
        self.join = nn.Linear(W, W)
        # the members' prior (a feature of the positions, learned scale): - distance to the group's centre so far / 100 m
        # for a group with members, a bias for an empty one; at the start 'join a group within join_m, else a new one'
        self.near_w = nn.Parameter(torch.tensor(1.0))
        self.empty_b = nn.Parameter(torch.tensor(-float(c["teacher"]["join_m"]) / 100.0))
        # and the members so far x a learned weight (start 0: as run5): the formula cuts an army into groups of 3 (07.11)
        self.count_w = nn.Parameter(torch.tensor(0.0))
        # the target's prior (08.11, sim/evidence/diag_m1/night.md 19): - distance from the group's members to each enemy / 100 m
        # x a learned weight, + a learned bias for the group's target in force (its plan: keep by default)
        self.tnear_w = nn.Parameter(torch.tensor(1.0))
        self.tkeep_b = nn.Parameter(torch.tensor(1.0))
        self.cmd = nn.Linear(len(DC.VERBS) + len(DC.PACES), W)
        self.where_b = nn.Conv2d(32, 1, 1)
        self.verb = nn.Linear(W, len(DC.VERBS))
        self.pace = nn.Linear(W, len(DC.PACES))
        k = (torch.arange(C, dtype=torch.float32) + 0.5) / C * 2 - 1
        self.register_buffer("coords", torch.stack([k[None, :].expand(C, C), -k[:, None].expand(C, C)])[None],
                             persistent=False)

    def keep_logits(self, tok, numbers):
        return self.keep(F.relu(self.keep_in(torch.cat([tok, numbers], -1))))

    def where(self, h, fmap, extra):
        """extra [R, 2, C, C]: the group's members' and its target's shares of the cells (where they stand now)."""
        y = F.relu(fmap + self.where_core(h)[:, :, None, None])
        y = torch.cat([y, self.coords.expand(y.shape[0], -1, -1, -1), extra], 1)
        return self.where_b(F.relu(self.where_a(y)))[:, 0].flatten(1)


@dataclass
class Ctx:
    """What the walk needs besides the network's output (net-free: the formula and the exam build it too)."""
    raw: torch.Tensor        # [B, N, RAW]
    axes: object             # frame.Axes
    groups: object           # groups.Groups before the decision
    slot: torch.Tensor       # [B, K]
    own: torch.Tensor        # [B, K] bool
    enemy: torch.Tensor      # [B, K] bool
    J: torch.Tensor          # [B, K, RAW]

    @property
    def row_group(self):
        g = self.groups.member.gather(1, self.slot.clamp(min=0))
        return torch.where(self.own, g, torch.full_like(g, -1))

    @property
    def cand(self):
        """[B, N] the seen alive enemies (the target's candidates)."""
        return to_slots(self.enemy, self.slot, self.raw.shape[1], False)

    def cells(self):
        return SP.cells(self.axes)


def to_slots(v, slot, N, fill):
    """[B, N]: the rows' values v [B, K] at their slots (slots without a row: fill)."""
    B = v.shape[0]
    out = torch.full((B, N + 1), fill, dtype=v.dtype, device=v.device)
    out.scatter_(1, torch.where(slot >= 0, slot, torch.full_like(slot, N)), v)
    return out[:, :N]


def sep_ok(cx, cz, new, tgt, other, sep):
    """[B, C*C] bool: the cells (centres cx, cz [B, C*C]) a group with the target tgt [B, N] may set its zone on - not
    within sep m of the zone of another group in force (other [B, G]) with another target: both have one and no enemy in
    common. Groups on one target may stand side by side (separate groups, not merged); a group without a target (holding)
    beside any (07.11: 117 of the 121 pairs under 80 m in the live battle had one). No cell open: all open."""
    diff = ~(new.target & tgt[:, None, :]).any(2) & new.target.any(2) & tgt.any(1)[:, None]
    active = other & diff
    if cx.shape[0] == 1 and cx.device.type == "cpu":
        x, z = new.cx[active], new.cz[active]
        d2 = (cx[..., None] - x).square() + (cz[..., None] - z).square()
        ok = ~(d2 < sep * sep).any(2)
    else:
        d2 = (cx[:, :, None] - new.cx[:, None, :]) ** 2 + (cz[:, :, None] - new.cz[:, None, :]) ** 2
        ok = ~((d2 < sep * sep) & active[:, None, :]).any(2)
    return ok | ~ok.any(1, keepdim=True)


def ctx_of(inp, raw, axes, groups):
    return Ctx(raw, axes, groups, inp["slot"], inp["own"], inp["enemy"], inp["J"])


def open_mask(names, all_names, R, device):
    m = torch.tensor([n in names for n in all_names], device=device)
    return m[None].expand(R, -1)


def _pick(lg, given, greedy, *, strict: bool = True):
    if given is not None:
        if strict:
            return given
        valid = torch.isfinite(lg) & (lg > (NEG * 0.5))
        has_valid = valid.any(dim=-1)
        g_safe = given.clamp(0, lg.shape[-1] - 1)
        g_lg = lg.gather(-1, g_safe.unsqueeze(-1)).squeeze(-1)
        g_ok = (given >= 0) & (given < lg.shape[-1]) & torch.isfinite(g_lg) & (g_lg > (NEG * 0.5))
        fallback = lg.masked_fill(~valid, float("-inf")).argmax(-1)
        return torch.where(g_ok | (~has_valid), given, fallback)
    return lg.argmax(-1) if greedy else torch.distributions.Categorical(logits=lg).sample()


def _lp_ent(lg, x):
    d = torch.distributions.Categorical(logits=lg)
    p = d.probs
    return d.log_prob(x), -torch.where(p > 0, p * d.logits, torch.zeros_like(p)).sum(-1)


def _soft_ce(lg, q):
    """[R]: the cross-entropy of the logits lg against the distribution q (rows of zeros: 0)."""
    return -(torch.where(q > 0, q * F.log_softmax(lg, -1), torch.zeros_like(q))).sum(-1)


HEADS = ("keep", "comp", "form", "target", "turn", "cell", "verb", "pace")


def choose(enc, inp, ctx, heads, act=None, greedy=False, labels=None,
           verbs_open=None, max_changes=None, g_order=None, collect_kl=False,
           force_keep=None, collect_group_steps=False, strict_given=False, return_aux=True, fast_infer=False,
           atomic_rows=None, init_used_ch=None):
    """The walk (module doc). Returns {act: {keep [B, G], comp [B, K], form, target, turn, cell, verb, pace [B, G]},
    lp [B], ent {head: [B]}, n_choices [B], new: the groups after (groups.Groups), task [B, G] (a new parcel),
    moved [B, G] (the same members: the tactician's tiles may stay), reformed [B, G] (the members changed by the
    network's choice), goal_x, goal_z [B, G] (the cell chosen), teach (with labels): the term and its agreement counts}."""
    c = cfg()
    raw, axes, old = ctx.raw, ctx.axes, ctx.groups
    G = old.G                                         # (up to config groups: the strategist hands its own number)
    B, K = ctx.slot.shape
    N = raw.shape[1]
    dev = raw.device
    idx = torch.arange(B, device=dev)
    units, tok = enc["units"], enc["tokens"]
    lp = torch.zeros(B, device=dev)
    n_choices = torch.zeros(B, device=dev)
    lp_head = {h: torch.zeros(B, device=dev) for h in HEADS}
    n_head = {h: torch.zeros(B, device=dev) for h in HEADS}
    ent = {h: torch.zeros(B, device=dev) for h in HEADS}
    kl_steps = [] if collect_kl else None
    group_steps = [] if collect_group_steps else None
    cell_steps = {} if collect_group_steps else None
    masked_given = torch.zeros(B, dtype=torch.bool, device=dev)
    teach = {"term": torch.zeros((), device=dev), "keep_term": torch.zeros((), device=dev), "n": 0.0, **{f"{h}_ok": 0.0 for h in HEADS},
             **{f"{h}_n": 0.0 for h in HEADS}}
    A = {k: (act[k] if act is not None else None) for k in HEADS}
    out = {"keep": torch.zeros((B, G), dtype=torch.long, device=dev),
           "comp": torch.full((B, K), -1, dtype=torch.long, device=dev),
           **{k: torch.zeros((B, G), dtype=torch.long, device=dev) for k in ("form", "target", "turn", "cell", "verb",
                                                                              "pace")}}

    actions_only = (fast_infer and not return_aux and greedy and not torch.is_grad_enabled()
                    and act is None and labels is None and not collect_group_steps)

    def score(name, lg, x, use, q=None, hard=None, group_id=-1):
        nonlocal lp, n_choices, masked_given
        if actions_only:
            if collect_kl and bool(use.any()):
                kl_steps.append((name, lg, use))
            return
        in_rng = (x >= 0) & (x < lg.shape[-1])
        x_safe = x.clamp(0, lg.shape[-1] - 1)
        l, e = _lp_ent(lg, x_safe)
        chosen_lg = lg.gather(1, x_safe[:, None])[:, 0]
        chosen_ok = in_rng & torch.isfinite(chosen_lg) & (chosen_lg > (NEG * 0.5))
        masked_given = masked_given | (use.bool() & (~chosen_ok | ~torch.isfinite(l)))
        lp = lp + l * use
        n_choices = n_choices + use.float()
        lp_head[name] = lp_head[name] + l * use
        n_head[name] = n_head[name] + use.float()
        ent[name] = ent[name] + e * use
        if kl_steps is not None and bool(use.any()):
            kl_steps.append((name, lg, use))
        if group_steps is not None and bool(use.any()):
            group_steps.append((name, int(group_id), l, use, chosen_ok))
            if name == "cell" and cell_steps is not None:
                cell_steps[int(group_id)] = (lg, x, use, chosen_ok)
        if labels is not None and bool(use.any()):
            if q is None:
                q = F.one_hot(hard.clamp(min=0), lg.shape[-1]).float()
            # (a label on a choice the rules close teaches nothing - its mass dropped, a sample with none left skipped;
            # 07.11: such labels made the term 2.4e6 on the matchups)
            q = q * (lg > NEG / 2).float()
            qs = q.sum(-1, keepdim=True)
            teach["closed"] = teach.get("closed", 0.0) + float(((qs[:, 0] <= 0) & use).sum())
            use = use & (qs[:, 0] > 0)
            if not bool(use.any()):
                return
            q = q / qs.clamp(min=1e-12)
            ce = _soft_ce(lg, q)
            teach["term"] = teach["term"] + (ce * use).sum()
            if name == "keep":
                teach["keep_term"] = teach["keep_term"] + (ce * use).sum()
            teach["n"] += float(use.sum())
            # agreement: the network's best choice is the label's (a soft label: within its support's upper half -
            # any seed of the piece, a cell or a sector next to the wanted one)
            best = lg.argmax(-1)
            if hard is None:
                hit = q.gather(1, best[:, None])[:, 0] >= 0.5 * q.amax(-1)
            else:
                hit = best == hard
            teach[f"{name}_ok"] += float((hit & use).sum())
            teach[f"{name}_n"] += float(use.sum())

    # 1. keep / move / re-form, per non-empty group
    on = old.on
    cmd = heads.cmd(inp["command"])                                       # [B, W]: the order from above, to every head
    lk = heads.keep_logits(tok + cmd[:, None], _tok_numbers(inp))
    if atomic_rows is not None:
        # Membership was decoded jointly. Only KEEP/MOVE remain for the zone walk.
        lk = lk.clone()
        lk[..., GR.REFORM] = NEG
    used_ch = None
    if max_changes is None:
        k = _pick(lk, A["keep"], greedy, strict=strict_given)
        k = torch.where(on, k, torch.full_like(k, GR.REFORM))
        for g in range(G):
            score("keep", lk[:, g], k[:, g], on[:, g], hard=None if labels is None else labels["keep"][:, g])
    else:
        # Per-battle human attention cap on t > 0 (~first_b), visiting active groups in cyclic `g_order` to eliminate slot bias.
        # MOVE costs 1, REFORM costs 2; once exhausted, MOVE/REFORM are masked to NEG and forced KEEP contributes 0.0 to lp!
        first_b = (~on.any(dim=1)) | (~(on & (old.age > 0.5)).any(dim=1))  # [B] true on t=0 even after strategist_to_groups!
        if init_used_ch is None:
            used_ch = torch.zeros(B, dtype=torch.long, device=dev)
        else:
            used_ch = init_used_ch.to(device=dev, dtype=torch.long).clone()
            first_b = first_b & (used_ch == 0)
        k = torch.full((B, G), GR.REFORM, dtype=torch.long, device=dev)
        is_2d_order = (
            torch.is_tensor(g_order) and g_order.ndim == 2
        ) or (
            isinstance(g_order, (list, tuple)) and len(g_order) > 0 and isinstance(g_order[0], (list, tuple))
        )
        if (actions_only and B == 1 and dev.type == "cpu" and not is_2d_order
                and force_keep is None and init_used_ch is None and not collect_kl):
            # Compute all three budget masks together. Spending still follows g_order.
            restricted = lk.clone()
            restricted[..., GR.REFORM] = NEG
            locked = restricted.clone()
            locked[..., GR.MOVE] = NEG
            choices = torch.stack((locked, restricted, lk)).argmax(-1)[:, 0].tolist()
            keep = [GR.REFORM] * G
            remaining = int(max_changes)
            active = on[0].tolist()
            first = bool(first_b[0])
            for g in (range(G) if g_order is None else g_order):
                g = int(g)
                if active[g]:
                    mode = 2 if first else max(0, min(2, remaining))
                    keep[g] = choices[mode][g]
                    if mode:
                        remaining -= {GR.MOVE: 1, GR.REFORM: 2}.get(keep[g], 0)
            k = torch.tensor([keep], dtype=torch.long, device=dev)
        elif is_2d_order:
            ord_t = torch.as_tensor(g_order, dtype=torch.long, device=dev)
            b_ar = torch.arange(B, device=dev)
            act_any = on[b_ar[:, None], ord_t].any(0).tolist()
            for step_s in range(int(ord_t.shape[1])):
                if not act_any[step_s]:
                    continue
                gs = ord_t[:, step_s]
                act_g = on[b_ar, gs]
                can_move = first_b | (used_ch < int(max_changes))
                can_ref = first_b | (used_ch + 2 <= int(max_changes))
                if force_keep is not None:
                    fk_g = force_keep[b_ar, gs]
                    can_move = can_move & ~fk_g
                    can_ref = can_ref & ~fk_g
                lk_g = lk[b_ar, gs].clone()
                lk_g[:, GR.MOVE] = torch.where(can_move, lk_g[:, GR.MOVE], torch.full_like(lk_g[:, GR.MOVE], NEG))
                lk_g[:, GR.REFORM] = torch.where(can_ref, lk_g[:, GR.REFORM], torch.full_like(lk_g[:, GR.REFORM], NEG))
                given_g = None
                if A["keep"] is not None:
                    given_g = A["keep"][b_ar, gs]
                    if strict_given:
                        masked_given = masked_given | (act_g & (~can_move) & (given_g != GR.KEEP))
                    else:
                        given_g = torch.where(~can_move, torch.zeros_like(given_g), given_g)
                        given_g = torch.where(~can_ref & (given_g == GR.REFORM), torch.zeros_like(given_g), given_g)
                kg = _pick(lk_g, given_g, greedy, strict=strict_given)
                kg = torch.where(act_g, kg, torch.full_like(kg, GR.REFORM))
                k[b_ar, gs] = kg
                use_g = act_g & can_move
                score("keep", lk_g, kg, use_g, hard=None if labels is None else labels["keep"][b_ar, gs], group_id=step_s)
                cost_g = torch.where(use_g & (kg == GR.MOVE), torch.ones_like(used_ch),
                                     torch.where(use_g & (kg == GR.REFORM), torch.full_like(used_ch, 2), torch.zeros_like(used_ch)))
                used_ch = used_ch + cost_g
        else:
            order = list(range(G)) if g_order is None else [int(x) for x in g_order]
            on_any = on.any(0).tolist()
            for g in order:
                if not on_any[g]:
                    continue
                act_g = on[:, g]
                can_move = first_b | (used_ch < int(max_changes))
                can_ref = first_b | (used_ch + 2 <= int(max_changes))
                if force_keep is not None:
                    fk_g = force_keep[:, g]
                    can_move = can_move & ~fk_g
                    can_ref = can_ref & ~fk_g
                lk_g = lk[:, g].clone()
                lk_g[:, GR.MOVE] = torch.where(can_move, lk_g[:, GR.MOVE], torch.full_like(lk_g[:, GR.MOVE], NEG))
                lk_g[:, GR.REFORM] = torch.where(can_ref, lk_g[:, GR.REFORM], torch.full_like(lk_g[:, GR.REFORM], NEG))
                given_g = None
                if A["keep"] is not None:
                    given_g = A["keep"][:, g]
                    if strict_given:
                        masked_given = masked_given | (act_g & (~can_move) & (given_g != GR.KEEP))
                    else:
                        given_g = torch.where(~can_move, torch.zeros_like(given_g), given_g)
                        given_g = torch.where(~can_ref & (given_g == GR.REFORM), torch.zeros_like(given_g), given_g)
                kg = _pick(lk_g, given_g, greedy, strict=strict_given)
                kg = torch.where(act_g, kg, torch.full_like(kg, GR.REFORM))
                k[:, g] = kg
                use_g = act_g & can_move
                score("keep", lk_g, kg, use_g, hard=None if labels is None else labels["keep"][:, g], group_id=g)
                cost_g = torch.where(use_g & (kg == GR.MOVE), torch.ones_like(used_ch),
                                     torch.where(use_g & (kg == GR.REFORM), torch.full_like(used_ch, 2), torch.zeros_like(used_ch)))
                used_ch = used_ch + cost_g
    out["keep"] = k
    # 2. the members: free units in slot order, pointing at the open groups
    rg = ctx.row_group
    free = ctx.own & ((rg < 0) | (k.gather(1, rg.clamp(min=0)) == GR.REFORM))
    opened = ~on | (k == GR.REFORM) if atomic_rows is None else ~on
    new_rg = torch.where(free, torch.full_like(rg, -1), rg)
    if atomic_rows is not None:
        new_rg = atomic_rows
    else:
        count = ((new_rg[:, None, :] == torch.arange(G, device=dev)[None, :, None]) & ctx.own[:, None, :]).sum(2)
        full = int(tcfg()["max_group"])
        spread = float(c["spread_m"])
        tok_c = tok + cmd[:, None]
        free_any = free.any(0).tolist()
        for j in range(K):
            if not free_any[j]:
                continue
            a = free[:, j]
            lg = torch.einsum("bq,bgq->bg", heads.cq(units[:, j]), heads.ck(tok_c)) / Q ** 0.5
            # the prior: the distance from this unit to each group's members chosen so far (kept groups: their members)
            w = ((new_rg[:, None, :] == torch.arange(G, device=dev)[None, :, None]) & ctx.own[:, None, :]).float()
            nw = w.sum(2)
            jx, jz = ctx.J[..., TR.I["x"]], ctx.J[..., TR.I["z"]]
            gx_ = (w * jx[:, None, :]).sum(2) / nw.clamp(min=1)
            gz_ = (w * jz[:, None, :]).sum(2) / nw.clamp(min=1)
            dist = torch.sqrt((gx_ - jx[:, j, None]) ** 2 + (gz_ - jz[:, j, None]) ** 2)
            lg = lg + torch.where(nw > 0, -heads.near_w * dist / 100.0 + heads.count_w * nw,
                                  heads.empty_b * torch.ones_like(dist))
            # closed: a full group (10); a group whose members so far stand farther than spread_m (no tactician leads it)
            allowed = opened & (count < full) & ((nw == 0) | (dist <= spread))
            no_norm = ~allowed.any(1)
            if bool((a & no_norm).any()):
                fb1 = opened & (count < full)
                use1 = no_norm & fb1.any(1)
                allowed = torch.where(use1[:, None], fb1, allowed)
                still_no = ~allowed.any(1)
                use2 = still_no & opened.any(1)
                allowed = torch.where(use2[:, None], opened, allowed)
                still_no2 = ~allowed.any(1)
                if bool((a & still_no2).any()):
                    # Degenerate case where all G groups are kept (none opened): place free unit into nearest existing group
                    fb3 = count < full
                    use3_cap = still_no2 & fb3.any(1)
                    allowed = torch.where(use3_cap[:, None], fb3, allowed)
                    use3_all = ~allowed.any(1)
                    allowed = torch.where(use3_all[:, None], torch.ones_like(allowed), allowed)
                    need_fb = (use1 | use2 | use3_cap | use3_all) & a
                else:
                    need_fb = (use1 | use2) & a
                lg = torch.where(need_fb[:, None], -dist, lg)
            a = a & allowed.any(1)
            lg = lg.masked_fill(~allowed, NEG)
            cj = _pick(lg, None if A["comp"] is None else A["comp"][:, j].clamp(min=0), greedy, strict=strict_given)
            score("comp", lg, cj, a, hard=None if labels is None else labels["comp"][:, j])
            new_rg[:, j] = torch.where(a, cj, new_rg[:, j])
            out["comp"][:, j] = torch.where(a, cj, torch.full_like(cj, -1))
            count.scatter_add_(1, cj[:, None], a.long()[:, None])
            # the walk is told who joined: the chosen group's token takes the unit in (the next units see it)
            tok_c = tok_c + F.one_hot(cj, G).float()[..., None] * (heads.join(units[:, j]) * a.float()[:, None])[:, None]
    mem_rows = new_rg[:, None, :] == torch.arange(G, device=dev)[None, :, None]           # [B, G, K]
    mem_rows = mem_rows & ctx.own[:, None, :]
    n_new = mem_rows.sum(2)
    old_rows = old.members().gather(2, ctx.slot.clamp(min=0)[:, None, :].expand(B, G, K)) & ctx.own[:, None, :]
    same = (mem_rows == old_rows).all(2) & on
    task = (on & (k == GR.MOVE)) | ((opened | ~same) & (n_new > 0))
    new_on = (on & (k == GR.KEEP)) | task
    reformed = on & (k == GR.REFORM) & ~same
    if atomic_rows is not None:
        reformed = ~same & (n_new > 0)
    # the groups after: members (slot space)
    new = old.clone()
    # (an own unit without a row - impossible: every own alive unit has one - keeps -1)
    new.member = to_slots(torch.where(ctx.own, new_rg, torch.full_like(new_rg, -1)), ctx.slot, N, -1)
    new.on = new_on
    new.age = torch.where(task & ~same, torch.zeros_like(old.age), old.age)
    # 3. the tasks
    I = TR.I
    vopen = open_mask(c["verbs_open"] if verbs_open is None else list(verbs_open), DC.VERBS, B, dev)
    popen = open_mask(c["paces_open"], DC.PACES, B, dev)
    cx_, cz_ = ctx.cells()
    S = int(c["sectors"])
    goal_x = new.cx.clone()
    goal_z = new.cz.clone()
    moved = torch.zeros((B, G), dtype=torch.bool, device=dev)
    placed = new_on & ~task                       # the zones already in force this decision (kept groups), then the new
    sep = float(c["zone_sep_m"])
    task_any = task.any(0).tolist()
    keys_all = heads.tk(units) if any(task_any) else None
    if any(task_any):
        en_st_k = (
            ctx.enemy
            & (ctx.J[..., I["alive"]] > 0)
            & ~(ctx.J[..., I["r"]] > 0)
            & ~(ctx.J[..., I["s"]] > 0)
            & (ctx.J[..., I["vis"]] > 0)
        )
        _dx_ce = cx_[:, :, None] - ctx.J[..., I["x"]][:, None, :]
        _dz_ce = cz_[:, :, None] - ctx.J[..., I["z"]][:, None, :]
        cell_en_d = torch.sqrt(_dx_ce * _dx_ce + _dz_ce * _dz_ce + 1e-12)
        j_rng = ctx.J[..., I["range"]].float()
        j_rmin = ctx.J[..., I["min_range"]].float()
        j_sh_ok = (j_rng > 0.5) & (ctx.J[..., I["ammo"]] > 0) & ~(ctx.J[..., I["r"]] > 0) & ~(ctx.J[..., I["s"]] > 0)
    else:
        en_st_k = cell_en_d = j_rng = j_rmin = j_sh_ok = None
    for g in range(G):
        if not task_any[g]:
            continue
        a = task[:, g]
        L = None if labels is None else {h: labels[h][:, g] for h in ("form", "target", "turn", "cell", "verb", "pace")}
        sel = mem_rows[:, g]
        h = tok[:, g] + heads.mix(_mean(units, sel[:, None])[:, 0]) + cmd
        lf = heads.form(h)
        fo = _pick(lf, None if A["form"] is None else A["form"][:, g], greedy, strict=strict_given)
        score("form", lf, fo, a, hard=None if L is None else L["form"], group_id=g)
        line = fo == LINE
        h = h + heads.form_emb(fo)
        n_al = n_new[:, g].clamp(min=1)
        near_m = SP.near(n_al, line)
        # the target: a seed or none
        w = sel.float()
        nw = w.sum(1).clamp(min=1)
        gx = (ctx.J[..., I["x"]] * w).sum(1) / nw
        gz = (ctx.J[..., I["z"]] * w).sum(1) / nw
        keys = keys_all
        lt = torch.einsum("bq,bkq->bk", heads.tq(h), keys) / Q ** 0.5
        td = torch.sqrt((ctx.J[..., I["x"]] - gx[:, None]) ** 2 + (ctx.J[..., I["z"]] - gz[:, None]) ** 2)
        held = old.target[:, g].gather(1, ctx.slot.clamp(min=0)) & on[:, g, None] & same[:, g, None]
        lt = lt - heads.tnear_w * td / 100.0 + heads.tkeep_b * held.float()
        lt = torch.cat([lt.masked_fill(~ctx.enemy, NEG), heads.tnone(h)], 1)
        tt = _pick(lt, None if A["target"] is None else A["target"][:, g], greedy, strict=strict_given)
        score("target", lt, tt, a, q=None if L is None else L["target"], group_id=g)
        seed = torch.where(tt < K, ctx.slot.gather(1, tt.clamp(max=K - 1)[:, None])[:, 0], torch.full_like(tt, -1))
        seed = torch.where(a, seed, torch.full_like(seed, -1))
        tgt = TG.grow(raw, idx, seed, ctx.cand, gx, gz, near_m)

        def legal_turns(target):
            base = TG.base_heading(raw, idx, target, gx, gz, axes.heading)
            target_ok = TG.turn_ok(raw, idx, target, base, near_m, gx, gz)
            # Test the live grid: oversized retained tiles can be refitted below.
            reachable = SP.reachable_turns(gx, gz, n_al, line, TG.headings(base), near_m, axes.field)
            return base, target_ok & reachable, target_ok[:, 0]

        base, ok, base_ok = legal_turns(tgt)
        bad = (~base_ok | ~ok.any(1)) & a
        if bool(bad.any()):
            only = torch.zeros_like(tgt)
            only[idx[bad], seed[bad].clamp(min=0)] = seed[bad] >= 0
            tgt = torch.where(bad[:, None], only, tgt)
            base, ok, _ = legal_turns(tgt)
            if bool((a & ~ok.any(1)).any()):
                raise ValueError("No legal turn for the live grid and target seed")
        ok = ok | ~a[:, None]
        trows = tgt.gather(1, ctx.slot.clamp(min=0)) & ctx.enemy
        h = h + heads.tmix(_mean(units, trows[:, None])[:, 0])
        lr = heads.turn(h).masked_fill(~ok, NEG)
        tr = _pick(lr, None if A["turn"] is None else A["turn"][:, g], greedy, strict=True)
        # (a given sector the target's rules close - the formula keeping a holding group's heading: the nearest open;
        # disabled under strict_given replay so masked replays are explicitly flagged rather than rewritten)
        bad_t = ~ok.gather(1, tr.clamp(0, S - 1)[:, None])[:, 0]
        if (not strict_given) and bool(bad_t.any()):
            ds = (torch.arange(S, device=dev)[None] - tr[:, None]).abs()
            ds = torch.minimum(ds, S - ds).float().masked_fill(~ok, 1e9)
            tr = torch.where(bad_t, ds.argmin(1), tr)
        qt = None
        if L is not None:
            sg = float(cfg()["teacher"]["sigma_sectors"])
            dd = (torch.arange(S, device=dev)[None] - L["turn"][:, None]).abs()
            dd = torch.minimum(dd, S - dd).float()
            qt = torch.exp(-dd ** 2 / (2 * sg * sg)) * ok.float()
            qt = qt / qt.sum(1, keepdim=True).clamp(min=1e-12)
        score("turn", lr, tr, a, q=qt, group_id=g)
        heading = torch.remainder(base + tr.float() * (360.0 / S), 360.0)
        h = h + heads.turn_emb(tr)
        # the cell: the goal; the zone's size - the tiles kept on a move of the same form, else the members now
        keep_tiles = on[:, g] & same[:, g] & (line == old.line[:, g])
        n0 = torch.where(keep_tiles, old.n0[:, g], n_al)
        front, depth = SP.size(n0, line)
        # (a zone over the field's edge is not closed: the step pushes it inside - step.clamp; the decision of 07.11)
        other = placed.clone()
        other[:, g] = False
        fok = sep_ok(cx_, cz_, new, tgt, other, sep)
        cov = inp["cover"]
        C_sz = int(c["cells"])
        # Live occupancy map of ALL OTHER active/already-placed groups' zone cells (updated each group in the loop!)
        # Gives OperativeNet eyes to see occupied cells and never stack shooter groups onto the same cell.
        occ_flat = torch.zeros((B, C_sz * C_sz), dtype=cov.dtype, device=dev)
        if bool(other.any()):
            oc_idx = SP.cell_of(axes, new.cx, new.cz).clamp(0, C_sz * C_sz - 1)
            occ_flat.scatter_add_(1, oc_idx, other.to(cov.dtype))
        occ_map = occ_flat.clamp(max=1.0).view(B, C_sz, C_sz)
        # Per-group fire-reach map [B, C, C]: cells from which this group's alive shooters (post-reorg `sel`)
        # reach >=1 visible standing enemy inside the common interval [max(min_range_i), min(range_i)].
        sh_sel = sel & j_sh_ok
        has_sh_g = sh_sel.any(1)
        r_hi = j_rng.masked_fill(~sh_sel, 1e9).amin(1)
        r_lo = j_rmin.masked_fill(~sh_sel, 0.0).amax(1)
        valid_rng = has_sh_g & (r_hi > r_lo) & (r_hi < 1e8)
        reach_cells = (
            (cell_en_d <= r_hi[:, None, None])
            & (cell_en_d >= r_lo[:, None, None])
            & en_st_k[:, None, :]
        ).any(2) & valid_rng[:, None]
        fire_reach_map = reach_cells.to(cov.dtype).view(B, C_sz, C_sz)
        extra = torch.stack([torch.einsum("bk,bkhw->bhw", sel.float(), cov),
                             torch.einsum("bk,bkhw->bhw", trows.float(), cov),
                             occ_map,
                             fire_reach_map], 1).clamp(max=1.0)
        lw = heads.where(h, enc["map"], extra).masked_fill(~fok, NEG)
        cl = _pick(lw, None if A["cell"] is None else A["cell"][:, g], greedy, strict=strict_given)
        qc = None
        if L is not None:
            C = int(c["cells"])
            sg = float(cfg()["teacher"]["sigma_cells"])
            r0, c0 = torch.div(L["cell"], C, rounding_mode="floor"), L["cell"] % C
            ar = torch.arange(C * C, device=dev)
            d2 = (torch.div(ar, C, rounding_mode="floor")[None] - r0[:, None]) ** 2 + ((ar % C)[None] - c0[:, None]) ** 2
            qc = torch.exp(-d2.float().view(B, -1) / (2 * sg * sg)) * fok.float()
            qc = qc / qc.sum(1, keepdim=True).clamp(min=1e-12)
        score("cell", lw, cl, a, q=qc, group_id=g)
        qx, qz = cx_.gather(1, cl[:, None])[:, 0], cz_.gather(1, cl[:, None])[:, 0]
        # Clamp group centroid into the playable field (a routing unit running off-map past +-512 cannot pull
        # the zone outside the field; inside the field this is an exact no-op).
        _fld = axes.field
        _ls, _lf = Z.local(gx, gz, _fld["x"], _fld["z"], _fld["b"])
        _in_fld = (_ls.abs() <= _fld["front"] / 2) & (_lf.abs() <= _fld["depth"] / 2)
        _ls = torch.maximum(torch.minimum(_ls, _fld["front"] / 2), -_fld["front"] / 2)
        _lf = torch.maximum(torch.minimum(_lf, _fld["depth"] / 2), -_fld["depth"] / 2)
        _gx_w, _gz_w = Z.world(_ls, _lf, _fld["x"], _fld["z"], _fld["b"])
        gx_f = torch.where(_in_fld, gx, _gx_w)
        gz_f = torch.where(_in_fld, gz, _gz_w)
        zx, zz = SP.clamp(gx_f, gz_f, qx, qz, near_m, front, depth, heading, _fld)
        # If an oversized kept tile grid (old.n0 > n_al) pushed the clamped zone beyond near_m / 2 from the
        # surviving group near the field border, drop keep_tiles and refit to actual surviving size n_al.
        _far_n0 = keep_tiles & (n0 > n_al) & (((zx - gx_f) ** 2 + (zz - gz_f) ** 2) > (near_m / 2 - 0.5).clamp(min=0) ** 2)
        if bool(_far_n0.any()):
            keep_tiles = keep_tiles & ~_far_n0
            n0 = torch.where(keep_tiles, old.n0[:, g], n_al)
            front, depth = SP.size(n0, line)
            zx_r, zz_r = SP.clamp(gx_f, gz_f, qx, qz, near_m, front, depth, heading, _fld)
            zx = torch.where(_far_n0, zx_r, zx)
            zz = torch.where(_far_n0, zz_r, zz)
        # the same zone again (the same members and form, the cell of the zone in force, the turn within half a sector):
        # the zone in force exactly - a new target of a group that holds does not shift it by the cells' grid (07.11)
        ocx, ocz, ohd = old.cx[:, g], old.cz[:, g], old.heading[:, g]
        dhd = (torch.remainder(heading - ohd + 180.0, 360.0) - 180.0).abs()
        lim = near_m / 2 - float(c["step_margin_m"])
        near_ok = (ocx - gx_f) ** 2 + (ocz - gz_f) ** 2 <= lim * lim           # (the step's rule still kept)
        # (and a zone that moved less than zone_stick_m stays where it was: 08.11, sim/evidence/diag_m1/night.md 22 - the
        # network's zones crept by a cell or two each decision, its units walked 1.5-2x the teacher's)
        stick = float(c.get("zone_stick_m", 0.0))
        small = (zx - ocx) ** 2 + (zz - ocz) ** 2 <= stick * stick
        exact = keep_tiles & ((cl == SP.cell_of(axes, ocx, ocz)) | small) & (dhd <= 180.0 / S + 1e-3) & near_ok
        if bool(exact.any()):
            # (the old turn only while the target's rules still hold in it; only keep old centre if legal in field)
            ok_old = TG.turn_ok(raw, idx, tgt, ohd, near_m, gx, gz)[:, 0]
            h_cand = torch.where(exact & ok_old, ohd, heading)
            f_ok_old = SP.field_ok(ocx[:, None], ocz[:, None], front, depth, h_cand, _fld)[:, 0]
            exact = exact & f_ok_old
            zx, zz = torch.where(exact, ocx, zx), torch.where(exact, ocz, zz)
            heading = torch.where(exact & ok_old, ohd, heading)
        lv = heads.verb(h).masked_fill(~vopen, NEG)
        vb = _pick(lv, None if A["verb"] is None else A["verb"][:, g], greedy, strict=strict_given)
        score("verb", lv, vb, a & (vopen.sum(1) > 1), hard=None if L is None else L["verb"], group_id=g)
        lpc = heads.pace(h).masked_fill(~popen, NEG)
        pc = _pick(lpc, None if A["pace"] is None else A["pace"][:, g], greedy, strict=strict_given)
        score("pace", lpc, pc, a & (popen.sum(1) > 1), hard=None if L is None else L["pace"], group_id=g)
        for name, v in (("form", fo), ("target", tt), ("turn", tr), ("cell", cl), ("verb", vb), ("pace", pc)):
            out[name][:, g] = torch.where(a, v, out[name][:, g])
        new.target[:, g] = torch.where(a[:, None], tgt, new.target[:, g])
        new.seed[:, g] = torch.where(a, seed, new.seed[:, g])
        new.cx[:, g] = torch.where(a, zx, new.cx[:, g])
        new.cz[:, g] = torch.where(a, zz, new.cz[:, g])
        new.heading[:, g] = torch.where(a, heading, new.heading[:, g])
        new.line[:, g] = torch.where(a, line, new.line[:, g])
        new.verb[:, g] = torch.where(a, vb, new.verb[:, g])
        new.pace[:, g] = torch.where(a, pc, new.pace[:, g])
        new.n0[:, g] = torch.where(a, n0, new.n0[:, g])
        goal_x[:, g] = torch.where(a, qx, goal_x[:, g])
        goal_z[:, g] = torch.where(a, qz, goal_z[:, g])
        moved[:, g] = a & keep_tiles
        placed[:, g] = placed[:, g] | a
    new.target = new.target & new.on[..., None]
    ret = {"act": out, "lp": lp, "lp_head": lp_head, "n_head": n_head, "ent": ent, "n_choices": n_choices,
           "new": new, "task": task, "moved": moved, "reformed": reformed, "goal_x": goal_x, "goal_z": goal_z,
           "teach": teach, "masked_given": masked_given}
    if kl_steps is not None:
        ret["kl_steps"] = kl_steps
    if group_steps is not None:
        ret["group_steps"] = group_steps
    if cell_steps is not None:
        ret["cell_steps"] = cell_steps
    if used_ch is not None:
        ret["used_ch"] = used_ch
    return ret


def exact_kl_to_ref(kl_cur, kl_ref):
    """Exact per-choice categorical KL(pi_cur || pi_ref) averaged over visited active autoregressive steps (FP32).
    Guaranteed >= 0 and exact 0.0 when pi_cur == pi_ref, with zero Monte-Carlo variance and zero off-policy bias."""
    if not kl_cur or not kl_ref:
        return torch.zeros((), dtype=torch.float32)
    assert len(kl_cur) == len(kl_ref), f"KL prefix mismatch: {len(kl_cur)} vs {len(kl_ref)}"
    tot_kl = None
    tot_n = 0.0
    for (nm1, lg1, u1), (nm2, lg2, u2) in zip(kl_cur, kl_ref):
        assert nm1 == nm2, f"KL head mismatch: {nm1} vs {nm2}"
        u = (u1 & u2).bool()
        if not bool(u.any()):
            continue
        l1 = lg1[u].float()
        l2 = lg2[u].float()
        # Shared valid support mask (ignore closed NEG entries cleanly)
        ok = (l1 > NEG / 2) & (l2 > NEG / 2)
        l1 = l1.masked_fill(~ok, NEG)
        l2 = l2.masked_fill(~ok, NEG)
        log_p = F.log_softmax(l1, dim=-1)
        log_q = F.log_softmax(l2, dim=-1)
        p = log_p.exp()
        step_kl = torch.where(ok, p * (log_p - log_q), torch.zeros_like(p)).sum(dim=-1).clamp(min=0.0)
        s = step_kl.sum()
        tot_kl = s if tot_kl is None else (tot_kl + s)
        tot_n += float(u.sum().item())
    if tot_kl is None or tot_n <= 0.0:
        return torch.zeros((), dtype=torch.float32)
    return tot_kl / tot_n


class NullHeads:
    """Heads of zeros: the walk run with given choices and no network (the formula, the plain operators)."""

    def __init__(self, B, K, G, device):
        c = cfg()
        self.B, self.K, self.G, self.dev = B, K, G, device
        self.S, self.C = int(c["sectors"]), int(c["cells"])

    def _z(self, *shape):
        return torch.zeros(shape, device=self.dev)

    def keep_logits(self, tok, numbers):
        return self._z(tok.shape[0], tok.shape[1], 3)

    def cq(self, x):
        return self._z(x.shape[0], Q)

    def ck(self, x):
        return self._z(x.shape[0], x.shape[1], Q)

    tq = cq
    tk = ck

    def tnone(self, x):
        return self._z(x.shape[0], 1)

    def mix(self, x):
        return torch.zeros_like(x)

    tmix = mix

    def form(self, x):
        return self._z(x.shape[0], len(FORMS))

    def form_emb(self, i):
        return self._z(i.shape[0], _w())

    def turn(self, x):
        return self._z(x.shape[0], self.S)

    turn_emb = form_emb

    def where(self, h, fmap, extra=None):
        return self._z(h.shape[0], self.C * self.C)

    near_w = 0.0
    empty_b = 0.0
    count_w = 0.0
    tnear_w = 0.0
    tkeep_b = 0.0

    def join(self, x):
        return torch.zeros_like(x)

    def cmd(self, x):
        return self._z(x.shape[0], _w())

    def verb(self, x):
        return self._z(x.shape[0], len(DC.VERBS))

    def pace(self, x):
        return self._z(x.shape[0], len(DC.PACES))


def null_enc(B, K, G, device):
    W = _w()
    return {"units": torch.zeros((B, K, W), device=device), "tokens": torch.zeros((B, G, W), device=device), "map": None}


class OperativeNet(nn.Module):
    def __init__(self, card=True):
        super().__init__()
        self.enc = Encoder(card)
        self.heads = Heads()

    def forward(self, inp, ctx, act=None, greedy=False, labels=None,
                verbs_open=None, max_changes=None, g_order=None, collect_kl=False,
                force_keep=None, collect_group_steps=False, strict_given=False, return_aux=True):
        enc = self.enc(inp)
        return choose(enc, inp, ctx, self.heads, act, greedy, labels,
                      verbs_open=verbs_open, max_changes=max_changes, g_order=g_order,
                      collect_kl=collect_kl, force_keep=force_keep,
                      collect_group_steps=collect_group_steps, strict_given=strict_given, return_aux=return_aux,
                      fast_infer=not self.training and not torch.is_grad_enabled()), enc


class OperativeCritic(nn.Module):
    def __init__(self, card=True):
        super().__init__()
        self.enc = Encoder(card)
        self.value = nn.Linear(_w(), 1)

    def forward(self, inp):
        return self.value(self.enc(inp)["summary"])[:, 0]


def report(net):
    c = lambda m: sum(p.numel() for p in m.parameters())                    # noqa: E731
    e = net.enc
    out = {"analysis_frozen": c(e.analysis), "squeeze_frozen": c(e.squeeze), "map": c(e.map),
           "record": c(e.record), "tokens": e.number.numel() + c(e.token), "summary": c(e.summary),
           "council": c(e.council), "heads": c(net.heads)}
    out["total"] = c(net)
    out["to_train"] = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return out
