"""The dance of death on a chapel wall: a chain of medieval figures holds hands along the crowd-facing skyline
and posts — a tall purple bishop, a flour-white miller, a short cobalt-blue child — with a bony ivory skeleton
(segmented ribs and kicked-out knees) standing between each pair and leading the procession. Every note of the
iconic synth riff snaps the whole chain one crisp step forward. At the drop, flesh and bone swap places for a
bar and the living seize the lead in blazing purple, white, and blue across the chapel wall and vaulted arches."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, skin, slab, turned

API = 1
SONG = {"title": 'Rhythm Is A Dancer - 7" Edit', "artist": "SNAP!", "bpm": 124.25, "seconds": 225}
SWATCHES = {
    "bishop": "#8e24ff",
    "miller": "#e8effa",
    "child": "#1890ff",
    "bone": "#f4e2b4",
    "chapel": "#581632",
}
KNOBS = {
    "stride": Knob(1.0, 0.2, 2.0),
    "fresco": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "swap": Pad("toggle", "bishop"),
    "step": Pad("fire", "bone"),
}

N_SLOTS = 6  # 0:bone, 1:bishop, 2:bone, 3:miller, 4:bone, 5:child


def add(rgb, col, mask, where=None):
    if np.ndim(mask) == 0:
        v = float(mask)
        if v > 0.008:
            if where is None:
                rgb += col * v
            else:
                rgb[where] += col * v
        return
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += mask[lit, None].astype(np.float32) * col


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    # Perimeter angle 0..1 starting at front-center (x=0, z=+1) and going evenly round the square
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    ax, az = x / big, z / big
    perim = np.where(
        az >= np.abs(ax), 1.0 + ax,
        np.where(ax >= np.abs(az), 3.0 - az,
                 np.where(az <= -np.abs(ax), 5.0 - ax, 7.0 + az))
    ) / 8.0
    # Shift so front-center is at 0.0 (wrapping in [0, 1))
    perim = ((perim - 0.125) % 1.0).astype(np.float32)

    front = z > 0.65
    top_ring = np.flatnonzero((y > 0.88) & ~at.post)
    bot_ring = np.flatnonzero((y < -0.88) & ~at.post)
    all_posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_top = np.flatnonzero((y > 0.88) & (z > 0.85))
    front_bot = np.flatnonzero((y < -0.88) & (z > 0.85))
    diag = np.flatnonzero(cube.diagonals)
    top_corners = np.flatnonzero(at.corner & (y > 0.5))

    # Height 0..1 on posts
    y01 = np.clip((y + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    # Ribcage pattern for skeletons on posts: crisp horizontal ivory bars (skull, 3 ribs, bent knees)
    py = y[all_posts]
    skel_ribs = (
        (py > 0.72)  # skull
        | ((py > 0.40) & (py < 0.54))  # rib 1
        | ((py > 0.14) & (py < 0.28))  # rib 2
        | ((py > -0.12) & (py < 0.02))  # pelvis
        | ((py > -0.58) & (py < -0.36))  # bent knees!
        | (py < -0.82)  # feet
    ).astype(np.float32)

    # Top rail strip height (so short figures can sit slightly lower than tall mitres/skulls)
    tr_hi = (y[top_ring] > 0.96).astype(np.float32)

    # Precomputed slot tables (0:bone, 1:bishop, 2:bone, 3:miller, 4:bone, 5:child)
    slot_is_bone = np.array([1, 0, 1, 0, 1, 0], bool)
    slot_lo = np.array([-0.92, -0.78, -0.92, -0.62, -0.92, -0.95], np.float32)
    slot_hi = np.array([0.98, 1.00, 0.98, 0.80, 0.98, 0.18], np.float32)
    ap_fold = (0.75 + 0.25 * np.cos(py * 4.0)).astype(np.float32)
    tr_z_front = (z[top_ring] > 0.5).astype(bool)
    ap_z_front = (z[all_posts] > 0.5).astype(bool)
    br_z_front = (z[bot_ring] > 0.5).astype(bool)

    return {
        "hero": Hero("lead", 300, 950),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "y01": y01,
        "perim": perim,
        "front": front,
        "top_ring": top_ring,
        "tr_hi": tr_hi,
        "tr_z_front": tr_z_front,
        "bot_ring": bot_ring,
        "br_z_front": br_z_front,
        "all_posts": all_posts,
        "ap_z_front": ap_z_front,
        "ap_fold": ap_fold,
        "front_posts": front_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "diag": diag,
        "top_corners": top_corners,
        "skel_ribs": skel_ribs,
        "slot_is_bone": slot_is_bone,
        "slot_lo": slot_lo,
        "slot_hi": slot_hi,
        # Dynamic state
        "clock": 0.0,
        "beat_n": 0,
        "began": 0,
        "pos_goal": 0.0,
        "pos": 0.0,
        "knee": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "flare": 0.0,
        "note_idx": 0,
        "bass": 0.0,
        "swap_bar": 9.0,
        "vault": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    stride_k = f.knob["stride"]
    fresco_k = f.knob["fresco"]

    if f.discontinuity:
        st.update(
            pos_goal=0.0, pos=0.0, knee=0.0, kick=9.0, snap=9.0,
            flare=0.0, bass=0.0, swap_bar=9.0, vault=0.0
        )

    alive = min(1.0, 3.5 * f.energy)
    raging = s.storm > 0.5 and s.drops > 0
    near_drop = (not raging) and (s.togo < 8.0)
    build_hold = np.clip((s.togo - 1.0) / 7.0, 0.22, 1.0) if near_drop else 1.0

    st["clock"] += beats * way
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["swap_bar"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Determine whether flesh & bone have swapped places!
    # At the drop: swap for a bar (4 beats), and in chorus scenes the living keep the lead!
    count = ear.beats - st["began"]
    act = (s.scene + max(0, s.drops - 1)) % 3 if raging else -1
    auto_swap = raging and (st["swap_bar"] < 4.0 or (act == 2 and (count // 4) % 2 == 0))
    swapped = auto_swap ^ bool(f.pad["swap"].active)
    living_lead = raging or swapped
    step_dir = -way if swapped else way

    # --- Every synth note snaps the chain one crisp step forward & kicks knees out! ---
    stepped = False
    if h.note:
        st["flare"] = 1.0
        st["knee"] = 1.0
        st["note_idx"] += 1
        st["pos_goal"] += step_dir * (0.042 * stride_k)
        stepped = True
    if ear.beat:
        st["beat_n"] += 1
        # During rap / non-synth bars, step on the beat so the dance never stalls
        if not stepped and h.since > 0.75 * s.span:
            st["pos_goal"] += step_dir * (0.036 * stride_k)
            st["knee"] = max(st["knee"], 0.75)

    if f.pad["step"].pressed:
        st["pos_goal"] += step_dir * (0.085 * stride_k)
        st["knee"] = 1.0
        st["flare"] = max(st["flare"], 0.90)

    if s.drop:
        st["began"] = ear.beats
        st["swap_bar"] = 0.0
        st["knee"] = 1.0
        # Dramatic instantaneous half-slot jump as flesh & bone trade places!
        st["pos_goal"] += 1.0 / N_SLOTS

    # Crisp rhythmic snap to target position (fast attack so every synth note is visible!)
    st["pos"] += (st["pos_goal"] - st["pos"]) * (1.0 - np.exp(-beats / 0.12))
    st["knee"] *= np.exp(-beats / 0.42)
    st["flare"] *= np.exp(-beats / 0.50)

    # =========================================================================
    # 1. THE CHAIN OF FIGURES HOLDING HANDS ALONG THE SKYLINE & POSTS (vectorized)
    # =========================================================================
    shift = (0.5 / N_SLOTS) if swapped else 0.0
    pos = st["pos"] + shift

    # 6-slot colour table: 0:bone, 1:bishop, 2:bone, 3:miller, 4:bone, 5:child
    pal = np.stack((c["bone"], c["bishop"], c["bone"], c["miller"], c["bone"], c["child"])).astype(np.float32)
    is_bone_tbl = st["slot_is_bone"]

    pwr = alive * (min(1.0, 0.88 + 0.30 * s.storm) if raging else build_hold * (0.50 + 0.34 * s.drive))
    back_mul = np.float32(0.58 if raging else 0.14)
    bone_w = np.float32((0.55 if living_lead else 1.15) * (0.75 + 0.35 * st["knee"]) * (0.34 if (st["swap_bar"] < 4.0 and raging) else 1.0))
    live_w = np.float32((1.18 if living_lead else 0.78) * fresco_k * (0.75 + 0.30 * ear.thump))

    # --- 1a. SKYLINE (Top Ring): heads/shoulders of the chain + clasped hands between them ---
    tr = st["top_ring"]
    tr_u = (st["perim"][tr] - pos) % 1.0
    tr_slot_f = tr_u * N_SLOTS
    tr_slot = np.floor(tr_slot_f).astype(int) % N_SLOTS
    tr_in = tr_slot_f - np.floor(tr_slot_f)
    tr_front = np.where(st["tr_z_front"], np.float32(1.15), back_mul)

    # Clasped hands holding at the seam between every pair (tr_in near 0 or 1)
    hand_d = np.minimum(tr_in, 1.0 - tr_in)
    hands = np.clip(1.0 - hand_d / 0.068, 0.0, 1.0) * (0.45 + 0.55 * st["knee"])
    hand_col = c["miller"] if living_lead else c["bone"]
    add(rgb, hand_col, hands * tr_front * pwr * 0.68, tr)

    tr_is_b = is_bone_tbl[tr_slot]
    half_w = np.where(tr_is_b, 0.19, 0.23 if living_lead else 0.18).astype(np.float32)
    dist_c = np.abs(tr_in - 0.5)
    body = np.clip(1.0 - dist_c / half_w, 0.0, 1.0)
    # Skeleton skull peak; child sits lower on the rail
    body *= np.where(tr_is_b, 0.42 + 0.58 * (dist_c < 0.095), np.where(tr_slot == 5, 1.0 - 0.68 * st["tr_hi"], 1.0))
    tr_amp = body * np.where(tr_is_b, bone_w, live_w) * tr_front * np.float32(pwr)
    lit_tr = np.flatnonzero(tr_amp > 0.008)
    if lit_tr.size:
        rgb[tr[lit_tr]] += pal[tr_slot[lit_tr]] * tr_amp[lit_tr, None]

    # --- 1b. THE FOUR POSTS: full tall/short vertical figures standing on the chapel wall ---
    ap = st["all_posts"]
    ap_u = (st["perim"][ap] - pos) % 1.0
    ap_slot = (np.floor(ap_u * N_SLOTS).astype(int)) % N_SLOTS
    ap_y = st["y"][ap]
    ap_front = np.where(st["ap_z_front"], np.float32(1.15), back_mul)
    bounce = np.float32(0.12 * st["knee"] * (1.0 if (st["note_idx"] % 2 == 0) else -1.0))

    ap_is_b = is_bone_tbl[ap_slot]
    in_h = (ap_y >= (st["slot_lo"][ap_slot] + 0.5 * bounce)) & (ap_y <= (st["slot_hi"][ap_slot] + bounce))
    fig = in_h.astype(np.float32) * np.where(ap_is_b, st["skel_ribs"], st["ap_fold"])
    ap_amp = fig * np.where(ap_is_b, bone_w, live_w) * ap_front * np.float32(pwr)
    lit_ap = np.flatnonzero(ap_amp > 0.008)
    if lit_ap.size:
        rgb[ap[lit_ap]] += pal[ap_slot[lit_ap]] * ap_amp[lit_ap, None]

    # =========================================================================
    # 2. FLOOR KNEES & CHAPEL STONE BASS (Bottom Ring)
    # =========================================================================
    br = st["bot_ring"]
    br_u = (st["perim"][br] - pos) % 1.0
    br_slot_f = br_u * N_SLOTS
    br_slot = np.floor(br_slot_f).astype(int) % N_SLOTS
    br_in = br_slot_f - np.floor(br_slot_f)
    br_front = np.where(st["br_z_front"], np.float32(1.15), np.float32(0.45 if raging else 0.12))

    knee_kick = 0.14 + 0.15 * st["knee"]
    knees = np.maximum(
        np.clip(1.0 - np.abs(br_in - (0.5 - knee_kick)) / 0.085, 0.0, 1.0),
        np.clip(1.0 - np.abs(br_in - (0.5 + knee_kick)) / 0.085, 0.0, 1.0),
    )
    br_is_b = is_bone_tbl[br_slot]
    if not living_lead:
        br_amp = br_is_b * knees * np.float32((0.65 + 0.45 * ear.thump) * pwr) * br_front
        add(rgb, c["bone"], br_amp, br)
    else:
        br_w = np.where(br_is_b, np.float32(0.38), np.float32(0.85 + 0.40 * ear.thump))
        br_amp = knees * br_w * br_front * np.float32(pwr)
        lit_br = np.flatnonzero(br_amp > 0.008)
        if lit_br.size:
            rgb[br[lit_br]] += pal[br_slot[lit_br]] * br_amp[lit_br, None]

    # Chapel floor bass pulse (deep stained burgundy along front bottom rail on kick)
    if s.drive > 0.35 and st["kick"] < 0.65:
        kf = np.clip(1.0 - st["kick"] / 0.65, 0.0, 1.0)
        fb = st["front_bot"]
        arch = 0.40 + 0.60 * np.cos(st["x"][fb] * np.pi)
        add(rgb, c["chapel"], arch * kf * (0.50 + 0.50 * st["bass"]) * pwr * fresco_k, fb)

    # =========================================================================
    # 3. CHORUS / DROP CHAPEL ARCHITECTURE (Vaulted Arches, Living Swap Burst & Claps)
    # =========================================================================
    if raging:
        block8 = (count // 8) % 2
        # Swap bar flash (first 2.6 beats of drop): living colours surge cleanly from top/bottom
        if st["swap_bar"] < 2.6:
            sf = np.clip(1.0 - st["swap_bar"] / 2.6, 0.0, 1.0)
            wave = np.clip(1.0 - np.abs(st["y"] - (1.0 - 0.85 * st["swap_bar"])) / 0.22, 0.0, 1.0)
            add(rgb, c["bishop"], wave * (st["x"] < 0.0) * sf * 1.15)
            add(rgb, c["child"], wave * (st["x"] >= 0.0) * sf * 1.15)
            add(rgb, c["miller"], np.clip(1.0 - np.abs(st["y"] + (1.0 - 0.85 * st["swap_bar"])) / 0.14, 0.0, 1.0) * sf * 0.90)

        if act == 0:
            # Scene 0: Stained-glass lancet arches pulse across front & side rails on the bass
            arch_u = np.abs(np.sin(st["perim"] * np.pi * 6.0 - st["pos"] * np.pi * 2.0))
            lancet = (arch_u > (0.72 - 0.18 * st["bass"])).astype(np.float32) * (np.abs(st["y"]) > 0.78)
            col_a = c["bishop"] if not block8 else c["child"]
            add(rgb, col_a, lancet * np.where(st["front"], 0.95, 0.45) * pwr * 0.80 * fresco_k)
        elif act == 1:
            # Scene 1: Turning Gothic Rib-Vault Plane sweeping overhead in ivory & bishop purple
            st["vault"] += beats * way * (0.78 if not block8 else -0.78)
            q = turned(st["xyz"], yaw=st["vault"], pitch=0.62 * np.sin(st["vault"] * 0.7), roll=0.25)
            rib = skin(slab(q, 0.22 + 0.10 * ear.thump), 0.095)
            add(rgb, c["bishop"], rib * (st["y"] > -0.2) * pwr * 1.05 * fresco_k)
            add(rgb, c["bone"], rib * (st["y"] <= -0.2) * pwr * 0.85)
        else:
            # Scene 2: Alternating Flesh & Bone Call-and-Response on Front & Side Rails
            half_m = (st["x"] > 0.0) if (st["beat_n"] % 2 == 0) else (st["x"] <= 0.0)
            stripes = ((st["y"] * 2.5 - st["clock"] * 0.9) % 1.0) < 0.34
            add(rgb, c["child"] if block8 else c["bishop"], half_m * stripes * st["front"] * pwr * 0.95 * fresco_k)
            add(rgb, c["bone"], (~half_m) * stripes * (st["z"] > 0.0) * pwr * 0.70)

        # Snare / clap: joined hands clap in the gothic corner X-braces!
        if st["snap"] < 0.50:
            sf = np.clip(1.0 - st["snap"] / 0.50, 0.0, 1.0)
            dg = st["diag"]
            sel = (st["z"][dg] > 0.0) if (st["beat_n"] % 2 == 0) else (st["y"][dg] > 0.0)
            clap_col = c["miller"] if living_lead else c["bone"]
            add(rgb, clap_col, sel * sf * pwr * 0.95, dg)

    # =========================================================================
    # 4. DIM FOR BUILD BLACKOUT, THEN SYNTH RIFF HERO NOTE-FOR-NOTE ON TOP
    # =========================================================================
    rgb *= s.light

    # Hero: SNAP!'s iconic synth riff hits note-for-note as a sharp stepping block on the front skyline & posts!
    hero_pow = max(st["flare"], 0.55 * h.level * h.on) * s.hero_light * alive
    if hero_pow > 0.03:
        # Pitch maps across the front top rail (left to right) so every note of the melody is readable visually!
        ft = st["front_top"]
        note_x = -0.82 + 1.64 * h.pitch
        hit_top = np.clip(1.0 - np.abs(st["x"][ft] - note_x) / 0.24, 0.0, 1.0)
        rgb[ft] *= (1.0 - 0.65 * hit_top * hero_pow)[:, None]
        lead_col = c["miller"] if living_lead else c["bone"]
        add(rgb, lead_col, hit_top * hero_pow * 1.20, ft)
        # And the matching front post kicks its knees out bright on the exact note!
        fp = st["front_posts"]
        side_m = (st["x"][fp] > 0.0) if (st["note_idx"] % 2 == 0) else (st["x"][fp] <= 0.0)
        knee_y = -0.55 + 1.15 * h.pitch
        hit_p = np.clip(1.0 - np.abs(st["y"][fp] - knee_y) / 0.22, 0.0, 1.0) * side_m
        rgb[fp] *= (1.0 - 0.60 * hit_p * hero_pow)[:, None]
        accent = (c["bishop"], c["child"], c["miller"])[st["note_idx"] % 3] if living_lead else c["bone"]
        add(rgb, accent, hit_p * hero_pow * 1.15, fp)
