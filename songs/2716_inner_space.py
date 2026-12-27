"""A surgeon's camera the size of a pill. One cold white headlamp noses forward down a soft,
wet coral tunnel whose muscular rings squeeze shut ahead of it and relax just in time,
with only plum dark beyond the beam. Little bronchial branches snap open left and right on
the hats, revealing something pulsing inside. Before a drop the tunnel constricts tight
around the tiny lamp. At the drop the capsule bursts out into a huge crimson chamber whose
walls kick like a heart, alternating ventricular chambers, rotating arterial ribs, and twin
vaults on the second drop while the tiny cold headlamp hangs in the open dark."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Inner Space - Original Mix", "artist": "Apex", "bpm": 172.0, "seconds": 379}
SWATCHES = {
    "lamp": "#e6fbff",
    "coral": "#ff5e4d",
    "crimson": "#dc0a22",
    "plum": "#5a0e44",
    "pulse": "#ffa888",
}
KNOBS = {
    "squeeze": Knob(1.0, 0.3, 1.8),
    "lamp": Knob(1.0, 0.4, 1.8),
}
PADS = {
    "branch": Pad("fire", "coral"),
    "scope": Pad("hold", "lamp"),
}


def paint(rgb, tone, much, where=None):
    """Add colour only on lit pixels for speed."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        w = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = np.flatnonzero(z > 0.72)
    back = np.flatnonzero(z < -0.72)
    zrails = np.flatnonzero((np.abs(z) <= 0.85) & (~at.post))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.4))
    sides = np.flatnonzero(np.abs(x) > 0.82)
    return {
        "hero": Hero("lead", 650, 1250),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "ang_xy": np.arctan2(y, x).astype(np.float32),
        "front": front,
        "back": back,
        "zrails": zrails,
        "posts": posts,
        "front_posts": front_posts,
        "sides": sides,
        "corners": np.flatnonzero(at.corner),
        "clock": 0.0,
        "travel": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_side": 1.0,
        "burst": 9.0,
        "lamp_pos": np.array([0.0, 0.45, 1.0], np.float32),
        "lamp_goal": np.array([0.0, 0.45, 1.0], np.float32),
        "flare": 0.0,
        "branch_l": 0.0,
        "branch_r": 0.0,
        "branch_y": 0.0,
        "branch_pad": 0.0,
        "bass": 0.0,
        "note_idx": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, travel=0.0, kick=9.0, snap=9.0, burst=9.0,
            flare=0.0, branch_l=0.0, branch_r=0.0, branch_pad=0.0, bass=0.0,
        )

    squeeze_k = f.knob["squeeze"]
    lamp_k = f.knob["lamp"]
    scope_hold = f.pad["scope"].held
    if f.pad["branch"].pressed:
        st["branch_pad"] = 1.0

    st["clock"] += beats * way
    st["travel"] += beats * way * (0.42 + 0.68 * s.drive + 0.35 * ear.rumble)
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if s.drop:
        st["burst"] = 0.0
        st["flare"] = 1.0
    st["burst"] += beats
    st["flare"] *= np.exp(-beats / 0.5)
    st["branch_pad"] *= np.exp(-beats / 1.3)

    # Bronchial side branches snap open on hi-hats
    if ear.air > 0.38 and (ear.air > 0.52 or ear.snap):
        if int(st["clock"] * 2) % 2 == 0:
            st["branch_l"] = max(st["branch_l"], min(1.0, 0.55 + 0.55 * ear.air))
        else:
            st["branch_r"] = max(st["branch_r"], min(1.0, 0.55 + 0.55 * ear.air))
        st["branch_y"] = 0.62 * np.sin(st["clock"] * 1.15)
    st["branch_l"] *= np.exp(-beats / 0.75)
    st["branch_r"] *= np.exp(-beats / 0.75)

    # Pill headlamp navigation: tiny camera nosing round the front edges, snapping on lead notes
    if h.note or s.drop:
        st["flare"] = 1.0
        st["note_idx"] += 1
        ang = (h.pitch * 1.7 - 0.85) * np.pi + 0.6 * (st["note_idx"] % 3 - 1)
        st["lamp_goal"] = np.array([np.cos(ang) * 0.96, np.sin(ang) * 0.96, 1.0], np.float32)
    else:
        a = st["clock"] * (0.26 if s.storm < 0.5 else 0.38)
        st["lamp_goal"] = np.array([np.cos(a) * 0.95, np.sin(a * 0.73) * 0.95, 1.0], np.float32)
    st["lamp_pos"] += (st["lamp_goal"] - st["lamp_pos"]) * (1.0 - np.exp(-beats / 0.42))

    alive = 0.28 + 0.72 * min(1.0, 3.2 * f.energy)
    constrict = 0.0
    if s.togo < 12.0 and s.since > 20.0:
        constrict = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))

    raging = s.storm > 0.52 and s.drops > 0 and constrict < 0.45
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4

    x, y, z = st["x"], st["y"], st["z"]
    lamp_d = np.sqrt(
        np.square(x - st["lamp_pos"][0])
        + np.square(y - st["lamp_pos"][1])
        + np.square((z - 1.0) * 0.85)
    )
    beam_r = (0.58 + 0.18 * st["flare"] + (0.35 if scope_hold else 0.0)) * lamp_k
    lit_by_lamp = np.clip((beam_r - lamp_d) / max(beam_r, 0.15), 0.0, 1.0)

    if not raging:
        # =================================================================================
        # TUNNEL PHASE: Crisp peristaltic rings in the dark, coral near lamp, plum beyond
        # =================================================================================
        open_scale = 1.0 - 0.72 * constrict

        # 1. Sharp peristaltic muscle rings advancing forward along the 4 depth rails
        zr = st["zrails"]
        zz = z[zr]
        phase_z = (zz * 0.95 - st["travel"] * 0.55) % 1.0
        ring_w = (0.105 + 0.055 * st["bass"] * squeeze_k) * open_scale
        ring = np.clip((ring_w - np.abs(phase_z - 0.5)) * 28.0, 0.0, 1.0)
        near_l = lit_by_lamp[zr]
        z_power = alive * (0.45 + 0.55 * max(s.drive, 0.25)) * open_scale
        paint(rgb, c["plum"], ring * (1.0 - 0.8 * near_l) * 0.78 * z_power, zr)
        paint(rgb, c["coral"], ring * (0.28 + 0.95 * near_l) * z_power, zr)

        # 2. Front-face squeezing sphincter jaws: two opposing coral arcs that pinch and relax
        fr = st["front"]
        ang_f = st["ang_xy"][fr]
        # Two narrow muscular folds creeping round the front perimeter, leaving wide dark gaps
        jaw_phase = st["travel"] * 0.85
        fold = np.abs(np.sin(ang_f - jaw_phase))
        squeeze_t = (0.32 + 0.14 * st["bass"] * squeeze_k) * open_scale
        jaw = np.clip((squeeze_t - fold) * 14.0, 0.0, 1.0)
        # Kick sends a crisp short coral pinch up the two front posts
        k_front = float(np.exp(-st["kick"] / 0.36)) * s.drive * open_scale
        pinch_y = 0.85 - 1.45 * min(1.0, st["kick"] * 1.4)
        pinch = np.clip((0.18 - np.abs(y[fr] - pinch_y)) * 16.0, 0.0, 1.0) * k_front
        near_f = lit_by_lamp[fr]
        paint(rgb, c["plum"], jaw * (1.0 - 0.75 * near_f) * 0.62 * alive * open_scale, fr)
        paint(rgb, c["coral"], (jaw * (0.38 + 0.85 * near_f) * 0.82 + pinch * 0.95) * alive, fr)
        paint(rgb, c["pulse"], pinch * near_f * 0.75 * alive, fr)

        # 3. Little bronchial branches opening left and right on the hats (crisp short slits)
        for side_sign, lvl in ((-1.0, st["branch_l"]), (1.0, st["branch_r"])):
            lvl = max(lvl, st["branch_pad"])
            if lvl > 0.06 and open_scale > 0.22:
                sd = st["sides"]
                mask_s = (x[sd] * side_sign > 0.0) & (np.abs(y[sd] - st["branch_y"]) < (0.24 + 0.14 * lvl))
                if np.any(mask_s):
                    idx = sd[mask_s]
                    rim = np.clip((0.23 + 0.13 * lvl - np.abs(y[idx] - st["branch_y"])) * 14.0, 0.0, 1.0)
                    paint(rgb, c["crimson"], rim * lvl * 0.9 * alive * open_scale, idx)
                    paint(rgb, c["pulse"], (rim > 0.72) * lvl * 0.7 * alive * open_scale, idx)
    else:
        # =================================================================================
        # DROP / CHAMBER PHASE: Crisp dark crimson chamber walls kicking on every beat
        # =================================================================================
        beat_pulse = float(np.exp(-st["kick"] / 0.40))
        dub = float(np.exp(-abs(st["kick"] - 0.46) / 0.11)) * 0.62
        heart = min(1.3, (beat_pulse + dub) * squeeze_k)
        chamber_alive = alive * (0.85 + 0.25 * s.drive)

        # 1. Beating outer chamber corners ONLY on the cardiac pulse (real dark between kicks!)
        cn = st["corners"]
        c_hit = np.clip((heart - 0.25) * 1.4, 0.0, 1.1)
        paint(rgb, c["crimson"], c_hit * chamber_alive * np.where(z[cn] > 0, 1.05, 0.55), cn)

        # 2. The huge chamber wall kicks hard on every beat, with crisp dark gaps around it
        if act == 0:
            # Systolic heart wall: crisp crimson-coral wave sweeps up the front face & far wall kicks!
            wave_y = -1.05 + 2.25 * min(1.0, st["kick"] * 1.45)
            for face_idx, weight in ((st["front"], 1.08), (st["back"], 0.72)):
                band = np.clip((0.28 + 0.14 * st["bass"] - np.abs(y[face_idx] - wave_y)) * 10.0, 0.0, 1.0)
                # Far wall echo half a beat offset so the back kicks in answer
                back_y = 1.05 - 2.25 * min(1.0, ((st["kick"] + 0.5) % 1.0) * 1.45)
                band2 = np.clip((0.20 - np.abs(y[face_idx] - back_y)) * 12.0, 0.0, 1.0) * (0.55 if weight < 1.0 else 0.32)
                paint(rgb, c["crimson"], np.maximum(band * 1.1, band2) * weight * chamber_alive, face_idx)
                paint(rgb, c["coral"], band * (0.45 + 0.65 * heart) * weight * chamber_alive, face_idx)
        elif act == 1:
            # Alternating left/right ventricular ribs every 2 beats (opposite half stays dark!)
            half_sign = 1.0 if (ear.beats // 2) % 2 == 0 else -1.0
            active_half = (x * half_sign) > 0.15
            ribs = np.clip((0.20 + 0.08 * heart - np.abs((y * 1.5 - st["clock"] * 0.45) % 1.0 - 0.5)) * 16.0, 0.0, 1.0)
            front_boost = np.where(z > 0.0, 1.08, 0.52)
            paint(rgb, c["crimson"], active_half * ribs * (0.7 + 0.55 * heart) * front_boost * chamber_alive)
            paint(rgb, c["coral"], active_half * (ribs > 0.65) * heart * 0.75 * front_boost * chamber_alive)
            # Resting side gets only a tiny dim plum rib near the front corner
            paint(rgb, c["plum"], (~active_half) * (z > 0.75) * (np.abs(y) > 0.72) * 0.42 * chamber_alive)
        elif act == 2:
            # Rotating arterial rib cage: two crisp thin tilted muscle hoops cutting the dark
            t_rot = st["clock"] * 0.24
            q1 = turned(st["xyz"], t_rot, 0.65 + 0.22 * np.sin(t_rot * 1.3), 0.35)
            q2 = turned(st["xyz"], -t_rot * 0.8 + 1.2, 1.05, -0.4)
            s1 = inside(slab(q1, 0.13 + 0.08 * heart), edge=0.025)
            s2 = inside(slab(q2, 0.11 + 0.06 * st["bass"]), edge=0.025)
            front_boost = np.where(z > 0.0, 1.08, 0.58)
            paint(rgb, c["crimson"], np.maximum(s1, s2) * (0.72 + 0.48 * heart) * front_boost * chamber_alive)
            paint(rgb, c["coral"], (s1 * s2) * 1.15 * front_boost * chamber_alive)
        else:
            # Ventricular surge: one sharp concentric crimson ring radiating from front center to far wall
            dist_c = np.sqrt(x * x + y * y + np.square(z - 0.9) * 0.65)
            ring_pos = (st["kick"] * 1.85) % 2.4
            shell = np.clip((0.24 - np.abs(dist_c - ring_pos)) * 11.0, 0.0, 1.0)
            paint(rgb, c["crimson"], shell * (0.78 + 0.48 * heart) * chamber_alive)
            paint(rgb, c["coral"], shell * (z > 0.2) * (0.45 + 0.55 * heart) * chamber_alive)

        # 3. Second drop signature: crisp crimson vaulted arches on top & bottom front rails + thin peach seam
        if second:
            vault = (np.abs(y) > 0.86) & (np.abs(x) < (0.48 + 0.42 * st["bass"])) & (z > 0.45)
            paint(rgb, c["crimson"], vault.astype(np.float32) * (0.65 + 0.55 * heart) * chamber_alive)
            seam = np.clip((0.065 + 0.045 * st["flare"] - np.abs(y)) * 28.0, 0.0, 1.0) * (z > 0.72)
            paint(rgb, c["coral"], seam * (0.5 + 0.55 * heart) * chamber_alive)

        # 4. Snare aortic valve snap: narrow coral-peach slash whipping across front edges (NOT white)
        if st["snap"] < 0.65:
            sw = float(np.exp(-st["snap"] / 0.20))
            sweep_x = st["snap_side"] * (-1.05 + 2.1 * min(1.0, st["snap"] * 2.2))
            valve = np.clip((0.18 - np.abs(x - sweep_x)) * 14.0, 0.0, 1.0) * np.where(z > 0.2, 1.0, 0.32)
            paint(rgb, c["coral"], valve * sw * 0.95 * chamber_alive)
            paint(rgb, c["pulse"], (valve > 0.7) * sw * 0.65 * chamber_alive)

        # 5. Sparse dark arterial pulses along depth rails linking front to far wall
        zr = st["zrails"]
        tendril = np.clip((0.13 - np.abs((z[zr] * 0.8 - st["travel"] * 0.7) % 1.0 - 0.5)) * 22.0, 0.0, 1.0)
        paint(rgb, c["plum"], tendril * 0.58 * chamber_alive, zr)
        paint(rgb, c["crimson"], tendril * st["bass"] * 0.82 * chamber_alive, zr)

        # 6. Branch pad burst in chamber mode
        if st["branch_pad"] > 0.05:
            sd = st["sides"]
            wave = np.clip((0.24 - np.abs(np.abs(y[sd]) - (1.0 - st["branch_pad"]))) * 12.0, 0.0, 1.0)
            paint(rgb, c["coral"], wave * st["branch_pad"] * 0.95 * chamber_alive, sd)

    # --- Drop emergence shockwave: hollow hot crimson-coral ring blowing walls out (NO whiteout!) ---
    if st["burst"] < 2.6:
        b_rad = 0.22 + 1.35 * st["burst"]
        dist_f = np.sqrt(x * x + y * y + np.square(z - 1.0) * 0.55)
        shock = np.clip((0.22 - np.abs(dist_f - b_rad)) * 14.0, 0.0, 1.0) * np.clip((2.6 - st["burst"]) / 1.4, 0.0, 1.0)
        paint(rgb, c["crimson"], shock * 1.15 * alive)
        paint(rgb, c["coral"], (shock > 0.55) * 0.95 * alive)

    # Fade background cleanly before a drop (Score.light)
    rgb *= s.light

    # =====================================================================================
    # HERO: THE TINY COLD WHITE PILL HEADLAMP (pinprick of surgical white in wet crimson/coral)
    # =====================================================================================
    core_r = (0.19 + 0.08 * st["flare"] + 0.06 * h.level + (0.14 if scope_hold else 0.0)) * lamp_k
    core = np.clip((core_r - lamp_d) * (16.0 / max(lamp_k, 0.4)), 0.0, 1.0)
    # Warm coral-peach rim right where the surgical beam hits wet tissue
    rim_ring = np.clip((core_r * 1.85 - lamp_d) * 7.0, 0.0, 1.0) * (1.0 - core) * (0.35 + 0.45 * st["flare"])
    lamp_bright = (0.78 + 0.35 * st["flare"] + 0.20 * h.level) * alive * s.hero_light

    cut = np.clip(core * 0.85, 0.0, 0.90)[:, None]
    rgb *= 1.0 - cut
    paint(rgb, c["coral"], rim_ring * 0.65 * lamp_bright)
    paint(rgb, c["lamp"], core * 1.15 * lamp_bright)

    # Thin endoscopic scan ray on lead flares or scope hold (front face only, stays crisp!)
    if (raging and (st["flare"] > 0.28 or h.on)) or scope_hold:
        beam_ang = st["clock"] * (0.52 if second else 0.34) * (1.35 if scope_hold else 1.0)
        q_beam = turned(st["xyz"], beam_ang, 0.24 * np.sin(beam_ang * 1.6), 0.14)
        sliver = inside(slab(q_beam, (0.045 + 0.03 * st["flare"]) * lamp_k), edge=0.015) * (z > 0.65)
        paint(rgb, c["lamp"], sliver * (0.45 + 0.55 * max(st["flare"], 0.6 if scope_hold else 0.0)) * lamp_bright)
