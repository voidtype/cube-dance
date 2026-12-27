"""All in: tall stacks of bottle-green and ivory poker chips riffle under a slanted black hat brim.

In the intro and breakdown, tall stacks of discrete alternating bottle-green and ivory chips rise
on the front posts under a hard slanted black shadow plane—a hat brim tipped low with a crisp
ivory-brass edge cutting diagonally across the cube—while individual chips click back and forth
along the front rail between the two stacks. Before a drop the brim pulls lower over the stacks,
darkening the upper cube as the riffle quickens. At the drop the brim tips straight up off the
frame, four stacks shove across the floor in one blazing push, and sixteen tumbled chips spill
and clatter around the floor and depth rails. Through the DnB drops, kicks slam all four stacks
up the posts, snares rake bursts of ivory and crimson chips across the front top and bottom rails,
bass drives emerald felt bars along the table perimeter, and each horn stab brands a gold dealer
mark on the front face. The second drop raises the stakes: crimson and brass high-roller stacks
overtake the posts and chips clatter across both floor and ceiling rails.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Gambino - Original Mix", "artist": "DC Breaks", "bpm": 174.0, "seconds": 244}
SWATCHES = {
    "felt": "#00bd52",
    "ivory": "#f7efd0",
    "crimson": "#ff1832",
    "brass": "#ffba24",
}
KNOBS = {
    "stacks": Knob(1.0, 0.3, 1.5),
    "riffle": Knob(1.0, 0.2, 2.0),
}
PADS = {
    "allin": Pad("fire", "ivory"),
    "brim": Pad("hold", "felt"),
}


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    rgb[idx] += much[lit].astype(np.float32)[:, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    posts = np.flatnonzero(at.post)
    fposts = np.flatnonzero(at.post & (z > 0.72))
    floor = np.flatnonzero((~at.post) & (y < -0.78))
    ceil = np.flatnonzero((~at.post) & (y > 0.78))
    ffloor = np.flatnonzero((~at.post) & (y < -0.78) & (z > 0.72))
    fceil = np.flatnonzero((~at.post) & (y > 0.78) & (z > 0.72))
    fcorners = np.flatnonzero(at.corner & (z > 0.5))

    # Height 0..1 up each post, and discrete chip index (9 chips tall per post)
    h_post = ((y[posts] + 1.0) * 0.5).astype(np.float32)
    chip_u = h_post * 9.0
    chip_id = np.floor(chip_u).astype(np.int32)
    chip_body = np.clip((0.36 - np.abs((chip_u % 1.0) - 0.5)) * 14.0, 0.0, 1.0).astype(np.float32)

    p_front = z[posts] > 0.0
    p_right = x[posts] > 0.0
    post_idx = (np.where(p_front, 0, 2) + np.where(p_right, 1, 0)).astype(np.int32)

    perim_f = (np.arctan2(x[floor], z[floor]) / (2.0 * np.pi) % 1.0).astype(np.float32)
    perim_c = (np.arctan2(x[ceil], z[ceil]) / (2.0 * np.pi) % 1.0).astype(np.float32)

    rng = cube.rng
    spill_ang = rng.random(16).astype(np.float32)
    spill_spd = (0.16 + 0.24 * rng.random(16)).astype(np.float32) * rng.choice([-1.0, 1.0], 16).astype(np.float32)
    spill_col = (np.arange(16) % 3).astype(np.int32)

    return {
        "hero": Hero("stab", 260, 1100),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "posts": posts,
        "fposts": fposts,
        "floor": floor,
        "ceil": ceil,
        "ffloor": ffloor,
        "fceil": fceil,
        "fcorners": fcorners,
        "h_post": h_post,
        "chip_id": chip_id,
        "chip_body": chip_body,
        "post_idx": post_idx,
        "p_front": p_front,
        "perim_f": perim_f,
        "perim_c": perim_c,
        "spill_ang": spill_ang,
        "spill_spd": spill_spd,
        "spill_col": spill_col,
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "bass": 0.0,
        "stab": 0.0,
        "stab_side": 0,
        "riffle_t": 0.0,
        "riffle_dir": 1.0,
        "shove": 9.0,
        "shove_cd": 0.0,
        "brim_h": 0.16,
        "beat_n": 0,
        "stack_h": np.array([0.62, 0.56, 0.20, 0.20], np.float32),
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
            clock=0.0, kick=9.0, snap=9.0, bass=0.0, stab=0.0,
            riffle_t=0.0, shove=9.0, brim_h=0.16, beat_n=0,
        )
        st["stack_h"][:] = (0.62, 0.56, 0.20, 0.20)

    alive = max(0.18, min(1.0, 0.18 + 2.6 * f.energy))
    k_stacks = float(f.knob["stacks"])
    k_riffle = float(f.knob["riffle"])
    hold_brim = bool(f.pad["brim"].held)

    st["clock"] += beats * way
    st["shove_cd"] = max(0.0, st["shove_cd"] - f.dt)
    if f.pad["allin"].pressed and st["shove_cd"] <= 0.0:
        st["shove"] = 0.0
        st["shove_cd"] = 0.45

    if ear.beat:
        st["beat_n"] += 1
        st["riffle_t"] = 0.0
        if st["beat_n"] % 2 == 0:
            st["riffle_dir"] *= -1.0
    else:
        st["riffle_t"] += beats * k_riffle

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] *= -1.0
    else:
        st["snap"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.10 if ear.rumble > st["bass"] else 0.36)))
    if h.note:
        st["stab"] = 1.0
        st["stab_side"] = (st["stab_side"] + 1) % 2
    else:
        st["stab"] = max(st["stab"] * np.exp(-beats / 0.55), 0.35 * h.level if h.on else 0.0)

    raging = s.storm > 0.45 or (s.drops > 0 and s.drive > 0.58)
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4
    pre_drop = s.togo < 8.5 and s.since > 4.0

    if s.drop:
        st["shove"] = 0.0
        st["stab"] = 1.0
    st["shove"] += beats * (1.05 + 0.25 * second)

    # --- Hat Brim Shadow height: slanted low before drops, tips completely off on drop ---
    if hold_brim:
        want_brim = -0.22
    elif pre_drop:
        want_brim = -0.26 + 0.34 * max(0.0, (s.togo - 1.0) / 7.5)
    elif raging:
        if act == 3:
            want_brim = 0.68 + 0.28 * np.sin(st["clock"] * np.pi * 0.5)
        else:
            want_brim = 1.70
    else:
        want_brim = 0.20 - 0.12 * min(1.0, s.calm / 16.0) + 0.12 * s.drive

    brim_rate = 0.18 if want_brim > st["brim_h"] else 0.60
    st["brim_h"] += (want_brim - st["brim_h"]) * (1.0 - np.exp(-beats / brim_rate))
    brim_h = st["brim_h"]

    # --- Stack heights per post (FL, FR, BL, BR) ---
    go = max(s.drive, s.storm)
    k_pump = np.exp(-st["kick"] / 0.52)
    if raging:
        if act == 1:
            odd = (st["beat_n"] % 2 == 0)
            targets = np.array([
                0.96 if odd else 0.46,
                0.46 if odd else 0.96,
                0.48 if odd else 0.84,
                0.84 if odd else 0.48,
            ], np.float32)
        elif act == 2:
            targets = np.array([0.92, 0.92, 0.80, 0.80], np.float32) * (0.72 + 0.30 * k_pump)
        else:
            targets = np.array([
                0.78 + 0.24 * k_pump,
                0.74 + 0.28 * k_pump,
                0.66 + 0.26 * k_pump,
                0.68 + 0.24 * k_pump,
            ], np.float32)
    else:
        # Intro / breakdown: tall front stacks sliced sharply by the slanted hat brim shadow!
        rif = 0.12 * np.sin(st["clock"] * np.pi * 0.5)
        targets = np.array([
            0.76 + rif,
            0.76 - rif,
            0.22 * s.drive,
            0.22 * s.drive,
        ], np.float32)

    targets = np.clip(targets * k_stacks, 0.08, 1.0)
    st["stack_h"] += (targets - st["stack_h"]) * (1.0 - np.exp(-beats / 0.20))

    x, y, z = st["x"], st["y"], st["z"]

    # --- 1. Poker Chip Stacks on the Posts ---
    posts = st["posts"]
    p_h = st["h_post"]
    lim = st["stack_h"][st["post_idx"]]
    in_stack = np.clip((lim - p_h) * 24.0, 0.0, 1.0) * st["chip_body"]
    p_depth = np.where(st["p_front"], 1.0, 0.74 if raging else 0.25).astype(np.float32)

    cid = st["chip_id"]
    is_ivory = ((cid + st["post_idx"] + (st["beat_n"] // 4)) % 2 == 0)
    is_top_chip = (p_h > lim - 0.13) & (p_h <= lim + 0.02)

    stack_lvl = alive * p_depth * (0.68 + 0.38 * k_pump * go)
    if second and raging:
        # Second drop: High-roller crimson & brass stacks with bottle-green base!
        is_crimson = (cid >= 3) & ((cid + st["post_idx"]) % 2 == 0)
        is_brass = (cid >= 3) & ((cid + st["post_idx"]) % 2 == 1)
        is_green = (cid < 3)
        paint(rgb, c["felt"], in_stack * is_green * stack_lvl * 1.05, posts)
        paint(rgb, c["crimson"], in_stack * is_crimson * stack_lvl * 1.18, posts)
        paint(rgb, c["brass"], in_stack * is_brass * stack_lvl * 1.02, posts)
    else:
        use_crimson = is_top_chip & (raging or st["stab"] > 0.35)
        if raging and act == 2:
            use_crimson = use_crimson | ((cid % 3 == 2) & (p_h < lim))
        paint(rgb, c["felt"], in_stack * (~is_ivory) * (~use_crimson) * stack_lvl * 1.08, posts)
        paint(rgb, c["ivory"], in_stack * is_ivory * (~use_crimson) * stack_lvl * 0.94, posts)
        paint(rgb, c["crimson"], in_stack * use_crimson * stack_lvl * 1.15, posts)

    # --- 2. Click-Click-Click Riffle: crisp chips hopping between front stacks before drop (and Scene 1) ---
    if not raging or act == 1:
        rt = min(1.0, st["riffle_t"] * 1.45)
        rx = st["riffle_dir"] * (-0.92 + 1.84 * rt)
        # Two tight riffling chips in flight along the front floor rail (no cluttered full floor!)
        hop1 = np.clip((0.14 - np.abs(x[st["ffloor"]] - rx)) * 18.0, 0.0, 1.0)
        hop2 = np.clip((0.11 - np.abs(x[st["ffloor"]] - (rx - st["riffle_dir"] * 0.36))) * 18.0, 0.0, 1.0)
        chip_col = c["ivory"] if (st["beat_n"] % 2 == 0) else c["felt"]
        paint(rgb, chip_col, hop1 * (0.95 + 0.30 * ear.thump) * alive, st["ffloor"])
        paint(rgb, c["felt"] if (st["beat_n"] % 2 == 0) else c["ivory"], hop2 * 0.65 * alive, st["ffloor"])
        if act == 1 and raging:
            hop_top = np.clip((0.18 - np.abs(x[st["fceil"]] + rx)) * 14.0, 0.0, 1.0)
            paint(rgb, c["brass"], hop_top * 1.05 * alive, st["fceil"])

    # --- 3. Floor Baize & Clattering Spilled Chips (ONLY after drop / shove!) ---
    spill_on = 1.0 if (raging or st["shove"] < 4.5) else 0.0
    if spill_on > 0.02:
        vel = (1.1 + 1.5 * go + 2.4 * np.exp(-st["shove"] / 1.2)) * (1.30 if second else 1.0) * k_riffle
        st["spill_ang"] = (st["spill_ang"] + st["spill_spd"] * beats * way * vel * 0.38) % 1.0

        fl = st["floor"]
        pf = st["perim_f"]
        # Bass drives glowing green casino felt betting boxes along floor perimeter
        if st["bass"] > 0.14:
            b_front = np.where(z[fl] > 0.0, 1.0, 0.50).astype(np.float32)
            box = np.clip((0.28 - np.abs((pf * 8.0) % 1.0 - 0.5)) * 12.0, 0.0, 1.0)
            paint(rgb, c["felt"], box * st["bass"] * b_front * spill_on * 0.85 * alive, fl)

        # Clattering spilled chips around the floor
        d_ang = np.abs((pf[:, None] - st["spill_ang"][None, :] + 0.5) % 1.0 - 0.5)
        chips_m = np.clip((0.028 - d_ang) * 80.0, 0.0, 1.0)
        f_wt = np.where(z[fl] > 0.2, 1.18, 0.68).astype(np.float32)
        c0 = chips_m[:, st["spill_col"] == 0].max(axis=1)
        c1 = chips_m[:, st["spill_col"] == 1].max(axis=1)
        c2 = chips_m[:, st["spill_col"] == 2].max(axis=1)
        paint(rgb, c["felt"], c0 * f_wt * spill_on * alive * 0.98, fl)
        paint(rgb, c["ivory"], c1 * f_wt * spill_on * alive * 1.08, fl)
        paint(rgb, c["crimson"], c2 * f_wt * spill_on * alive * 1.15, fl)

        # Ceiling rail action during Drop 1 (brass accents on kick) & Drop 2 (full flying crimson/brass chip spill!)
        cl = st["ceil"]
        pc = st["perim_c"]
        if second and raging:
            d_c = np.abs((pc[:, None] - ((st["spill_ang"][None, :] + 0.5) % 1.0) + 0.5) % 1.0 - 0.5)
            cm_c = np.clip((0.032 - d_c) * 75.0, 0.0, 1.0)
            c_wt = np.where(z[cl] > 0.2, 1.15, 0.60).astype(np.float32)
            paint(rgb, c["brass"], cm_c[:, st["spill_col"] != 2].max(axis=1) * c_wt * alive, cl)
            paint(rgb, c["crimson"], cm_c[:, st["spill_col"] == 2].max(axis=1) * c_wt * 1.15 * alive, cl)
        elif raging and k_pump > 0.25:
            # First drop: crisp ivory/felt chip beats pulsing on front ceiling rail corners
            c_pip = np.clip((0.30 - np.abs(np.abs(x[st["fceil"]]) - (0.35 + 0.55 * k_pump))) * 12.0, 0.0, 1.0)
            paint(rgb, c["brass"], c_pip * k_pump * 0.85 * alive, st["fceil"])

    # --- 4. Snare: bold clattering chip rake across front ceiling & front floor rails ---
    sn = st["snap"]
    if sn < 1.05 and raging:
        sn_fade = np.clip(1.0 - sn / 1.05, 0.0, 1.0)
        sx = st["snap_dir"] * (-1.05 + 2.10 * min(1.0, sn * 1.5))
        burst_c = np.clip((0.38 - np.abs(x[st["fceil"]] - sx)) * 10.0, 0.0, 1.0)
        seg_c = ((x[st["fceil"]] * 7.0) % 1.0 > 0.30).astype(np.float32)
        paint(rgb, c["ivory"], burst_c * seg_c * sn_fade * 1.25 * alive, st["fceil"])
        burst_f = np.clip((0.34 - np.abs(x[st["ffloor"]] + sx)) * 10.0, 0.0, 1.0)
        paint(rgb, c["crimson"], burst_f * sn_fade * 1.00 * alive, st["ffloor"])

    # --- 5. The Drop / Pad "ALL IN!" Shove Wave ---
    if st["shove"] < 3.0:
        sh = st["shove"]
        sh_fade = np.clip(1.0 - sh / 3.0, 0.0, 1.0)
        fl = st["floor"]
        wave_pos = abs(1.0 - sh * 0.85)
        shove_m = np.clip((0.28 - np.abs(np.abs(x[fl]) - wave_pos)) * 12.0, 0.0, 1.0) * (z[fl] > -0.3)
        paint(rgb, c["ivory"], shove_m * sh_fade * 1.30 * alive, fl)
        paint(rgb, c["brass"], np.clip((0.14 - np.abs(np.abs(x[fl]) - wave_pos)) * 18.0, 0.0, 1.0) * sh_fade * 1.00 * alive, fl)
        if sh < 1.3:
            tip = np.clip(1.0 - sh / 1.3, 0.0, 1.0)
            paint(rgb, c["brass"], np.full(len(st["fceil"]), tip * 1.15 * alive, np.float32), st["fceil"])

    # --- 6. Hero (Gambino synth stabs): bold brass & ivory dealer mark on front ---
    if st["stab"] > 0.06:
        sb = st["stab"] * alive * s.hero_light
        fp = st["fposts"]
        side_mask = (x[fp] > 0.0) if st["stab_side"] == 1 else (x[fp] < 0.0)
        py = (h.pitch * 1.3 - 0.65)
        band = np.clip((0.24 - np.abs(y[fp] - py)) * 14.0, 0.0, 1.0) * side_mask
        rgb[fp] *= (1.0 - 0.55 * band * sb)[:, None]
        paint(rgb, c["brass"], band * sb * 1.25, fp)
        paint(rgb, c["ivory"], np.clip((0.08 - np.abs(y[fp] - py)) * 24.0, 0.0, 1.0) * side_mask * sb * 0.95, fp)
        fc = st["fcorners"]
        c_side = (x[fc] > 0.0) if st["stab_side"] == 1 else (x[fc] < 0.0)
        paint(rgb, c["brass"], c_side.astype(np.float32) * sb * 0.85, fc)

    # --- 7. The Slanted Black Hat Brim Shadow Plane (applied AFTER hero so shadow stays razor-sharp!) ---
    if brim_h < 1.38:
        tilt = 0.42 * np.cos(st["clock"] * np.pi * 0.25 if act == 3 else 0.0)
        plane = y - (brim_h + tilt * x - 0.16 * z)
        shadow = np.clip(plane * 16.0, 0.0, 1.0)
        rgb *= (1.0 - 0.97 * shadow)[:, None]
        # Crisp bright slanted brim rim cutting cleanly across front & side posts
        rim = np.clip((0.075 - np.abs(plane)) * 24.0, 0.0, 1.0) * np.where(z > -0.25, 1.0, 0.40)
        paint(rgb, c["ivory"] * 0.72 + c["brass"] * 0.28, rim * 1.10 * alive)

    rgb *= s.light

    f.light("allin", c["ivory"], 1.0 if st["shove"] < 1.2 else 0.3 + 0.5 * s.storm)
    f.light("brim", c["felt"], 1.0 if hold_brim else (0.25 + 0.65 * (brim_h < 0.8)))
