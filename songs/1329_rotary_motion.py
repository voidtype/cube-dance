"""Sailors at a capstan: eight heavy oak-coloured bars walk round the frame at a steady tramp while a wet
sea-green anchor cable climbs the front-left post and lays down in neat coils along the floor. Before the
drop the cable strains taut against the mud. On the drop the anchor breaks free in a burst of sea-spray:
the eight capstan bars lighten to radiant golden oak and whirl at high speed around the cube while bright
white riders lift their feet off the deck and spin with them. Kicks surge rolling golden waves up the
posts, snares flash sea-spray on the corners, and Calibre's deep sub-bass rolls wet green coils around
the floor."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Rotary Motion - Calibre Remix", "artist": "Technimatic, LSB", "bpm": 174.0, "seconds": 341}
SWATCHES = {
    "oak": "#b86824",
    "lightoak": "#ffde7a",
    "cable": "#1cc46e",
    "spray": "#ebf9ff",
    "mud": "#543826",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])
    front = pz > 0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    roof_all = np.flatnonzero(roof)
    floor_all = np.flatnonzero(floor)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    left_post = np.flatnonzero(at.post & front & (px < 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # Precomputed trig for 8 capstan bars around the cube (zero per-frame trig on 11k LEDs!)
    rf_ang = (at.around[roof_all] * 2.0 * np.pi).astype(np.float32)
    rf_c8 = np.cos(rf_ang * 8.0).astype(np.float32)
    rf_s8 = np.sin(rf_ang * 8.0).astype(np.float32)
    rf_front = np.where(pz[roof_all] > 0.55, 1.25, 0.55).astype(np.float32)

    fl_ang = (at.around[floor_all] * 2.0 * np.pi).astype(np.float32)
    fl_c8 = np.cos(fl_ang * 8.0).astype(np.float32)
    fl_s8 = np.sin(fl_ang * 8.0).astype(np.float32)
    fl_front = np.where(pz[floor_all] > 0.55, 1.25, 0.50).astype(np.float32)

    lp_y01 = ((py[left_post] + 1.0) * 0.5).astype(np.float32)
    fp_y01 = ((py[front_posts] + 1.0) * 0.5).astype(np.float32)

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "roof_all": roof_all,
        "rf_c8": rf_c8,
        "rf_s8": rf_s8,
        "rf_front": rf_front,
        "floor_all": floor_all,
        "fl_c8": fl_c8,
        "fl_s8": fl_s8,
        "fl_front": fl_front,
        "posts": posts,
        "p_y01": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": np.where(pz[posts] > 0.55, 1.20, 0.50).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": fp_y01,
        "left_post": left_post,
        "lp_y01": lp_y01,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "spin": 0.0,
        "free_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["spin"] = st["bass"] = 0.0
        st["free_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["free_t"] = 0.0
    st["free_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    whirl = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    tramp = 1.0 - whirl
    vis = max(alive, 0.20)

    # Capstan rotation speed: slow heavy tramp in verses -> fast joyful whirl once anchor breaks free!
    rot_spd = 0.35 if pre_drop else (0.75 * tramp + (3.6 + 1.4 * h.level) * whirl)
    st["spin"] += beats * rot_spd
    cs, sn = np.float32(math.cos(st["spin"])), np.float32(math.sin(st["spin"]))

    # --- 1. TRAMP / BUILD: EIGHT HEAVY OAK BARS & WET GREEN CABLE CLIMBING LEFT POST ------------
    if tramp > 0.03:
        bars_rf = np.clip((st["rf_c8"] * cs + st["rf_s8"] * sn - np.float32(0.15)) * np.float32(1.8), 0.0, 1.0)
        bars_fl = np.clip((st["fl_c8"] * cs + st["fl_s8"] * sn - np.float32(0.15)) * np.float32(1.8), 0.0, 1.0)
        t_g = (0.68 + 0.22 * drive) * vis * tramp * narrow
        paint(rgb, c["oak"], bars_rf * st["rf_front"] * np.float32(t_g), st["roof_all"])
        paint(rgb, c["oak"], bars_fl * st["fl_front"] * np.float32(t_g * 0.72), st["floor_all"])

        # Wet sea-green anchor cable climbing steadily up the front-left post in neat coils!
        coils = np.clip(np.sin((st["lp_y01"] - np.float32(st["phase"] * 0.12)) * np.float32(28.0)), 0.0, 1.0)
        paint(rgb, c["cable"], coils * np.float32((0.82 + 0.25 * drive) * vis * tramp * narrow), st["left_post"])
        paint(rgb, c["mud"], 0.30 * vis * tramp * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: ANCHOR BREAKS FREE — BARS LIGHTEN TO GOLD & WHIRL FAST! -----------
    if whirl > 0.03:
        burst = math.exp(-st["free_t"] / 1.4) if st["free_t"] < 4.5 else 0.0
        w_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * whirl * alive

        # Eight lightened golden-oak capstan bars whirling around the roof & mid-posts!
        bars_rf = np.clip((st["rf_c8"] * cs + st["rf_s8"] * sn - np.float32(0.05)) * np.float32(1.7), 0.0, 1.0)
        paint(rgb, c["lightoak"], bars_rf * st["rf_front"] * np.float32(1.10 * w_pow), st["roof_all"])
        # Sailors lifting their feet and riding (crisp sea-spray white crests on the whirling bars!)
        riders = np.clip((bars_rf - 0.62) * 2.6, 0.0, 1.0)
        paint(rgb, c["spray"], riders * st["rf_front"] * np.float32(1.05 * w_pow), st["roof_all"])

        # Counter-whirling sea-green coils spinning smoothly around the floor!
        cs2, sn2 = np.float32(math.cos(-st["spin"] * 0.75)), np.float32(math.sin(-st["spin"] * 0.75))
        bars_fl = np.clip((st["fl_c8"] * cs2 + st["fl_s8"] * sn2 - np.float32(0.10)) * np.float32(1.7), 0.0, 1.0)
        paint(rgb, c["cable"], bars_fl * st["fl_front"] * np.float32(0.95 * w_pow), st["floor_all"])

        # Whirling golden & green capstan drum bands along all 4 posts!
        drum_y = 0.50 + 0.32 * math.sin(st["phase"] * 0.55 + act)
        drum = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(drum_y)) * np.float32(2.6), 0.0, 1.0)
        paint(rgb, c["lightoak"] if (act % 2 == 0) else c["cable"], drum * st["p_front"] * np.float32(0.92 * w_pow), st["posts"])
        if second:
            paint(rgb, c["spray"], np.clip((drum - 0.55) * 2.2, 0.0, 1.0) * st["p_front"] * np.float32(0.75 * w_pow), st["posts"])

    # --- 3. SUBLIME CALIBRE ROLLING DRUMS & SUB (whenever s.drive is high) ----------------------
    go = drive * alive * (0.18 + 0.94 * whirl) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: rolling golden-oak & sea-green surge climbing both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        roll = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["lightoak"] if whirl > 0.4 else c["oak"], roll * np.float32(1.12 * go * k_env), st["front_posts"])
        paint(rgb, c["cable"], roll * np.float32(0.60 * go * k_env), st["front_posts"])

    # SNARE: crisp sea-spray white flash on front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["spray"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["lightoak"] if whirl > 0.4 else c["cable"], 0.68 * go * s_env, st["front_roof"])

    # BASS: deep Calibre sub rolling wet sea-green along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["cable"], 0.85 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: CALIBRE WARM ROLLING SUB-BASS (stays on top via s.hero_light) -------------
    if h.level > 0.26 and (whirl > 0.3 or h.on):
        b_pow = (h.level - 0.16) * s.hero_light * vis * (0.35 + 0.78 * whirl)
        paint(rgb, c["lightoak"], 0.55 * b_pow, st["front_roof"])
        paint(rgb, c["spray"], 0.45 * b_pow, st["front_corners"])
