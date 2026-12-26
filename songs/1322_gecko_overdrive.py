"""A lizard that runs on water: a little green body with paddling feet sprints along the surface line,
each step a white ring stamped and left behind, sinking a touch whenever the vocal slows. The drop
finds the extra gear; it goes round three sides on its hind legs, too fast to sink, then stops to
look and plops under."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Gecko (Overdrive) - Matrix & Futurebound Remix",
    "artist": "Oliver Heldens/Becky Hill/Matrix & Futurebound",
    "bpm": 174.0,
    "seconds": 218,
}
SWATCHES = {
    "water": "#108ca0",
    "gecko": "#3ef548",
    "ring": "#e8fcff",
    "overdrive": "#d8ff36",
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

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)
    # Three-side waterline loop (left floor + front floor + right floor) for the overdrive sprint!
    three_water = np.flatnonzero(floor & (pz > -0.55))

    ff_x = np.ascontiguousarray(px[front_floor])
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))
    # Linear parameter along the 3-side waterline: 0..1 left side (back->front), 1..2 front (left->right), 2..3 right side (front->back)
    tw_x = px[three_water]
    tw_z = pz[three_water]
    tw_s = np.where(
        tw_z > 0.62,
        1.0 + (tw_x + 1.0) * 0.5,
        np.where(tw_x < 0.0, (tw_z + 0.55) / 1.17, 2.0 + (0.62 - tw_z) / 1.17),
    ).astype(np.float32)

    return {
        "hero": Hero("lead", 312, 1044),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "three_water": three_water,
        "ff_x": ff_x,
        "fp_y": fp_y,
        "tw_s": np.ascontiguousarray(tw_s),
        "phase": 0.0,
        "steps": [],      # stamped white splash rings on front_floor: [x, age]
        "step_cd": 0.0,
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
        st["phase"] = st["bass"] = st["step_cd"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["steps"].clear()

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    sprint = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - sprint
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats
    st["step_cd"] = max(0.0, st["step_cd"] - dt)

    ff_x = st["ff_x"]
    fp_y = st["fp_y"]

    # --- 1. TURQUOISE WATER SURFACE LINE (always grounded on the floor & lower posts) ----------
    surf_wave = np.float32(0.55) + np.float32(0.45) * np.sin(ff_x * np.float32(5.2) - np.float32(st["phase"] * 1.8))
    water_lvl = (0.38 + 0.22 * bass + 0.26 * sprint) * vis * narrow
    paint(rgb, c["water"], surf_wave * np.float32(water_lvl), st["front_floor"])
    # Gentle water meniscus lapping the bottom 30% of front posts
    meniscus = np.clip((np.float32(0.32 + 0.14 * sprint) - fp_y) / np.float32(0.28), 0.0, 1.0)
    paint(rgb, c["water"], meniscus * np.float32((0.36 + 0.28 * bass) * vis * narrow), st["front_posts"])

    # --- 2. QUIET / VERSES: GREEN LIZARD SPRINTING ON WATER & STAMPING WHITE RINGS -------------
    if calm > 0.03:
        # Sprints back and forth across front_floor; sinks a touch when vocal/drive slows
        sink = float(np.clip(1.0 - drive * 1.4 - h.level * 0.8, 0.0, 0.55))
        gx = math.sin(st["phase"] * 0.62) * 0.82
        if st["step_cd"] <= 0.0 and not pre_drop:
            st["steps"].append([gx, 0.0])
            st["step_cd"] = 0.24

        # Advance & draw stamped white splash rings left behind on the water
        alive_steps = []
        ring_m = np.zeros(ff_x.size, dtype=np.float32)
        for sp in st["steps"]:
            sp[1] += dt
            if sp[1] < 0.95:
                alive_steps.append(sp)
                r = 0.06 + 0.42 * (sp[1] / 0.95)
                env = (1.0 - sp[1] / 0.95) ** 1.4
                d = np.abs(ff_x - np.float32(sp[0]))
                rim = np.clip(1.0 - np.abs(d - np.float32(r)) / np.float32(0.09), 0.0, 1.0) * np.float32(env)
                np.maximum(ring_m, rim, out=ring_m)
        st["steps"] = alive_steps[-8:]
        paint(rgb, c["ring"], ring_m * np.float32(0.95 * vis * calm * narrow), st["front_floor"])

        # Little green body with paddling feet on the surface line
        body = np.clip(1.0 - np.abs(ff_x - np.float32(gx)) / np.float32(0.24), 0.0, 1.0)
        paddle = 0.72 + 0.28 * abs(math.sin(st["phase"] * 6.2))
        paint(rgb, c["gecko"], body * np.float32((1.12 - 0.45 * sink) * paddle * vis * calm * narrow), st["front_floor"])
        # Subtle reflection on top rail so quiet sections stay nicely balanced (~22-28% lit)
        paint(rgb, c["water"], (0.16 + 0.14 * h.level) * vis * calm * narrow, st["front_roof"])

    # --- 3. THE DROP: OVERDRIVE — THREE-SIDE HIND-LEG SPRINT, STOP TO LOOK, PLOP UNDER! --------
    if sprint > 0.03:
        # 16-beat Overdrive cycle:
        # 0.00..0.78: blazing hind-leg sprint round all 3 waterline sides (too fast to sink!)
        # 0.78..0.90: stops dead at front-center to look!
        # 0.90..1.00: plops under with a huge vertical splash plume!
        cyc = (st["phase"] % 16.0) / 16.0
        if cyc < 0.78:
            # Sprints round three sides (tw_s in [0, 3]) at overdrive speed
            s_pos = (st["phase"] * 0.95) % 3.0
            d_s = np.abs(st["tw_s"] - np.float32(s_pos))
            # Wrap-around distance on the 3-side loop
            d_s = np.minimum(d_s, np.float32(3.0) - d_s)
            lizard_3 = np.clip(1.0 - d_s / np.float32(0.38), 0.0, 1.0)
            wake_3 = np.clip(1.0 - ((np.float32(s_pos) - st["tw_s"]) % np.float32(3.0)) / np.float32(1.15), 0.0, 1.0)

            paint(rgb, c["ring"], wake_3 * np.float32(0.85 * sprint * vis), st["three_water"])
            paint(rgb, c["gecko"], lizard_3 * np.float32(1.15 * sprint * vis), st["three_water"])
            paint(rgb, c["overdrive"], lizard_3 * np.float32(0.65 * sprint * vis), st["three_water"])

            # High-speed spray fountains shooting up the front posts as it flies across!
            spray_y = (st["phase"] * 1.1) % 1.0
            spray = np.clip(1.0 - np.abs(fp_y - np.float32(spray_y)) / np.float32(0.30), 0.0, 1.0)
            paint(rgb, c["ring"], spray * np.float32((0.75 + 0.35 * drive) * sprint * vis), st["front_posts"])
            paint(rgb, c["gecko"], (0.38 + 0.34 * bass) * sprint * vis, st["front_roof"])
        elif cyc < 0.90:
            # Stops dead at center-front to look!
            body_c = np.clip(1.0 - np.abs(ff_x) / np.float32(0.28), 0.0, 1.0)
            paint(rgb, c["gecko"], body_c * np.float32(1.20 * sprint * vis), st["front_floor"])
            paint(rgb, c["overdrive"], 0.85 * sprint * vis, st["front_corners"])
        else:
            # Plops under! Big vertical white-and-turquoise splash plume shoots up the front posts!
            plop_u = (cyc - 0.90) / 0.10
            plume_y = plop_u * 1.05
            plume = np.clip(1.0 - np.abs(fp_y - np.float32(plume_y)) / np.float32(0.26), 0.0, 1.0)
            paint(rgb, c["ring"], plume * np.float32(1.20 * sprint * vis), st["front_posts"])
            paint(rgb, c["water"], (1.0 - plop_u * 0.5) * 0.85 * sprint * vis, st["front_floor"])

    # --- 4. 174 BPM MATRIX & FUTUREBOUND DRUMS -------------------------------------------------
    go = drive * alive * (0.22 + 0.90 * sprint) * narrow
    if st["kick_t"] < 0.82 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.25)
        paint(rgb, c["overdrive"] if sprint > 0.35 else c["gecko"], 0.80 * go * k_env, st["front_floor"])
        paint(rgb, c["water"], 0.60 * go * k_env, st["front_posts"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["ring"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["overdrive"] if sprint > 0.35 else c["ring"], 0.68 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 5. HERO LEAD (Becky Hill soaring vocal): rides on top via s.hero_light ----------------
    if h.level > 0.22 and (sprint > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * sprint)
        paint(rgb, c["overdrive"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["ring"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
