"""A drink sent down the bar: one single polished edge, honey brown, and a glass of rosé light that
slides along it, slows, and stops just in front of him. A tap, and he slides it politely back.
They come faster, bigger, two at a time; at the chorus he sends the lot skating off the far end
and a plain gold ring rolls the other way."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Honey, I'm Good.",
    "artist": "Andy Grammer",
    "bpm": 122.0,
    "seconds": 199,
}
SWATCHES = {
    "bar": "#c06c20",
    "rose": "#ff5a8a",
    "foam": "#fff2e2",
    "ring": "#ffd624",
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

    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    left_side_floor = np.flatnonzero(floor & (px < -0.78) & (pz <= 0.62) & (pz > -0.35))
    right_side_floor = np.flatnonzero(floor & (px > 0.78) & (pz <= 0.62) & (pz > -0.35))

    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])
    fp_y = np.ascontiguousarray(((py[front_posts] + 1.0) * 0.5).astype(np.float32))

    return {
        "hero": Hero("lead", 430, 742),
        "score": Score(),
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "left_side_floor": left_side_floor,
        "right_side_floor": right_side_floor,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "fp_y": fp_y,
        "phase": 0.0,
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
        st["phase"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    cheers = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - cheers
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]
    fr_x = st["fr_x"]

    # Polished honey-brown mahogany bar counter ALWAYS gleams along front_floor!
    bar_sheen = np.float32(0.65) + np.float32(0.35) * np.sin(ff_x * np.float32(3.5) + np.float32(st["phase"] * 0.4))
    paint(rgb, c["bar"], bar_sheen * np.float32((0.52 + 0.22 * bass) * vis * narrow), st["front_floor"])

    # --- 1. QUIET / VERSES: ROSÉ GLASS SLIDES DOWN BAR, STOPS, POLITE TAP, SLIDES BACK ---------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Warm subtle bar-mirror framing on posts & roof so lit share sits cleanly ~22-26%
        paint(rgb, c["bar"], np.clip((np.float32(0.50) - st["fp_y"]) / np.float32(0.45), 0.0, 1.0) * np.float32(0.36 * sc), st["front_posts"])
        paint(rgb, c["bar"], (0.20 + 0.12 * drive) * sc, st["front_roof"])

        # 8-beat slide-stop-tap-return cycle
        cyc8 = st["phase"] % 8.0
        tap = 0.0
        if cyc8 < 3.2:
            # Slides smoothly down from left (-0.88) and slows to a stop in front of him (+0.62)
            u = 1.0 - (1.0 - cyc8 / 3.2) ** 2.2
            gx = -0.88 + 1.50 * u
        elif cyc8 < 4.4:
            # Stopped in front of him; polite tap!
            gx = 0.62
            tap = math.exp(-((cyc8 - 3.6) / 0.28) ** 2)
        else:
            # Slides politely back to the far end!
            u = ((cyc8 - 4.4) / 3.6) ** 1.4
            gx = 0.62 - 1.50 * u

        glass1 = np.clip(1.0 - np.abs(ff_x - np.float32(gx)) / np.float32(0.28), 0.0, 1.0)
        paint(rgb, c["rose"], glass1 * np.float32(1.22 * sc), st["front_floor"])
        paint(rgb, c["foam"], np.clip(1.0 - np.abs(ff_x - np.float32(gx)) / np.float32(0.10), 0.0, 1.0) * np.float32((0.75 + 0.65 * tap) * sc), st["front_floor"])

        # When verse energy builds, a second rosé glass comes right behind it ("two at a time"!)
        if drive > 0.60:
            gx2 = max(-0.90, gx - 0.52)
            glass2 = np.clip(1.0 - np.abs(ff_x - np.float32(gx2)) / np.float32(0.24), 0.0, 1.0)
            paint(rgb, c["rose"], glass2 * np.float32(1.05 * sc), st["front_floor"])

    # --- 2. THE CHORUS: SKATES THE LOT OFF THE FAR END & PLAIN GOLD RING ROLLS THE OTHER WAY! --
    if cheers > 0.03:
        # 4-beat chorus trade: rosé glasses skate rapidly RIGHT->LEFT off the far end, gold ring rolls LEFT->RIGHT!
        u4 = (st["phase"] % 4.0) / 4.0
        skate_x = 0.78 - 1.85 * (u4 ** 0.85)
        ring_x = -0.88 + 1.76 * u4

        # Cluster of rosé glasses skating off the left end and onto the left side floor!
        g_lot = (
            np.clip(1.0 - np.abs(ff_x - np.float32(skate_x)) / np.float32(0.28), 0.0, 1.0)
            + 0.85 * np.clip(1.0 - np.abs(ff_x - np.float32(skate_x + 0.42)) / np.float32(0.24), 0.0, 1.0)
        )
        paint(rgb, c["rose"], np.clip(g_lot, 0.0, 1.0) * np.float32(1.18 * cheers * vis), st["front_floor"])
        if u4 > 0.55:
            paint(rgb, c["rose"], 0.88 * ((u4 - 0.55) / 0.45) * cheers * vis, st["left_side_floor"])

        # Plain gold wedding ring rolling proudly the other way across the bar & gleaming across the roof/posts!
        ring_f = np.clip(1.0 - np.abs(ff_x - np.float32(ring_x)) / np.float32(0.32), 0.0, 1.0)
        ring_r = np.clip(1.0 - np.abs(fr_x - np.float32(ring_x)) / np.float32(0.46), 0.0, 1.0)
        paint(rgb, c["ring"], ring_f * np.float32(1.30 * cheers * vis), st["front_floor"])
        paint(rgb, c["ring"], ring_r * np.float32(1.18 * cheers * vis), st["front_roof"])
        paint(rgb, c["ring"], (0.58 + 0.32 * drive) * cheers * vis, st["front_posts"])
        paint(rgb, c["ring"], 0.65 * u4 * cheers * vis, st["right_side_floor"])

    # --- 3. 122 BPM STOMP-CLAP POP DRUMS (smooth warm bounce so never >3/s flashing) -----------
    go = drive * alive * (0.20 + 0.72 * cheers) * narrow
    if st["kick_t"] < 1.10 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.45)
        paint(rgb, c["ring"] if cheers > 0.35 else c["bar"], 0.52 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.90 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.36)
        paint(rgb, c["foam"], 0.56 * go * s_env, st["front_corners"])
        paint(rgb, c["ring"] if cheers > 0.35 else c["foam"], 0.38 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Andy Grammer vocal): rides on top via s.hero_light ----------------------
    if h.level > 0.22 and (cheers > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * cheers)
        paint(rgb, c["ring"], 0.72 * h_pow, st["front_roof"])
        paint(rgb, c["foam"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
