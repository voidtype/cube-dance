"""A pierced tin lantern: one candle stands inside dark hammered metal, and all you get is what comes
out through the nail holes, a sky of warm gold points lying across every edge. When the flame leans,
the whole sky leans the other way; when somebody turns the handle, constellations swing slowly round
the posts. On the drop the little tin door flies open and one broad fan of honey light sweeps the
cube, brushing the stars out as it passes and leaving them sharper behind."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Starlight",
    "artist": "Netsky",
    "bpm": 175.0,
    "seconds": 308,
}
SWATCHES = {
    "gold": "#ffd066",
    "honey": "#ff9820",
    "wick": "#fff6dc",
    "tin": "#5c3c1e",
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

    # Front face + front-half side posts so constellations visibly swing round the posts!
    lantern_idx = np.flatnonzero(front | (at.post & (pz > -0.35)))
    front_all = np.flatnonzero(front)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)

    l_ang = np.ascontiguousarray(at.around[lantern_idx].astype(np.float32))
    l_y = np.ascontiguousarray(py[lantern_idx].astype(np.float32))
    l_front = np.where(pz[lantern_idx] > 0.62, 1.15, 0.58).astype(np.float32)

    return {
        "hero": Hero("lead", 301, 1055),
        "score": Score(),
        "lantern_idx": lantern_idx,
        "l_ang": l_ang,
        "l_y": l_y,
        "l_front": l_front,
        "front_all": front_all,
        "front_posts": front_posts,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "phase": 0.0,
        "rot": 0.0,
        "fan_ang": 0.0,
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
        st["phase"] = st["rot"] = st["fan_ang"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    # Turning the lantern handle swings the pierced-tin constellations slowly round the posts
    st["rot"] = (st["rot"] + beats * (0.018 + 0.012 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    door_open = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0

    # Broad fan of honey light sweeps steadily round the cube when the little tin door flies open
    st["fan_ang"] = (st["fan_ang"] + beats * (0.11 + 0.04 * drive)) % 1.0
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # Flame lean tilts the whole constellation sky gently the other way!
    lean_y = np.float32(0.14 * math.sin(st["phase"] * 0.42))
    ang_s = (st["l_ang"] - np.float32(st["rot"])) * np.float32(2.0 * math.pi)
    y_s = (st["l_y"] + lean_y) * np.float32(6.8)

    # Pierced tin nail-hole constellation pattern (crisp warm gold points lying across every edge)
    p1 = np.sin(ang_s * np.float32(7.0) + y_s * np.float32(1.4)) * np.cos(y_s * np.float32(2.1) - ang_s * np.float32(3.0))
    p2 = np.cos(ang_s * np.float32(11.0) - y_s * np.float32(1.7)) * np.sin(y_s * np.float32(2.6) + ang_s * np.float32(5.0))
    stars = np.clip((np.maximum(p1, p2) - np.float32(0.46)) * np.float32(2.6), 0.0, 1.0)

    # --- 1. PIERCED-TIN LANTERN STARS & HONEY-LIGHT DOOR SWEEP ---------------------------------
    if door_open > 0.03:
        # Signed angular distance behind the sweeping honey fan (0 = inside fan, 0.1..0.45 = sharp wake behind!)
        d_fan = (np.float32(st["fan_ang"]) - st["l_ang"]) % np.float32(1.0)
        dist_center = np.minimum(d_fan, np.float32(1.0) - d_fan)

        # Broad fan of honey light brushing the stars out as it passes!
        fan_w = np.float32(0.18 + 0.05 * bass)
        in_fan = np.clip(1.0 - dist_center / fan_w, 0.0, 1.0) * np.float32(door_open)
        fan_core = np.clip(1.0 - dist_center / np.float32(0.08), 0.0, 1.0) * np.float32(door_open)

        # Stars brushed out inside the fan, then left SHARPER and brighter right behind it!
        wake_sharp = np.clip((d_fan - np.float32(0.12)) / np.float32(0.10), 0.0, 1.0) * np.clip(1.0 - (d_fan - np.float32(0.12)) / np.float32(0.48), 0.0, 1.0)
        star_keep = np.clip(np.float32(1.0) - np.float32(0.88) * in_fan, 0.0, 1.0)
        star_boost = np.float32(1.0) + np.float32(0.85 * door_open) * wake_sharp

        # Paint brushed-out & sharpened stars
        paint(rgb, c["gold"], stars * star_keep * star_boost * st["l_front"] * np.float32((0.82 + 0.25 * drive) * vis * narrow), st["lantern_idx"])
        paint(rgb, c["wick"], stars * wake_sharp * st["l_front"] * np.float32(0.85 * door_open * vis), st["lantern_idx"])

        # Paint the broad sweeping fan of honey light
        fan_pow = (0.85 + 0.35 * drive + 0.25 * bass) * vis
        paint(rgb, c["honey"], in_fan * st["l_front"] * np.float32(fan_pow), st["lantern_idx"])
        paint(rgb, c["wick"], fan_core * st["l_front"] * np.float32(0.72 * fan_pow), st["lantern_idx"])
    else:
        # Quiet / verse: pure pierced-tin sky of warm gold nail-hole points + gentle candle shimmer
        candle_flick = 0.88 + 0.12 * math.sin(st["phase"] * 2.3)
        paint(rgb, c["gold"], stars * st["l_front"] * np.float32((0.88 + 0.22 * drive) * candle_flick * vis * narrow), st["lantern_idx"])
        paint(rgb, c["tin"], (0.14 + 0.12 * bass) * vis * narrow, st["front_floor"])

    # --- 2. 175 BPM LIQUID DNB DRUMS -----------------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * door_open) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.28)
        paint(rgb, c["honey"] if door_open > 0.35 else c["gold"], 0.78 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["wick"], 0.92 * go * s_env, st["front_corners"])
        paint(rgb, c["gold"], 0.65 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 3. HERO LEAD (Netsky's euphoric synth): rides on top via s.hero_light -----------------
    if h.level > 0.22 and (door_open > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * door_open)
        paint(rgb, c["wick"], 0.66 * h_pow, st["front_roof"])
        paint(rgb, c["gold"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
