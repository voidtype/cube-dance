"""The moth that shouts back: a bat hunts as a string of thin white rings fired from one top corner,
closing on a small rust-and-cream moth, and as they close they come faster, until they're one hard
buzz. The moth looks finished. At the drop it opens up with its own clicks, a wall of scrambled
magenta hash straight down the beam; the rings shatter into broken arcs, the bat's black wedge
misses by a yard and crashes about the frame, and the moth flies on, quite slowly."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "LRAD",
    "artist": "Knife Party",
    "bpm": 128.0,
    "seconds": 315,
}
SWATCHES = {
    "sonar": "#edf8ff",
    "rust": "#dc5422",
    "cream": "#fff0c2",
    "jam": "#ff18a8",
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
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    side_posts = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.35))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    # Radial distance from the hunting bat in the top-left corner (-0.95, +0.95)
    d_bat = np.ascontiguousarray(np.sqrt((fx + np.float32(0.95)) ** 2 + (fy - np.float32(0.95)) ** 2).astype(np.float32))
    f_hash = (at.grain[front_all] > 0.24).astype(np.float32)
    f_arc = (at.grain[front_all] > 0.52).astype(np.float32)
    ff_x = np.ascontiguousarray(px[front_floor])

    return {
        "hero": Hero("lead", 312, 979),
        "score": Score(),
        "front_all": front_all,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "side_posts": side_posts,
        "d_bat": d_bat,
        "f_hash": f_hash,
        "f_arc": f_arc,
        "ff_x": ff_x,
        "phase": 0.0,
        "ping_p": 0.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "vis_s": 0.25,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["ping_p"] = st["bass"] = 0.0
        st["kick_t"] = st["snare_t"] = 9.0
        st["vis_s"] = 0.25

    alive = min(1.0, 3.0 * f.energy)
    st["vis_s"] += (max(alive, 0.22) - st["vis_s"]) * (1.0 - math.exp(-dt / 0.12))
    vis = st["vis_s"]
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.15)))
    bass = st["bass"]

    jamming = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - jamming
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    # Sonar ping speed accelerates smoothly toward the terminal feeding buzz before the drop!
    buzz = (1.0 - narrow) if pre_drop else (0.35 * drive)
    st["ping_p"] += dt * (2.6 + 5.5 * buzz)
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    # --- 1. QUIET / VERSES: WHITE BAT SONAR RINGS CLOSING ON THE SMALL RUST-AND-CREAM MOTH -----
    if calm > 0.03:
        sc = vis * calm * narrow
        # String of thin white sonar rings fired radially from the top-left corner!
        ring_freq = np.float32(5.2 + 5.0 * buzz)
        rings = np.clip((np.sin(st["d_bat"] * ring_freq - np.float32(st["ping_p"])) - np.float32(0.28)) * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["sonar"], rings * np.float32((0.85 + 0.22 * drive) * sc), st["front_all"])

    # --- 2. THE DROP: SCRAMBLED MAGENTA JAMMING HASH + SHATTERED SONAR ARCS! -------------------
    if jamming > 0.03:
        # Wall of scrambled magenta hash shooting straight back up the beam toward the bat!
        hash_wave = np.clip(
            np.sin(st["d_bat"] * np.float32(14.0) + np.float32(st["phase"] * 6.5)) * np.float32(0.55) + np.float32(0.55),
            0.0, 1.0,
        )
        j_pow = (1.05 + 0.35 * drive + 0.32 * bass) * jamming * vis
        paint(rgb, c["jam"], st["f_hash"] * hash_wave * np.float32(1.25 * j_pow), st["front_all"])

        # Shattered broken white sonar arcs scattering wildly as the bat misses & crashes about!
        shatter = np.clip((np.sin(st["d_bat"] * np.float32(9.0) - np.float32(st["phase"] * 4.2)) - np.float32(0.35)) * np.float32(2.2), 0.0, 1.0)
        paint(rgb, c["sonar"], shatter * st["f_arc"] * np.float32(1.05 * jamming * vis), st["front_all"])
        paint(rgb, c["jam"], (0.45 + 0.30 * bass) * jamming * vis, st["side_posts"])

    # --- 3. THE RUST-AND-CREAM TIGER MOTH: FLIES ON, QUITE SLOWLY, THROUGH EVERYTHING! ---------
    mx = math.sin(st["phase"] * 0.16) * 0.72
    moth_rust = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(mx)) / np.float32(0.28), 0.0, 1.0)
    moth_cream = np.clip(1.0 - np.abs(st["ff_x"] - np.float32(mx)) / np.float32(0.12), 0.0, 1.0)
    paint(rgb, c["rust"], moth_rust * np.float32(1.22 * vis * narrow), st["front_floor"])
    paint(rgb, c["cream"], moth_cream * np.float32(1.25 * vis * narrow), st["front_floor"])

    # --- 4. 128 BPM KNIFE PARTY LRAD ELECTRO DRUMS ---------------------------------------------
    go = drive * alive * (0.18 + 0.78 * jamming) * narrow
    if st["kick_t"] < 1.05 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.40)
        paint(rgb, c["jam"] if jamming > 0.35 else c["rust"], 0.62 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.85 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.32)
        paint(rgb, c["sonar"], 0.76 * go * s_env, st["front_corners"])
        paint(rgb, c["jam"] if jamming > 0.35 else c["sonar"], 0.50 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 5. HERO LEAD (LRAD horn/electro lead): rides on top via s.hero_light ------------------
    if h.level > 0.22 and (jamming > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.38 + 0.72 * jamming)
        paint(rgb, c["jam"], 0.68 * h_pow, st["front_roof"])
        paint(rgb, c["sonar"], 0.54 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
