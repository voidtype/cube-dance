"""A Geneva drive, the gear that turns smooth into stop and go: a warm brass wheel carrying one cold-steel
pin glides smoothly around the front square without ever hurrying, while a four-slotted brass cross stands
dead still until the pin engages and throws it exactly a quarter turn — clack! When the groove drives,
the cube itself becomes the Geneva cross: every lit edge and post jumps cleanly 90 degrees on the kick
and locks with a cold-steel detent flash while the pin glides smoothly on as if nothing happened. Deep
Dirtybird sub-bass pulses copper torque along the floor and side rails across evolving 8-bar mechanical
acts."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Function", "artist": "Justin Martin/Ardalan/PartyPatty", "bpm": 124.0, "seconds": 409}
SWATCHES = {
    "brass": "#e09f24",
    "oil": "#423426",
    "steel": "#dff2ff",
    "copper": "#cc5824",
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
    back = pz < -0.58
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    side_all = np.flatnonzero((~front) & (~back))
    posts = np.flatnonzero(at.post)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)

    # Perimeter angle 0..1 around the front square for the smooth gliding steel pin & brass wheel
    f_ang = (np.arctan2(py[front_all], px[front_all]) / (2.0 * np.pi) % 1.0).astype(np.float32)

    # The 4 discrete 90-degree edges of the front square (bottom, right, top, left) for quarter-turn locks!
    f_edges = (
        np.flatnonzero(front & floor),
        np.flatnonzero(at.post & front & (px > 0)),
        np.flatnonzero(front & roof),
        np.flatnonzero(at.post & front & (px < 0)),
    )
    # The 4 discrete vertical posts in clockwise order around the cube for Act 1 & 3 whole-cube Geneva cross!
    c_posts = (
        np.flatnonzero(at.post & (px < 0) & (pz > 0)),
        np.flatnonzero(at.post & (px > 0) & (pz > 0)),
        np.flatnonzero(at.post & (px > 0) & (pz < 0)),
        np.flatnonzero(at.post & (px < 0) & (pz < 0)),
    )

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(fade=False),
        "front_all": front_all,
        "f_ang": f_ang,
        "f_edges": f_edges,
        "c_posts": c_posts,
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "phase": 0.0,
        "cross_q": 0,
        "clack_t": 9.0,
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
        st["clack_t"] = st["snare_t"] = 9.0
        st["cross_q"] = 0

    alive = min(1.0, 3.0 * f.energy)
    drive = s.drive
    act = s.scene % 4
    st["phase"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # --- 1. THE GENEVA QUARTER-TURN THROW ON THE KICK (CLACK!) ----------------------------------
    if ear.kick and drive > 0.25:
        st["cross_q"] = (st["cross_q"] + 1) % 4
        st["clack_t"] = 0.0
    else:
        st["clack_t"] += beats

    if ear.snap and drive > 0.20:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    vis = max(alive, 0.20)
    clack = math.exp(-st["clack_t"] / 0.24) if st["clack_t"] < 0.9 else 0.0
    q = st["cross_q"]

    # --- 2. THE LOCKED FOUR-SLOTTED GENEVA CROSS (DEAD STILL BETWEEN QUARTER-TURN JUMPS!) -------
    # Always keeps TWO opposite front edges + one active cube post locked dead still, jumping 90 deg on kick!
    cross_pow = (0.62 + 0.42 * drive + 0.45 * clack) * vis
    e1 = st["f_edges"][q]
    e2 = st["f_edges"][(q + 2) % 4]
    paint(rgb, c["brass"], min(1.2, 0.85 * cross_pow), e1)
    paint(rgb, c["brass"], min(1.1, 0.58 * cross_pow), e2)
    # Crisp cold-steel CLACK flash right as the edge locks into its new 90-degree detent!
    if clack > 0.05:
        paint(rgb, c["steel"], 0.95 * clack * vis, e1)

    # Whole-cube Geneva cross: active post jumps 90 deg around the 4 vertical posts!
    if act in (1, 3) or drive > 0.5:
        paint(rgb, c["brass"], 0.78 * cross_pow, st["c_posts"][q])
        paint(rgb, c["copper"], 0.52 * cross_pow, st["c_posts"][(q + 1) % 4])

    # Subtle oiled-brass gear teeth clicking along the side rails
    gear_pos = 0.25 * q
    g_tooth = np.clip(1.0 - np.abs(st["s_z01"] - np.float32(gear_pos)) * np.float32(4.2), 0.0, 1.0)
    paint(rgb, c["copper"], g_tooth * np.float32(0.72 * vis * (0.45 + 0.55 * drive)), st["side_all"])
    if act == 2:
        g_tooth2 = np.clip(1.0 - np.abs(st["s_z01"] - np.float32((gear_pos + 0.5) % 1.0)) * np.float32(4.2), 0.0, 1.0)
        paint(rgb, c["brass"], g_tooth2 * np.float32(0.65 * vis), st["side_all"])

    # --- 3. SNARE DETENT WINK & SUB-BASS TORQUE -------------------------------------------------
    if st["snare_t"] < 0.75 and drive > 0.15:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["steel"], 0.95 * drive * vis * s_env, st["front_corners"])

    if st["bass"] > 0.14 and drive > 0.15:
        b_lvl = float(st["bass"]) * drive * vis
        paint(rgb, c["copper"], 0.72 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: THE SMOOTH GLIDING STEEL DRIVE PIN (NEVER HURRIES!) -----------------------
    # Glides smoothly around the front square (1 full turn every 8 beats) while the cross jumps stop-and-go!
    pin_pos = (st["phase"] * 0.125) % 1.0
    f_ang = st["f_ang"]
    d_pin = np.abs(((f_ang - np.float32(pin_pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    # Warm brass wheel arc trailing behind the razor-sharp cold-steel pin!
    wheel = np.clip(1.0 - d_pin * np.float32(6.5), 0.0, 1.0)
    pin = np.clip(1.0 - d_pin * np.float32(24.0), 0.0, 1.0)
    pin_pow = (0.80 + 0.55 * h.level) * s.hero_light * vis
    paint(rgb, c["brass"], wheel * np.float32(0.62 * pin_pow), st["front_all"])
    paint(rgb, c["steel"], pin * np.float32(1.25 * pin_pow), st["front_all"])
    if act in (2, 3):
        # Twin balanced steel pin opposite on the brass wheel
        d_pin2 = np.abs(((f_ang - np.float32((pin_pos + 0.5) % 1.0) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
        pin2 = np.clip(1.0 - d_pin2 * np.float32(24.0), 0.0, 1.0)
        paint(rgb, c["steel"], pin2 * np.float32(0.95 * pin_pow), st["front_all"])
