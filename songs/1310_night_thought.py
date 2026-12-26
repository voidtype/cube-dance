"""What comes up when the light goes: at dusk a loose layer of tiny bioluminescent lilac specks leaves the
black floor and drifts upward together along all four posts, thickening into a bright lavender swarm just
under the roof. On the drop a piercing shaft of moon-white touches the top and the entire lilac layer
sinks as one down the posts and sides, leaving pale cyan stragglers glinting behind on the way down.
Kicks plunge synchronized lilac swarms downward, snares flash moon-white shafts across the roof and
corners, and the synth lead cuts bright lunar rays across the front face."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Night Thought", "artist": "Kove", "bpm": 170.0, "seconds": 276}
SWATCHES = {
    "lilac": "#c766ff",
    "swarm": "#e699ff",
    "moon": "#eff8ff",
    "straggle": "#7ce0ff",
    "abyss": "#26165c",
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
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    p_grain = np.ascontiguousarray(at.grain[posts])
    p_specks = (p_grain > 0.36).astype(np.float32)
    p_strag = (p_grain > 0.72).astype(np.float32)

    return {
        "hero": Hero("lead", 320, 1100),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_y01": ((py[side_all] + 1.0) * 0.5).astype(np.float32),
        "s_specks": (at.grain[side_all] > 0.42).astype(np.float32),
        "posts": posts,
        "p_y01": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": np.where(pz[posts] > 0.55, 1.25, 0.50).astype(np.float32),
        "p_specks": p_specks,
        "p_strag": p_strag,
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "fr_x": np.ascontiguousarray(px[front_roof]),
        "phase": 0.0,
        "sink_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "lead_t": 9.0,
        "lead_x": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["sink_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["sink_t"] = 0.0
    st["sink_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    sinking = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    dusk = 1.0 - sinking
    vis = max(alive, 0.20)

    # --- 1. DUSK / BUILD: LOOSE LILAC SPECKS RISING ALL TOGETHER & THICKENING UNDER ROOF --------
    if dusk > 0.03:
        # Layer drifts slowly up from 0.12 to 0.88 under the roof!
        layer_y = 0.88 if pre_drop else min(0.88, 0.14 + 0.018 * (s.opened % 44))
        band = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(layer_y)) * np.float32(3.6), 0.0, 1.0)
        c_g = (0.72 + 0.25 * drive) * vis * dusk * narrow
        paint(rgb, c["lilac"], band * st["p_specks"] * st["p_front"] * np.float32(c_g), st["posts"])
        # Thickening just under the roof as it rises high!
        if layer_y > 0.65:
            paint(rgb, c["swarm"], np.clip((layer_y - 0.65) * 3.0, 0.0, 1.0) * 0.55 * vis * dusk * narrow, st["front_roof"])
        paint(rgb, c["abyss"], 0.35 * vis * dusk * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: MOON-WHITE SHAFT AT TOP & WHOLE LILAC LAYER SINKING AS ONE! -------
    if sinking > 0.03:
        burst = math.exp(-st["sink_t"] / 1.4) if st["sink_t"] < 4.5 else 0.0
        s_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * sinking * alive

        # Piercing moon-white shaft sweeping across the front roof!
        moon_x = 0.65 * math.sin(st["phase"] * 0.32 + act)
        shaft = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(moon_x)) * np.float32(2.0), 0.0, 1.0)
        paint(rgb, c["moon"], (np.float32(0.35) + shaft * np.float32(0.90)) * np.float32(s_pow), st["front_roof"])

        # Whole lilac layer sinking continuously downward (1.0 -> 0.0) across all 4 posts!
        sink_y = 1.0 - ((st["phase"] * 0.42) % 1.0) if st["sink_t"] > 1.8 else max(0.05, 1.0 - st["sink_t"] * 0.55)
        layer = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(sink_y)) * np.float32(2.6), 0.0, 1.0)
        paint(rgb, c["lilac"], layer * st["p_front"] * np.float32(1.05 * s_pow), st["posts"])
        paint(rgb, c["swarm"], np.clip((layer - 0.45) * 1.9, 0.0, 1.0) * st["p_front"] * np.float32(0.85 * s_pow), st["posts"])

        # Glinting pale-cyan stragglers left behind above the sinking layer!
        above = (st["p_y01"] > sink_y + 0.12).astype(np.float32) * st["p_strag"]
        paint(rgb, c["straggle"], above * st["p_front"] * np.float32(0.95 * sinking * alive), st["posts"])

        # Bioluminescent lilac specks drifting along the side rails too!
        s_band = np.clip(1.0 - np.abs(st["s_y01"] - np.float32(sink_y)) * np.float32(2.8), 0.0, 1.0)
        paint(rgb, c["lilac"], s_band * st["s_specks"] * np.float32(0.85 * sinking * alive), st["side_all"])
        if second:
            paint(rgb, c["straggle"], s_band * st["s_specks"] * np.float32(0.55 * sinking * alive), st["side_all"])

    # --- 3. FULL-POWER 1.59-LOUDNESS KOVE DNB DRUMS & BASS (whenever s.drive is high) -----------
    go = drive * alive * (0.18 + 0.94 * sinking) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: synchronized downward sinking swarm plunging down both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - (np.float32(1.0) - st["fp_y01"])
        plunge = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["lilac"], plunge * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["moon"], plunge * np.float32(0.55 * go * k_env), st["front_posts"])

    # SNARE: piercing moon-white flash on front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["moon"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["straggle"], 0.72 * go * s_env, st["front_roof"])

    # BASS: deep nocturnal abyss & lilac floor swell
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["lilac"] if sinking > 0.4 else c["abyss"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: KOVE NOCTURNAL SYNTH LEAD (stays on top via s.hero_light) -----------------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        ray = np.clip(1.0 - np.abs(st["f_px"] - np.float32(st["lead_x"])) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["moon"], ray * np.float32(l_env * 0.92), st["front_all"])
        paint(rgb, c["straggle"], ray * np.float32(l_env * 0.60), st["front_all"])
