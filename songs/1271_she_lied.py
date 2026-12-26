"""A lie detector: three thin ink-blue pens — pulse, breath and sweat — scratch level traces across scrolling
graph-paper ticks on the front posts, twitching cyan-blue each time the voice comes in. On the drop the
needles go mad: jagged crimson spikes slash violently from floor to roof across the front posts and scroll
down the side paper-roll, while a single eerily flat sea-green calm line glows steadily along the front
floor underneath, giving her away. Kicks slam crimson needle spikes floor-to-roof, snares peg the white
paper corners, and Mistabishi's deep sub-bass steadies the calm baseline beneath the storm."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "She Lied", "artist": "Mistabishi", "bpm": 174.0, "seconds": 417}
SWATCHES = {
    "paper": "#edf2f0",
    "ink": "#1a6eff",
    "twitch": "#5ce8ff",
    "spike": "#ff0d1f",
    "calm": "#00e6a4",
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
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    fp_y = np.ascontiguousarray(py[front_posts])
    # Three level polygraph pen heights on the front posts: pulse (+0.48), breath (0.0), sweat (-0.48)
    pens = (
        np.clip(1.0 - np.abs(fp_y - np.float32(0.48)) * np.float32(9.5), 0.0, 1.0).astype(np.float32),
        np.clip(1.0 - np.abs(fp_y) * np.float32(9.5), 0.0, 1.0).astype(np.float32),
        np.clip(1.0 - np.abs(fp_y + np.float32(0.48)) * np.float32(9.5), 0.0, 1.0).astype(np.float32),
    )
    # Graph-paper horizontal grid ticks along the front posts
    grid = (np.sin(fp_y * np.float32(28.0)) > 0.72).astype(np.float32)

    return {
        "hero": Hero("voice", 350, 1250),
        "score": Score(),
        "front_all": front_all,
        "f_px": np.ascontiguousarray(px[front_all]),
        "f_py": np.ascontiguousarray(py[front_all]),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y": fp_y,
        "fp_y01": ((fp_y + 1.0) * 0.5).astype(np.float32),
        "pens": pens,
        "grid": grid,
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "mad_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
        "twitch_t": 9.0,
        "twitch_pen": 0,
        "vox_y": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["phase"] = st["bass"] = 0.0
        st["mad_t"] = st["kick_t"] = st["snare_t"] = st["twitch_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["mad_t"] = 0.0
    st["mad_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    mad = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    quiet = 1.0 - mad
    vis = max(alive, 0.20)

    # --- 1. QUIET / BUILD: THREE LEVEL INK-BLUE PENS & GRAPH-PAPER TICKS ------------------------
    if quiet > 0.03:
        # Faint graph-paper middle grid
        paint(rgb, c["paper"], st["grid"] * np.float32(0.32 * vis * quiet * narrow), st["front_posts"])

        # Three steady ink-blue pens (pulse, breath, sweat) — one twitches on every voice note!
        tw_env = math.exp(-st["twitch_t"] / 0.45) if st["twitch_t"] < 1.5 else 0.0
        pen_g = (0.72 + 0.20 * drive) * vis * quiet * narrow
        for k, pm in enumerate(st["pens"]):
            if k == st["twitch_pen"] and tw_env > 0.05:
                # Nervous twitch!
                paint(rgb, c["twitch"], pm * np.float32((0.90 + 0.55 * tw_env) * vis * quiet * narrow), st["front_posts"])
            else:
                paint(rgb, c["ink"], pm * np.float32(pen_g), st["front_posts"])
        # Subtle calm paper baseline
        paint(rgb, c["paper"], 0.24 * vis * quiet * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: MAD CRIMSON SPIKES FLOOR-TO-ROOF + ONE CALM GREEN LINE UNDERNEATH -
    if mad > 0.03:
        burst = math.exp(-st["mad_t"] / 1.4) if st["mad_t"] < 4.5 else 0.0
        m_pow = (0.90 + 0.42 * ear.thump * drive + 0.55 * burst) * mad * alive

        # Jagged red polygraph spikes slashing violently floor-to-roof up both front posts!
        saw1 = math.sin(st["phase"] * 2.6) * 0.92
        saw2 = math.cos(st["phase"] * 3.4 + act) * 0.92
        sp1 = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(saw1)) * np.float32(2.4), 0.0, 1.0)
        sp2 = np.clip(1.0 - np.abs(st["fp_y"] - np.float32(saw2)) * np.float32(2.8), 0.0, 1.0)
        paint(rgb, c["spike"], np.maximum(sp1, sp2) * np.float32(1.15 * m_pow), st["front_posts"])
        # Red needle pegging the top roof!
        paint(rgb, c["spike"], 0.72 * m_pow * (0.5 + 0.5 * ear.thump), st["front_roof"])

        # Speeding polygraph paper roll scrolling backwards along the side rails with crimson spikes!
        roll = (st["phase"] * 0.85) % 1.0
        s_spikes = np.clip(np.sin((st["s_z01"] + np.float32(roll)) * np.float32(22.0)) - np.float32(0.25), 0.0, 1.0) * np.float32(1.35)
        paint(rgb, c["spike"], s_spikes * np.float32(0.88 * mad * alive), st["side_all"])
        if second:
            paint(rgb, c["paper"], np.clip((s_spikes - 0.6) * 2.5, 0.0, 1.0) * np.float32(0.65 * mad * alive), st["side_all"])

        # THE SINGLE EERILY CALM FLAT LINE UNDERNEATH THAT GIVES HER AWAY!
        paint(rgb, c["calm"], (0.78 + 0.25 * st["bass"]) * mad * alive, st["front_floor"])

    # --- 3. FULL-POWER 174 BPM DRUMS & SUB (whenever s.drive is high) ---------------------------
    go = drive * alive * (0.18 + 0.94 * mad) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: violent crimson polygraph spike slashing floor-to-roof up the front posts!
    if st["kick_t"] < 1.10 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.52 * st["kick_t"]) - st["fp_y01"]
        slash = np.clip(gap * np.float32(11.0), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.4), 0.0, 1.0)
        paint(rgb, c["spike"] if mad > 0.4 else c["ink"], slash * np.float32(1.20 * go * k_env), st["front_posts"])

    # SNARE: needle pegging the graph-paper corners!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["paper"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["spike"] if mad > 0.4 else c["twitch"], 0.72 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. THE HERO: VOICE TWITCHING THE PENS (stays on top via s.hero_light) ------------------
    if h.note:
        st["twitch_t"] = 0.0
        st["twitch_pen"] = (st["twitch_pen"] + 1) % 3
        st["vox_y"] = (h.pitch - 0.5) * 1.45
    st["twitch_t"] += beats

    if st["twitch_t"] < 1.5 and (h.held > 0.05 or h.level > 0.16):
        v_env = math.exp(-st["twitch_t"] / 0.48) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        needle = np.clip(1.0 - np.abs(st["f_py"] - np.float32(st["vox_y"])) * np.float32(5.8), 0.0, 1.0)
        if mad > 0.4:
            paint(rgb, c["paper"], needle * np.float32(v_env * 0.90), st["front_all"])
            paint(rgb, c["spike"], needle * np.float32(v_env * 0.75), st["front_all"])
        else:
            paint(rgb, c["twitch"], needle * np.float32(v_env * 0.85), st["front_all"])
