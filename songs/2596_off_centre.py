"""A gyratory crusher in the ore mill: a heavy cast-iron cone hangs off-centre inside the frame so it leans
rather than spins, sending a narrow crush-gap round and round the top ring while rust-red ore boulders
drop from the top edges and get nipped smaller each lap. On the drop the off-centre lean widens until the
cone knocks corner after corner with bright metal sparks, pulverising the ore into a blazing downward
stream of hot red grit pouring down all four posts and across the floor."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Off Centre", "artist": "Joe Ford", "bpm": 172.0, "seconds": 314}
SWATCHES = {
    "iron": "#6f7f94",
    "rust": "#cc4218",
    "grit": "#ff2008",
    "knock": "#ffe285",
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
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front)
    front_corners = np.flatnonzero(at.corner & front)
    front_floor = np.flatnonzero(front & floor)
    front_roof = np.flatnonzero(front & roof)

    # 4 corner-zones around the cube so the leaning cone can knock corner after corner!
    c_zones = (
        np.flatnonzero(at.corner & (px < 0) & (pz > 0)),
        np.flatnonzero(at.corner & (px > 0) & (pz > 0)),
        np.flatnonzero(at.corner & (px > 0) & (pz < 0)),
        np.flatnonzero(at.corner & (px < 0) & (pz < 0)),
    )

    rf_ang = (at.around[roof_all]).astype(np.float32)
    rf_front = np.where(pz[roof_all] > 0.55, 1.25, 0.55).astype(np.float32)

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "roof_all": roof_all,
        "rf_ang": rf_ang,
        "rf_front": rf_front,
        "posts": posts,
        "p_y01": ((py[posts] + 1.0) * 0.5).astype(np.float32),
        "p_front": np.where(pz[posts] > 0.55, 1.25, 0.50).astype(np.float32),
        "p_grit": (at.grain[posts] > 0.32).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "c_zones": c_zones,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "crush_t": 9.0,
        "knock_q": 0,
        "knock_t": 9.0,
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
        st["crush_t"] = st["knock_t"] = st["kick_t"] = st["snare_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["crush_t"] = 0.0
    st["crush_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    crushing = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - crushing
    vis = max(alive, 0.20)

    # Eccentric leaning cone position orbiting around the top ring (0..1)!
    lean_pos = (st["phase"] * (0.28 if crushing > 0.4 else 0.14)) % 1.0
    d_lean = np.abs(((st["rf_ang"] - np.float32(lean_pos) + np.float32(0.5)) % np.float32(1.0)) - np.float32(0.5))
    cone_arc = np.clip(1.0 - d_lean * np.float32(4.2), 0.0, 1.0)
    paint(rgb, c["iron"], cone_arc * st["rf_front"] * np.float32((0.68 + 0.35 * crushing) * vis * narrow), st["roof_all"])

    # --- 1. QUIET / BUILD: RUST-RED BOULDERS DROPPING & GETTING NIPPED SMALLER ------------------
    if calm > 0.03:
        b_y = 1.0 - ((st["phase"] * 0.22) % 1.0)
        boulder = np.clip(1.0 - np.abs(st["p_y01"] - np.float32(b_y)) * np.float32(5.0), 0.0, 1.0)
        paint(rgb, c["rust"], boulder * st["p_front"] * np.float32((0.85 + 0.25 * drive) * vis * calm * narrow), st["posts"])
        paint(rgb, c["iron"], 0.30 * vis * calm * narrow, st["front_floor"])

    # --- 2. THE DROP & STORM: CONE KNOCKS CORNER AFTER CORNER & HOT RED GRIT POURS DOWN! --------
    if crushing > 0.03:
        if ear.beat:
            st["knock_q"] = (st["knock_q"] + 1) % 4
            st["knock_t"] = 0.0
        st["knock_t"] += beats

        burst = math.exp(-st["crush_t"] / 1.4) if st["crush_t"] < 4.5 else 0.0
        c_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * crushing * alive

        # Metal-on-metal knock spark on the struck corner!
        k_sp = math.exp(-st["knock_t"] / 0.35) if st["knock_t"] < 1.2 else 0.0
        paint(rgb, c["knock"], 1.15 * k_sp * crushing * alive, st["c_zones"][st["knock_q"]])

        # Blazing downward stream of pulverized hot-red grit pouring straight down all 4 posts!
        pour = (st["phase"] * 0.85) % 1.0
        stream = np.clip(np.sin((st["p_y01"] + np.float32(pour)) * np.float32(18.85)) + np.float32(0.25), 0.0, 1.0)
        paint(rgb, c["grit"], stream * st["p_grit"] * st["p_front"] * np.float32(1.15 * c_pow), st["posts"])
        paint(rgb, c["rust"], (np.float32(1.0) - st["p_grit"]) * stream * st["p_front"] * np.float32(0.75 * c_pow), st["posts"])

        # Hot crushed ore glowing on the top ring & front floor
        paint(rgb, c["grit"], 0.65 * c_pow * (0.5 + 0.5 * h.level), st["front_floor"])
        if second:
            paint(rgb, c["knock"], cone_arc * st["rf_front"] * np.float32(0.72 * c_pow), st["roof_all"])

    # --- 3. MONSTER 172 BPM JOE FORD DRUMS & SUB (whenever s.drive is high) ---------------------
    go = drive * alive * (0.18 + 0.94 * crushing) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: heavy downward crush cascade pouring down both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - (np.float32(1.0) - st["fp_y01"])
        cascade = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["grit"] if crushing > 0.4 else c["rust"], cascade * np.float32(1.18 * go * k_env), st["front_posts"])

    # SNARE: blinding metal-on-metal knock spark on front corners & roof!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["knock"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["iron"], 0.72 * go * s_env, st["front_roof"])

    # BASS: heavy hot-red ore bed glowing along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["rust"], 0.82 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: WOBBLING ECCENTRIC NEURO BASS (stays on top via s.hero_light) -------------
    if h.level > 0.26 and (crushing > 0.3 or h.on):
        b_pow = (h.level - 0.16) * s.hero_light * vis * (0.35 + 0.80 * crushing)
        paint(rgb, c["knock"], cone_arc * st["rf_front"] * np.float32(0.85 * b_pow), st["roof_all"])
