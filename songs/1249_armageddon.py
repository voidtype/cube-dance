"""The last day of the inner planets: a slow, flat wall of deep red sun covers the left edge and advances
step by step across the front frame toward three small waiting worlds — grey Mercury, yellow Venus, and
blue Earth — each flaring like a match as the solar rim reaches it. On the drop the wall reaches blue
Earth: its seas erupt into blinding white steam across the front face and the enormous red-giant wall
takes the frame. Kicks launch blazing corona flares up the front posts, snares burst boiling white steam
on the corners and roof, sub-bass roars crimson along the floor, and the second drop converges solar
walls from both sides."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Armageddon", "artist": "Camo & Krooked", "bpm": 174.0, "seconds": 298}
SWATCHES = {
    "redsun": "#de1408",
    "corona": "#ff6200",
    "mercury": "#a4b0c2",
    "venus": "#ffd836",
    "earth": "#1c98ff",
    "steam": "#f2fbff",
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

    f_px = np.ascontiguousarray(px[front_all])
    f_py = np.ascontiguousarray(py[front_all])

    # Three small waiting worlds along the front bottom & top orbital plane:
    # Mercury (-0.36), Venus (+0.20), Earth (+0.78)
    w_merc = np.clip(1.0 - np.abs(f_px + np.float32(0.36)) * np.float32(7.5), 0.0, 1.0).astype(np.float32)
    w_ven = np.clip(1.0 - np.abs(f_px - np.float32(0.20)) * np.float32(6.5), 0.0, 1.0).astype(np.float32)
    w_earth = np.clip(1.0 - np.abs(f_px - np.float32(0.78)) * np.float32(5.5), 0.0, 1.0).astype(np.float32)

    # Precomputed trig for boiling solar convection cells on front_all
    sol_a = (f_px * 3.8 + f_py * 3.2).astype(np.float32)

    return {
        "hero": Hero("lead", 280, 950),
        "score": Score(),
        "front_all": front_all,
        "f_px": f_px,
        "f_py": f_py,
        "f_grain": np.ascontiguousarray(at.grain[front_all]),
        "w_merc": w_merc,
        "w_ven": w_ven,
        "w_earth": w_earth,
        "sol_cos": np.cos(sol_a).astype(np.float32),
        "sol_sin": np.sin(sol_a).astype(np.float32),
        "side_all": side_all,
        "s_z01": ((pz[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "front_roof": front_roof,
        "phase": 0.0,
        "boil_t": 9.0,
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
        st["boil_t"] = st["kick_t"] = st["snare_t"] = st["lead_t"] = 9.0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["boil_t"] = 0.0
    st["boil_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    engulfed = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - engulfed
    vis = max(alive, 0.20)
    f_px, f_py = st["f_px"], st["f_py"]

    # --- 1. QUIET / BUILD: ADVANCING RED GIANT WALL & THREE WAITING INNER PLANETS ---------------
    if calm > 0.03:
        # Sun wall advances step-by-step from left (-0.95) toward Earth (+0.62)
        sun_x = 0.58 if pre_drop else (-0.92 + 1.45 * min(1.0, (s.opened % 40) / 40.0))
        in_sun = np.clip((np.float32(sun_x) - f_px) * np.float32(6.0), 0.0, 1.0)
        rim = np.clip(1.0 - np.abs(f_px - np.float32(sun_x)) * np.float32(8.0), 0.0, 1.0)
        c_g = (0.55 + 0.18 * drive) * vis * calm * narrow
        paint(rgb, c["redsun"], in_sun * np.float32(c_g), st["front_all"])
        paint(rgb, c["corona"], rim * np.float32(c_g * 1.25), st["front_all"])

        # Waiting planets ahead of the wall; flare like a match right as the wall hits them!
        for wx, w_mask, col_name in ((-0.36, st["w_merc"], "mercury"), (0.20, st["w_ven"], "venus"), (0.78, st["w_earth"], "earth")):
            if sun_x < wx - 0.08:
                paint(rgb, c[col_name], w_mask * np.float32(0.95 * vis * calm * narrow), st["front_all"])
            elif sun_x < wx + 0.18:
                # Flares like a match!
                paint(rgb, c["steam"], w_mask * np.float32(1.25 * vis * calm), st["front_all"])

    # --- 2. THE DROP & STORM: EARTH'S SEAS BOIL INTO WHITE STEAM & THE RED WALL TAKES THE FRAME -
    if engulfed > 0.03:
        # White steam explosion right on the drop (boil_t < 2.2 beats)!
        if st["boil_t"] < 2.5:
            st_env = math.exp(-st["boil_t"] / 0.85)
            steam_r = np.float32(0.25 + 1.45 * st["boil_t"])
            billow = np.clip(1.0 - np.abs(np.abs(f_px - np.float32(0.65)) - steam_r) * np.float32(2.6), 0.0, 1.0)
            paint(rgb, c["steam"], (billow + np.float32(0.35)) * np.float32(1.15 * st_env * alive), st["front_all"])

        burst = math.exp(-st["boil_t"] / 1.5) if st["boil_t"] < 4.5 else 0.0
        s_pow = (0.90 + 0.40 * ear.thump * drive + 0.55 * burst) * engulfed * alive

        # Boiling red-giant solar convection across the front frame!
        phi = st["phase"] * 1.15
        boil = np.float32(0.55) + np.float32(0.45) * (st["sol_cos"] * np.float32(math.cos(phi)) + st["sol_sin"] * np.float32(math.sin(phi)))
        paint(rgb, c["redsun"], boil * np.float32(1.05 * s_pow), st["front_all"])
        paint(rgb, c["corona"], np.clip((boil - 0.52) * 2.2, 0.0, 1.0) * np.float32(0.95 * s_pow), st["front_all"])

        # Lingering wisps of white steam boiling off the roof!
        steam_wisp = (st["f_grain"] > 0.62).astype(np.float32) * (f_py > 0.55).astype(np.float32)
        paint(rgb, c["steam"], steam_wisp * np.float32(0.75 * engulfed * alive), st["front_all"])

        # Advancing solar wall along the side rails!
        s_wave = np.clip(1.0 - np.abs(st["s_z01"] - np.float32((st["phase"] * 0.42) % 1.0)) * np.float32(3.2), 0.0, 1.0)
        paint(rgb, c["redsun"], s_wave * np.float32(0.85 * engulfed * alive), st["side_all"])
        if second:
            paint(rgb, c["corona"], s_wave * np.float32(0.65 * engulfed * alive), st["side_all"])

    # --- 3. APOCALYPTIC 1.57-LOUDNESS CAMO & KROOKED DRUMS & BASS (whenever s.drive is high) ----
    go = drive * alive * (0.18 + 0.94 * engulfed) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: coronal mass ejection launching corona orange & red up both front posts!
    if st["kick_t"] < 1.15 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.36)
        gap = np.float32(1.48 * st["kick_t"]) - st["fp_y01"]
        flare = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["corona"], flare * np.float32(1.15 * go * k_env), st["front_posts"])
        paint(rgb, c["steam"], flare * np.float32(0.45 * go * k_env), st["front_posts"])

    # SNARE: boiling white ocean-steam burst on front corners & roof!
    if st["snare_t"] < 0.80 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.22)
        paint(rgb, c["steam"], 0.98 * go * s_env, st["front_corners"])
        paint(rgb, c["corona"], 0.72 * go * s_env, st["front_roof"])

    # BASS: deep crimson solar core along the front floor
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["redsun"], 0.88 * b_lvl, st["front_floor"])

    rgb *= s.light

    # --- 4. THE HERO: CINEMATIC SYNTH LEAD PROMINENCE (stays on top via s.hero_light) -----------
    if h.note:
        st["lead_t"] = 0.0
        st["lead_x"] = (h.pitch - 0.5) * 1.55
    st["lead_t"] += beats

    if st["lead_t"] < 1.6 and (h.held > 0.05 or h.level > 0.16):
        l_env = math.exp(-st["lead_t"] / 0.50) * (0.55 + 0.65 * h.level) * s.hero_light * vis
        arc = np.clip(1.0 - np.abs(f_px - np.float32(st["lead_x"])) * np.float32(5.0), 0.0, 1.0)
        paint(rgb, c["corona"] if engulfed > 0.4 else c["earth"], arc * np.float32(l_env * 0.88), st["front_all"])
        paint(rgb, c["steam"], np.clip((arc - 0.5) * 2.0, 0.0, 1.0) * np.float32(l_env * 0.72), st["front_all"])
