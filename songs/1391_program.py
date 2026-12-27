"""A digger wasp stuck in its routine: a black and orange dart drags its catch to a hole in one floor
corner, goes in to check, comes out, and finds the catch nudged one step back. So it does it all
again, exactly the same. The drop runs four wasps on four corners in lockstep, and the last one's
catch gets up and walks off."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Program",
    "artist": "Noisia, Phace",
    "bpm": 170.0,
    "seconds": 316,
}
SWATCHES = {
    "wasp": "#ff6a08",
    "catch": "#74fa9c",
    "burrow": "#b06224",
    "lock": "#fff0b4",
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
    right_post = np.flatnonzero(at.post & front & (px > 0))
    front_corners = np.flatnonzero(at.corner & front)
    front_roof = np.flatnonzero(front & roof)
    front_floor = np.flatnonzero(front & floor)
    escape_rail = np.flatnonzero(roof & (px > 0.72) & (pz <= 0.62) & (pz > -0.40))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    ff_x = np.ascontiguousarray(px[front_floor])
    fr_x = np.ascontiguousarray(px[front_roof])
    rp_y = np.ascontiguousarray(((py[right_post] + 1.0) * 0.5).astype(np.float32))

    # Distance from nearest of the 4 front corners (for 4-corner lockstep wasps!)
    dc = np.minimum(
        np.minimum(
            np.sqrt((fx + np.float32(0.90)) ** 2 + (fy + np.float32(0.90)) ** 2),
            np.sqrt((fx - np.float32(0.90)) ** 2 + (fy + np.float32(0.90)) ** 2),
        ),
        np.minimum(
            np.sqrt((fx + np.float32(0.90)) ** 2 + (fy - np.float32(0.90)) ** 2),
            np.sqrt((fx - np.float32(0.90)) ** 2 + (fy - np.float32(0.90)) ** 2),
        ),
    ).astype(np.float32)

    return {
        "hero": Hero("lead", 301, 570),
        "score": Score(),
        "front_all": front_all,
        "front_posts": front_posts,
        "right_post": right_post,
        "front_corners": front_corners,
        "front_roof": front_roof,
        "front_floor": front_floor,
        "escape_rail": escape_rail,
        "fx": fx,
        "fy": fy,
        "ff_x": ff_x,
        "fr_x": fr_x,
        "rp_y": rp_y,
        "dc": np.ascontiguousarray(dc),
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

    lockstep = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - lockstep
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats

    ff_x = st["ff_x"]

    # --- 1. QUIET / VERSES: ONE DIGGER WASP STUCK IN ITS EXACT 8-BEAT SPHEX LOOP ---------------
    if calm > 0.03:
        sc = vis * calm * narrow
        # Subtle burrow & track framing along floor and posts
        paint(rgb, c["burrow"], (0.44 + 0.18 * bass) * sc, st["front_floor"])
        paint(rgb, c["burrow"], (0.34 + 0.16 * drive) * sc, st["front_posts"])
        paint(rgb, c["burrow"], (0.24 + 0.12 * drive) * sc, st["front_roof"])

        # Exact 8-beat loop on front_floor:
        # 0.0..2.8: wasp drags green catch left toward burrow (-0.05 -> -0.74)
        # 2.8..4.6: wasp ducks inside burrow (-0.95); catch waits at -0.74
        # 4.6..5.6: catch gets nudged one step back (-0.74 -> -0.05)!
        # 5.6..8.0: wasp pops back out & darts back to -0.05 to repeat!
        cyc8 = st["phase"] % 8.0
        if cyc8 < 2.8:
            u = cyc8 / 2.8
            catch_x = -0.05 - 0.69 * u
            wasp_x = catch_x - 0.18
            wasp_vis = 1.0
        elif cyc8 < 4.6:
            catch_x = -0.74
            wasp_x = -0.94
            wasp_vis = 0.35
        elif cyc8 < 5.6:
            u = (cyc8 - 4.6) / 1.0
            catch_x = -0.74 + 0.69 * u
            wasp_x = -0.94
            wasp_vis = 0.45
        else:
            u = (cyc8 - 5.6) / 2.4
            catch_x = -0.05
            wasp_x = -0.90 + 0.68 * u
            wasp_vis = 1.0

        # Black-and-orange striped wasp dart!
        dw = np.abs(ff_x - np.float32(wasp_x))
        wasp_m = np.clip(1.0 - dw / np.float32(0.34), 0.0, 1.0) * (np.sin(dw * np.float32(36.0)) > -0.25).astype(np.float32)
        catch_m = np.clip(1.0 - np.abs(ff_x - np.float32(catch_x)) / np.float32(0.24), 0.0, 1.0)
        paint(rgb, c["wasp"], wasp_m * np.float32(1.22 * wasp_vis * sc), st["front_floor"])
        paint(rgb, c["catch"], catch_m * np.float32(1.18 * sc), st["front_floor"])

    # --- 2. THE DROP: FOUR WASPS ON FOUR CORNERS IN LOCKSTEP + CATCH GETS UP & WALKS OFF! ------
    if lockstep > 0.03:
        # 4-beat mechanical lockstep surge out from ALL FOUR front corners simultaneously!
        u4 = (st["phase"] % 4.0) / 4.0
        reach = 0.18 + 0.68 * math.sin(math.pi * u4)
        # Black-and-orange striped wasp darts pulsing in lockstep from all 4 corners
        dart = np.clip(1.0 - np.abs(st["dc"] - np.float32(reach)) / np.float32(0.36), 0.0, 1.0)
        stripe = (np.sin(st["dc"] * np.float32(28.0) - np.float32(st["phase"] * 6.0)) > -0.20).astype(np.float32)
        l_pow = (0.95 + 0.36 * drive + 0.30 * bass) * lockstep * vis
        paint(rgb, c["wasp"], dart * stripe * np.float32(1.22 * l_pow), st["front_all"])
        paint(rgb, c["burrow"], (0.44 + 0.32 * bass) * lockstep * vis, st["front_floor"])
        paint(rgb, c["burrow"], (0.34 + 0.24 * drive) * lockstep * vis, st["front_roof"])

        # Meanwhile, the last one's green catch gets up and WALKS OFF up the right post & across the roof!
        walk_u = (st["phase"] % 16.0) / 16.0
        stride = 0.72 + 0.28 * abs(math.sin(st["phase"] * 3.14))
        if walk_u < 0.5:
            # Walking steadily UP the right post
            wy = walk_u * 2.0
            c_walk = np.clip(1.0 - np.abs(st["rp_y"] - np.float32(wy)) / np.float32(0.22), 0.0, 1.0)
            paint(rgb, c["catch"], c_walk * np.float32(1.25 * stride * lockstep * vis), st["right_post"])
        else:
            # Walking off across the roof & out onto the escape depth rail!
            wx = 0.90 - 1.80 * ((walk_u - 0.5) * 2.0)
            c_walk = np.clip(1.0 - np.abs(st["fr_x"] - np.float32(wx)) / np.float32(0.26), 0.0, 1.0)
            paint(rgb, c["catch"], c_walk * np.float32(1.25 * stride * lockstep * vis), st["front_roof"])
            paint(rgb, c["catch"], 0.65 * stride * lockstep * vis, st["escape_rail"])

    # --- 3. 170 BPM NOISIA & PHACE SURGICAL NEUROFUNK DRUMS ------------------------------------
    go = drive * alive * (0.20 + 0.90 * lockstep) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.25)
        paint(rgb, c["wasp"], 0.84 * go * k_env, st["front_floor"])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["lock"], 0.96 * go * s_env, st["front_corners"])
        paint(rgb, c["wasp"], 0.62 * go * s_env, st["front_roof"])

    rgb *= s.light

    # --- 4. HERO LEAD (Noisia & Phace robotic bass): rides on top via s.hero_light -------------
    if h.level > 0.22 and (lockstep > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * lockstep)
        paint(rgb, c["lock"], 0.68 * h_pow, st["front_corners"])
        paint(rgb, c["catch"], 0.56 * h_pow, st["front_roof"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
