"""A cipher wheel. Two square rings of crisp steel-blue ticks, one high along the roof and one low along the
floor, ratchet against each other a notch per snare while tilted connecting lines join top letters to the
wrong bottom letters and encrypted nonsense shimmers along the front posts.

Right before a drop the rings race tight and narrow down. At the drop the rings snap dead in step, the
scrambled lines vanish, and blazing acid-white columns lock dead vertical across the posts and aligned front
ticks, spelling out a single sharp one-word message. Across 8-bar acts the locked wheel shifts in unison,
sweeps a vertical decode shutter across the crowd, and escalates to a full double-ring decode."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Cypher", "artist": "Mefjus, Kasra", "bpm": 172.0, "seconds": 323}
SWATCHES = {
    "steel": "#2878e0",
    "slate": "#10306e",
    "cyan": "#2ce0ff",
    "acid": "#e2ff78",
    "white": "#f4fff8",
}
KNOBS = {
    "ticks": Knob(1.0, 0.4, 1.5),
    "scramble": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "ratchet": Pad("fire", "cyan"),
    "decode": Pad("hold", "acid"),
}
TAU = 2 * np.pi
NOTCHES = 16  # 4 crisp cipher ticks per rail


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += tone * much[lit].astype(np.float32)[:, None]


def perimeter_u(x, z):
    """Evenly spaced 0..1 coordinate around a square ring so ticks are equal width on every rail."""
    big = np.maximum(np.abs(x), np.abs(z)) + 1e-6
    a, b = x / big, z / big
    u = np.where(
        b >= np.abs(a), 1.0 + a,
        np.where(a >= np.abs(b), 3.0 - b,
        np.where(b <= -np.abs(a), 5.0 - a, 7.0 + b)),
    ) / 8.0
    return (u % 1.0).astype(np.float32)


def ring_ticks(u, phase, width):
    """Crisp square-wave cipher ticks around a ring, with clean black gaps between notches."""
    v = (u * NOTCHES + phase) % 1.0
    dist = np.abs(v - 0.5)
    return np.clip((width - dist) * 26.0, 0.0, 1.0)


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    high = np.flatnonzero(cube.rails & (y > 0.95))
    low = np.flatnonzero(cube.rails & (y < -0.95))
    posts = np.flatnonzero(cube.posts)
    corners = np.flatnonzero(cube.corners)
    # Outer vertical rods of the posts for razor-sharp dead-vertical laser columns (keeps coverage crisp & lean!)
    p_outer = ((np.abs(x[posts]) > 1.23) & (np.abs(z[posts]) > 1.23)).astype(np.float32)
    return {
        "hero": Hero("stab", 300, 1150),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "high": high,
        "low": low,
        "posts": posts,
        "corners": corners,
        "hi_u": perimeter_u(x[high], z[high]),
        "lo_u": perimeter_u(x[low], z[low]),
        "hi_front": np.where(z[high] > 0.3, 1.0, 0.28).astype(np.float32),
        "lo_front": np.where(z[low] > 0.3, 1.0, 0.28).astype(np.float32),
        "post_y": ((y[posts] + 1.3) / 2.6).astype(np.float32),
        "post_x": x[posts],
        "post_front": np.where(z[posts] > 0.0, 1.0, 0.25).astype(np.float32),
        "post_outer": p_outer,
        "post_grain": at.grain[posts],
        "corner_front": np.where(z[corners] > 0.0, 1.0, 0.0).astype(np.float32),
        "corner_diag": cube.diagonals[corners].astype(np.float32),
        "hi_goal": 0.0,
        "lo_goal": 3.5,
        "hi_pos": 0.0,
        "lo_pos": 3.5,
        "clock": 0.0,
        "locked": 0.0,
        "kick_age": 9.0,
        "snare_age": 9.0,
        "note_age": 9.0,
        "key_slot": 1,
        "wrong_slot": 3,
        "bass": 0.0,
        "drop_flash": 9.0,
        "tick_count": 0,
        "rms": 0.0,
        "rms_peak": 0.22,
        "calm_beats": 0.0,
        "surge_lock": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(hi_goal=0.0, lo_goal=3.5, hi_pos=0.0, lo_pos=3.5, clock=0.0, locked=0.0,
                  kick_age=9.0, snare_age=9.0, note_age=9.0, bass=0.0, drop_flash=9.0,
                  calm_beats=0.0, surge_lock=0.0)

    alive = min(1.0, 0.16 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["kick_age"] += beats
    st["snare_age"] += beats
    st["note_age"] += beats
    st["drop_flash"] += beats
    st["surge_lock"] = max(0.0, st["surge_lock"] - beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Raw RMS tracking for detecting the massive neurofunk surges (e.g. 44.8s & 201.1s) in addition to Chorus drops
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        raw_rms = float(np.sqrt(np.mean(mono * mono)))
    else:
        raw_rms = float(f.audio.level) * 0.28
    st["rms"] += (raw_rms - st["rms"]) * (1.0 - np.exp(-dt / (0.10 if raw_rms > st["rms"] else 0.45)))
    st["rms_peak"] = max(st["rms_peak"] * np.exp(-dt / 180.0), st["rms"], 0.22)
    quiet = st["rms"] < max(0.14, 0.50 * st["rms_peak"])
    if quiet:
        st["calm_beats"] += beats
    else:
        if st["calm_beats"] > 14.0 and st["rms"] > 0.20 and s.togo > 12.0:
            st["surge_lock"] = 16.0  # brief 4-bar lock flash when surging out of a quiet breakdown
            st["drop_flash"] = 0.0
        st["calm_beats"] = max(0.0, st["calm_beats"] - beats * 0.6)

    tick_k = f.knob["ticks"]
    scram_k = f.knob["scramble"]
    force_decode = f.pad["decode"].held

    # Hold & tighten right before a marked drop (s.togo < 8) so the locked acid-white drop hits MUCH brighter!
    tighten = 0.0
    if s.togo < 8.0 and s.since > 4.0 and not force_decode:
        tighten = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0))

    if s.drop:
        st["drop_flash"] = 0.0
        st["kick_age"] = 0.0
        st["locked"] = 1.0
        # Snap both rings into exact integer alignment!
        aligned = round(st["hi_goal"])
        st["hi_goal"] = st["lo_goal"] = float(aligned)

    in_drop = (s.drops > 0 and s.storm > 0.48 and s.calm < 6.0 and tighten < 0.35) or (st["surge_lock"] > 0.0 and tighten < 0.35) or force_decode
    lock_goal = 1.0 if in_drop else 0.0
    st["locked"] += (lock_goal - st["locked"]) * (1.0 - np.exp(-beats / (0.18 if lock_goal > st["locked"] else 1.4)))
    lk = st["locked"]

    act = (s.scene + (3 if s.drops >= 2 else 0)) % 4
    second = s.drops >= 2

    # Ratchet motion: snare turns high & low rings AGAINST each other before drop; in unison during drop!
    ratchet_hit = ear.snap or f.pad["ratchet"].pressed
    if ratchet_hit:
        st["snare_age"] = 0.0
        st["tick_count"] += 1
        step = way * (0.75 + 0.35 * scram_k)
        if lk < 0.5:
            st["hi_goal"] += step
            st["lo_goal"] -= step
        else:
            if act == 1:
                st["hi_goal"] += way * 1.0
                st["lo_goal"] = st["hi_goal"]
            else:
                st["lo_goal"] = st["hi_goal"]
    elif lk >= 0.5:
        st["lo_goal"] = st["hi_goal"]

    if ear.kick and (s.drive > 0.25 or lk > 0.3):
        st["kick_age"] = 0.0
    if h.note:
        st["note_age"] = 0.0
        st["key_slot"] = int(round(h.pitch * 3)) % 4
        st["wrong_slot"] = (st["key_slot"] + 1 + (st["tick_count"] % 2)) % 4

    # Springy mechanical detent interpolation for both rings
    snap_rate = 1.0 - np.exp(-beats / 0.14)
    st["hi_pos"] += (st["hi_goal"] - st["hi_pos"]) * snap_rate
    st["lo_pos"] += (st["lo_goal"] - st["lo_pos"]) * snap_rate

    xyz, x, y, z = st["xyz"], st["x"], st["y"], st["z"]
    hi_u, lo_u = st["hi_u"], st["lo_u"]
    hold_dim = 1.0 - 0.62 * tighten
    kick_env = np.exp(-st["kick_age"] / 0.42)
    snare_env = np.exp(-st["snare_age"] / 0.45)
    note_env = np.exp(-st["note_age"] / 0.48)

    # =========================================================================
    # 1. TWO SQUARE CIPHER RINGS: HIGH (ROOF) AND LOW (FLOOR)
    # =========================================================================
    # Crisp steel-blue ticks with PURE DARK gaps between notches (no solid wash!)
    t_w = (0.15 + 0.04 * lk + 0.04 * kick_env * lk) * tick_k * (1.0 - 0.38 * tighten)
    hi_t = ring_ticks(hi_u, st["hi_pos"], t_w)
    lo_t = ring_ticks(lo_u, st["lo_pos"], t_w)

    # Color shifts from cold steel-blue when scrambled -> bright cyan when locked in step!
    ring_col = c["steel"] * (1.0 - lk) + c["cyan"] * lk
    ring_w = alive * hold_dim * (0.65 + 0.32 * s.drive + 0.25 * lk)
    paint(rgb, ring_col, hi_t * ring_w * st["hi_front"], st["high"])
    paint(rgb, ring_col, lo_t * ring_w * st["lo_front"], st["low"])

    # =========================================================================
    # 2. SCRAMBLED PHASE (lk < 0.95): TILTED WRONG-LETTER LINES & POST NONSENSE
    # =========================================================================
    if lk < 0.95:
        sc_w = (1.0 - lk) * alive * hold_dim
        # Thin diagonal line slicing from a top letter to a WRONG bottom letter!
        tilt = 0.58 * np.sin(st["clock"] * np.pi / 4.0 * scram_k + 0.7 * st["hi_pos"])
        yaw = 0.35 * st["clock"] * scram_k
        wire = inside(slab(turned(xyz, yaw, 0.95 + tilt, 0.32), 0.065 * tick_k)) * (z > 0.05)
        paint(rgb, c["steel"], wire * (0.45 + 0.38 * s.drive) * sc_w)

        # Second counter-tilted wrong-letter strand when drums/wobble are driving hard
        if s.drive > 0.48:
            wire2 = inside(slab(turned(xyz, -yaw + 1.1, 0.85 - tilt, -0.35), 0.055 * tick_k)) * (z > 0.25)
            paint(rgb, c["cyan"], wire2 * (0.42 + 0.35 * st["bass"]) * sc_w)

        # Shimmering encrypted nonsense ticks flickering down the front posts
        py = st["post_y"]
        step_phase = int(st["clock"] * (4.0 + 4.0 * s.drive) * scram_k)
        glyph = ((st["post_grain"] * 17.3 + step_phase * 0.37 + py * 5.0) % 1.0)
        shimmer = (glyph > (0.82 - 0.14 * s.drive - 0.08 * st["bass"])).astype(np.float32)
        wob = 0.45 + 0.55 * np.sin(py * TAU * 2.0 - st["clock"] * np.pi * 1.5)
        paint(rgb, c["steel"], shimmer * wob * (0.45 + 0.45 * s.drive) * sc_w * st["post_front"], st["posts"])
        if snare_env > 0.18:
            cyan_bits = (glyph > 0.88).astype(np.float32)
            paint(rgb, c["cyan"], cyan_bits * snare_env * 0.95 * sc_w * st["post_front"], st["posts"])

    # =========================================================================
    # 3. LOCKED DROP PHASE (lk > 0.05): DEAD VERTICAL ACID-WHITE COLUMNS & ONE-WORD MESSAGE!
    # =========================================================================
    if lk > 0.05:
        go = lk * alive * hold_dim
        py = st["post_y"]
        px = st["post_x"]
        # Use razor-sharp outer vertical rods + kick-widened full front posts for dramatic vertical clarity
        front_p = (st["post_front"] > 0.5).astype(np.float32)
        rod = np.where(st["post_outer"] > 0.5, 1.0, 0.45 * kick_env).astype(np.float32)

        # DEAD VERTICAL ACID-WHITE COLUMNS ON THE FRONT POSTS
        if act == 0:
            # Pure dead-vertical lock: crisp acid-white vertical blades on front posts, subtle echo in back
            vert = (0.70 + 0.45 * kick_env + 0.18 * st["bass"]) * front_p * rod
            paint(rgb, c["acid"], vert * 1.05 * go, st["posts"])
            paint(rgb, c["white"], front_p * st["post_outer"] * (0.45 + 0.55 * max(kick_env, snare_env)) * go, st["posts"])
        elif act == 1:
            # Locked vertical laser bars dropping cleanly from top ring to bottom ring on kicks
            curtain = np.clip((0.75 - np.abs(py - (1.0 - min(1.0, st["kick_age"] * 1.35)))) * 3.8, 0.0, 1.0)
            paint(rgb, c["acid"], (0.28 + 0.85 * curtain) * front_p * rod * go, st["posts"])
            paint(rgb, c["white"], curtain * front_p * st["post_outer"] * 0.72 * go, st["posts"])
        elif act == 2:
            # Vertical decode shutter sweeping cleanly across front left <-> right
            sweep = np.sin(st["clock"] * np.pi / 4.0) * 1.35
            col_gate = np.clip((0.85 - np.abs(px - sweep)) * 2.8, 0.0, 1.0)
            paint(rgb, c["acid"], (0.22 + 0.90 * col_gate) * front_p * rod * go, st["posts"])
            paint(rgb, c["white"], col_gate * (0.45 + 0.55 * kick_env) * front_p * st["post_outer"] * go, st["posts"])
        else:
            # Second drop / double cipher: alternating left/right front pillars snapping on snares + crisp back outer needles!
            side_on = ((px > 0) == (st["tick_count"] % 2 == 0)).astype(np.float32)
            front_col = (0.35 + 0.78 * side_on + 0.30 * kick_env) * front_p * np.where(side_on > 0.5, 1.0, st["post_outer"])
            back_needle = (1.0 - front_p) * st["post_outer"] * (0.50 + 0.45 * kick_env)
            paint(rgb, c["acid"], (front_col + back_needle * 0.65) * go, st["posts"])
            paint(rgb, c["white"], side_on * front_p * st["post_outer"] * 0.78 * go, st["posts"])

        # THE ONE-WORD MESSAGE: 4 crisp spaced letter-blocks aligned dead-vertically on front roof & floor!
        for rail_idx, front_w in ((st["high"], st["hi_front"]), (st["low"], st["lo_front"])):
            rx = x[rail_idx]
            word_mask = np.zeros(rx.size, np.float32)
            word_centers = (-0.84, -0.30, 0.28, 0.84)
            word_widths = (0.11, 0.08, 0.13, 0.09) if not second else (0.13, 0.10, 0.09, 0.14)
            for cx, cw in zip(word_centers, word_widths):
                word_mask = np.maximum(word_mask, np.clip((cw * tick_k - np.abs(rx - cx)) * 26.0, 0.0, 1.0))
            is_front = (front_w > 0.5).astype(np.float32)
            word_pwr = (0.78 + 0.35 * kick_env + 0.22 * st["bass"]) * go * is_front
            paint(rgb, c["acid"], word_mask * word_pwr, rail_idx)
            paint(rgb, c["white"], word_mask * (0.38 + 0.52 * kick_env) * go * is_front, rail_idx)

        # Front corner diagonals flash crisp cyan lock brackets on snares (not constantly solid!)
        if snare_env > 0.15 or kick_env > 0.45:
            c_lock = st["corner_front"] * st["corner_diag"] * max(snare_env, 0.55 * kick_env)
            paint(rgb, c["cyan"], c_lock * 0.95 * go, st["corners"])

    # Drop lock-in shockwave: crisp vertical sheet snapping down from roof to floor on drop impact
    if st["drop_flash"] < 1.8:
        df = st["drop_flash"]
        fy = 1.3 - 1.6 * df
        band = np.clip((0.28 - np.abs(y - fy)) * 14.0, 0.0, 1.0) * (1.0 - df / 1.8) * (z > 0.0)
        paint(rgb, c["white"], band * 1.15 * alive)

    # Clean fade before drop via Score
    rgb *= s.light

    # =========================================================================
    # 4. HERO LAYER: METALLIC STAB LETTER HIGHLIGHT (WRONG PAIR vs DECODED VERTICAL)
    # =========================================================================
    if note_env > 0.04 or h.on:
        hw = s.hero_light * alive * (0.45 * h.level + 0.85 * note_env)
        slots = (-0.82, -0.28, 0.28, 0.82)
        top_x = slots[st["key_slot"]]
        bot_x = top_x if lk > 0.5 else slots[st["wrong_slot"]]
        # Highlight chosen top letter on front roof
        hi_hit = np.clip((0.18 - np.abs(x[st["high"]] - top_x)) * 22.0, 0.0, 1.0) * (st["hi_front"] > 0.5)
        lo_hit = np.clip((0.18 - np.abs(x[st["low"]] - bot_x)) * 22.0, 0.0, 1.0) * (st["lo_front"] > 0.5)
        h_col = c["white"] if lk > 0.5 else c["cyan"]
        paint(rgb, h_col, hi_hit * 1.10 * hw, st["high"])
        paint(rgb, h_col, lo_hit * 1.10 * hw, st["low"])
        if lk > 0.5:
            # Decoded stab punches an acid-white accent on the nearest front post!
            near_post = ((st["post_x"] * (1.0 if top_x >= 0 else -1.0)) > 0.0) & (st["post_front"] > 0.5)
            paint(rgb, c["white"], near_post.astype(np.float32) * 0.75 * hw, st["posts"])

    f.light("ratchet", c["cyan"], 0.25 + 0.75 * snare_env)
    f.light("decode", c["acid"], 0.25 + 0.75 * (1.0 if force_decode else lk))
