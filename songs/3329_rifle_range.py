"""She's the best shot on the rifle range: a row of tin hearts, lipstick red with cream rims, trundles
along the top gallery chain while a brass sight glides unhurriedly along the front counter below, framed
by brass rangefinder brackets on the front posts. On every clap a shot pings up to the aimed heart,
which flashes cream, folds flat, and rides on as a thin steel line. Vocals flare the aimed target and
horizontal brass crosshairs across the front posts.

At the drop she hits the jackpot: a bright brass sweep fans the entire row left-to-right in one pass,
the chain reverses, and every heart flips back up with a neat round hole pouring warm peach light
through its lipstick-red rim down the gallery frame. Across the disco choruses scenes evolve from
reversed jackpot galleries to counter-marching decks, a huge spinning bullseye wheel facing the crowd,
and twin-sight fanning volleys."""

import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, donut, inside, turned

API = 1
SONG = {"title": "Heartbreaker", "artist": "Crazy P", "bpm": 120.0, "seconds": 326}
SWATCHES = {
    "red": "#ff0e34",
    "cream": "#fff0c8",
    "brass": "#f0a418",
    "peach": "#ff843c",
    "steel": "#345076",
}
KNOBS = {
    "chain": Knob(1.0, 0.2, 2.2),
    "sight": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "fan": Pad("fire", "peach"),
    "reverse": Pad("toggle", "red"),
}
N_HEARTS = 5


def paint(rgb, idx, col, amp):
    if np.ndim(amp) == 0:
        if amp > 0.01:
            rgb[idx] += np.float32(amp) * col
        return
    j = np.flatnonzero(amp > 0.01)
    if j.size:
        rgb[idx[j]] += amp[j, None].astype(np.float32) * col


def paint_max(rgb, idx, col, amp):
    if np.ndim(amp) == 0:
        if amp > 0.01:
            rgb[idx] = np.maximum(rgb[idx], np.float32(amp) * col)
        return
    j = np.flatnonzero(amp > 0.01)
    if j.size:
        rgb[idx[j]] = np.maximum(rgb[idx[j]], amp[j, None].astype(np.float32) * col)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    top_front = np.flatnonzero((y > 0.82) & (z > 0.82))
    top_back = np.flatnonzero((y > 0.82) & (z < -0.82))
    bot_front = np.flatnonzero((y < -0.82) & (z > 0.82))
    bot_back = np.flatnonzero((y < -0.82) & (z < -0.82))
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    back_posts = np.flatnonzero(at.post & (z < -0.72))
    side_rails = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82))
    side_top = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82) & (y > 0.0))
    side_bot = np.flatnonzero((~at.post) & (np.abs(z) <= 0.82) & (y <= 0.0))
    top_corners = np.flatnonzero(at.corner & (y > 0.7))
    bot_corners = np.flatnonzero(at.corner & (y < -0.7))

    return {
        "hero": Hero("voice", 280, 1100),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "top_front": top_front,
        "top_back": top_back,
        "bot_front": bot_front,
        "bot_back": bot_back,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "side_rails": side_rails,
        "side_top": side_top,
        "side_bot": side_bot,
        "top_corners": top_corners,
        "bot_corners": bot_corners,
        "clock": 0.0,
        "chain": 0.0,
        "sight_x": 0.0,
        "down": np.zeros(N_HEARTS, np.float32),
        "ping": np.zeros(N_HEARTS, np.float32),
        "shot_age": 9.0,
        "shot_x": 0.0,
        "kick_age": 9.0,
        "bass": 0.0,
        "note_age": 9.0,
        "note_y": 0.2,
        "jackpot": 0.0,
        "fan_age": 9.0,
        "drop_beat": 0,
    }


def draw_heart_row(rgb, idx, coord, centres, down, ping, pierced, scale, c):
    """Draw a marching row of tin hearts along a rail."""
    u = coord[idx]
    for k in range(N_HEARTS):
        cx = centres[k]
        dist = np.abs(u - cx)
        d_flat = float(down[k])
        p_hit = float(ping[k])
        if pierced:
            # Pierced heart: warm peach hole pouring through a bold lipstick-red heart
            core = np.clip((0.105 - dist) * 24.0, 0.0, 1.0)
            ring = np.clip((0.205 - dist) * 22.0, 0.0, 1.0) * (1.0 - core)
            rim = np.clip((0.028 - np.abs(dist - 0.205)) * 42.0, 0.0, 1.0)
            paint_max(rgb, idx, c["peach"], core * scale * 1.15)
            paint_max(rgb, idx, c["red"], ring * scale * 1.10)
            paint_max(rgb, idx, c["cream"], rim * scale * (0.48 + 0.65 * p_hit))
        elif d_flat > 0.5:
            # Folded flat: thin steel line riding on along the chain
            thin = np.clip((0.068 - dist) * 32.0, 0.0, 1.0)
            paint_max(rgb, idx, c["steel"], thin * scale * 0.52)
        else:
            # Upright tin heart: lipstick-red body with crisp cream rim
            body = np.clip((0.160 - dist) * 24.0, 0.0, 1.0)
            rim = np.clip((0.036 - np.abs(dist - 0.172)) * 36.0, 0.0, 1.0)
            paint_max(rgb, idx, c["red"], body * scale * 1.08)
            paint_max(rgb, idx, c["cream"], rim * scale * 0.88)
        if p_hit > 0.04:
            flash = np.clip((0.16 - dist) * 20.0, 0.0, 1.0)
            paint_max(rgb, idx, c["cream"], flash * p_hit * 1.15)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    base_way = 0 if f.freeze else -1 if f.reverse else 1

    if f.discontinuity:
        st["down"][:] = 0.0
        st["ping"][:] = 0.0
        st.update(
            clock=0.0,
            chain=0.0,
            sight_x=0.0,
            shot_age=9.0,
            kick_age=9.0,
            bass=0.0,
            note_age=9.0,
            jackpot=0.0,
            fan_age=9.0,
            drop_beat=0,
        )

    alive = min(1.0, 0.20 + 3.2 * f.energy)
    k_chain = float(f.knob["chain"])
    k_sight = float(f.knob["sight"])
    rev_pad = -1 if f.pad["reverse"].active else 1

    st["clock"] += beats * base_way
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    st["shot_age"] += beats
    st["fan_age"] += beats
    st["note_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.12 if ear.rumble > st["bass"] else 0.35)))
    st["ping"] *= np.exp(-beats / 0.28)

    if h.note:
        st["note_age"] = 0.0
        st["note_y"] = -0.65 + 1.30 * h.pitch

    raging = s.storm > 0.50 and s.drops > 0
    if s.drop:
        st["jackpot"] = 1.0
        st["fan_age"] = 0.0
        st["drop_beat"] = ear.beats
        st["down"][:] = 0.0
        st["ping"][:] = 0.0

    if f.pad["fan"].pressed:
        st["fan_age"] = 0.0
        st["down"][:] = 0.0

    goal_jp = 1.0 if raging else 0.0
    st["jackpot"] += (goal_jp - st["jackpot"]) * (1.0 - np.exp(-beats / (0.35 if goal_jp > st["jackpot"] else 2.0)))
    fan_active = st["fan_age"] < 2.8
    pierced = (st["jackpot"] > 0.45) or (fan_active and st["fan_age"] > 1.0)

    togo = s.togo
    building = (not raging) and (togo < 8.5) and (s.since > 10.0)
    hold_env = float(np.clip((togo - 0.5) / 7.5, 0.24, 1.0)) if building else 1.0

    chain_dir = (-1 if pierced else 1) * base_way * rev_pad
    speed = (0.11 if not pierced else 0.16) * (0.6 + 0.4 * s.drive) * k_chain
    st["chain"] = (st["chain"] + beats * speed * chain_dir) % 1.0

    raw = (np.arange(N_HEARTS, dtype=np.float32) / N_HEARTS + st["chain"]) % 1.0
    centres = -1.15 + 2.30 * raw
    wrapped = (raw < 0.05) if chain_dir > 0 else (raw > 0.95)
    st["down"][wrapped] = 0.0

    if fan_active and st["fan_age"] < 1.8:
        sweep = float(np.clip(st["fan_age"] / 1.5, 0.0, 1.0))
        st["sight_x"] = -0.95 + 1.90 * sweep
        for k in range(N_HEARTS):
            if abs(centres[k] - st["sight_x"]) < 0.16:
                st["ping"][k] = 0.95
    elif building:
        st["sight_x"] += (0.0 - st["sight_x"]) * (1.0 - np.exp(-beats / 0.5))
    else:
        st["sight_x"] = 0.78 * np.sin(st["clock"] * 0.28)

    if ear.snap and (s.drive > 0.25 or pierced):
        st["shot_age"] = 0.0
        st["shot_x"] = st["sight_x"]
        dists = np.abs(centres - st["sight_x"])
        if not pierced:
            dists = dists + 2.5 * st["down"]
            if np.all(st["down"] > 0.5):
                st["down"][:] = 0.0
        target = int(np.argmin(dists))
        st["ping"][target] = 1.0
        if not pierced:
            st["down"][target] = 1.0

    x, y, z = st["x"], st["y"], st["z"]
    kick_env = float(np.exp(-st["kick_age"] / 0.42))
    shot_env = float(np.exp(-st["shot_age"] / 0.34))
    bass = float(st["bass"])
    go = float(s.drive)
    act = ((ear.beats - st["drop_beat"]) // 16 + max(0, s.drops - 1)) % 4
    second = s.drops >= 2

    # =========================================================================
    # 1. PRE-DROP GALLERY (trundling tin hearts + squeaky chain + brass sight)
    # =========================================================================
    if not pierced:
        # Squeaky chain links along top-front, top-back, and upper side rails
        for idx, depth_w in ((st["top_front"], 0.95), (st["top_back"], 0.80)):
            links = (((x[idx] * 4.5 - st["chain"] * N_HEARTS * 2.0) % 1.0) < 0.28).astype(np.float32)
            paint(rgb, idx, c["steel"], links * 0.42 * alive * hold_env * depth_w)

        scale_h = alive * (0.72 + 0.32 * kick_env * go) * (0.50 + 0.50 * hold_env)
        draw_heart_row(rgb, st["top_front"], x, centres, st["down"], st["ping"], False, scale_h, c)
        back_centres = -1.15 + 2.30 * ((raw + 0.10) % 1.0)
        draw_heart_row(rgb, st["top_back"], x, back_centres, st["down"], st["ping"], False, scale_h * 0.88, c)

        # Shooting counter & brass sight along bottom-front rail
        i_bf = st["bot_front"]
        sx = st["sight_x"]
        # Dim red carnival booth trim along bottom counter edges, leaving dark channel for sight
        booth = (np.abs(x[i_bf] - sx) > 0.38).astype(np.float32)
        paint(rgb, i_bf, c["red"], booth * (0.24 + 0.35 * bass * go) * alive * hold_env)
        bead = np.clip((0.18 * k_sight - np.abs(x[i_bf] - sx)) * 22.0, 0.0, 1.0)
        wings = np.clip((0.065 * k_sight - np.abs(np.abs(x[i_bf] - sx) - 0.28 * k_sight)) * 26.0, 0.0, 1.0)
        paint_max(rgb, i_bf, c["brass"], (bead + 0.72 * wings) * (0.85 + 0.30 * kick_env) * alive)

        # Front posts: brass rangefinder ticks + lipstick-red booth columns
        i_fp = st["front_posts"]
        if go > 0.28 and not building:
            # Kick launches a bold brass elevation bracket up both front posts
            tick_y = -0.85 + 1.70 * min(1.0, st["kick_age"] * 1.45)
            tick = np.clip((0.24 - np.abs(y[i_fp] - tick_y)) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_fp, c["brass"], tick * (0.55 + 0.55 * kick_env) * go * alive * hold_env)
            # Lower & upper booth brackets in lipstick red pulsing with bass
            booth_p = ((y[i_fp] < -0.25) | (y[i_fp] > 0.60)).astype(np.float32)
            paint(rgb, i_fp, c["red"], booth_p * (0.35 + 0.50 * bass) * go * alive * hold_env * 0.85)
            # Side bottom rails: warm red disco bass chase
            i_sb = st["side_bot"]
            mark = (((z[i_sb] * 1.8 + st["clock"] * 0.45) % 1.0) < 0.40).astype(np.float32)
            paint(rgb, i_sb, c["red"], mark * (0.35 + 0.55 * bass) * go * alive * hold_env * 0.82)
            # Back posts subtle booth pillars
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["steel"], (np.abs(y[i_bp]) < 0.42).astype(np.float32) * (0.28 + 0.35 * bass) * go * alive * hold_env)
        else:
            # Intro / build: crisp brass rangefinder brackets at mid-height and bottom corners
            mid_mark = np.clip((0.22 - np.abs(y[i_fp])) * 12.0, 0.0, 1.0)
            paint(rgb, i_fp, c["brass"], mid_mark * (0.48 + 0.35 * kick_env) * alive * hold_env)
            paint(rgb, st["bot_corners"], c["red"], 0.38 * alive * hold_env)

    # =========================================================================
    # 2. THE JACKPOT (pierced hearts pouring peach light + reversed chain + 4 scenes)
    # =========================================================================
    else:
        fresh = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0
        jp_boost = (1.14 if second else 1.0) * (1.0 + 0.22 * fresh)
        jp_s = alive * jp_boost

        if act == 0 or s.since < 6.0:
            # Scene 0: Reversed jackpot gallery — pierced red/peach hearts on top-front, top-back,
            # bold pierced heart stacks on all front posts, warm peach light pouring down, brass marquee floor!
            draw_heart_row(rgb, st["top_front"], x, centres, st["down"], st["ping"], True, jp_s * (0.88 + 0.28 * kick_env), c)
            back_centres = -1.15 + 2.30 * ((raw + 0.10) % 1.0)
            draw_heart_row(rgb, st["top_back"], x, back_centres, st["down"], st["ping"], True, jp_s * 0.88, c)

            # Front posts: bold pierced heart blocks marching upward as chain reverses
            i_fp = st["front_posts"]
            u_fp = (y[i_fp] * 1.35 - st["chain"] * 2.8) % 1.0
            p_core = (np.abs(u_fp - 0.50) < 0.16).astype(np.float32)
            p_ring = ((np.abs(u_fp - 0.50) >= 0.16) & (np.abs(u_fp - 0.50) < 0.32)).astype(np.float32)
            paint_max(rgb, i_fp, c["peach"], p_core * (0.75 + 0.45 * kick_env) * jp_s)
            paint_max(rgb, i_fp, c["red"], p_ring * (0.68 + 0.42 * bass) * jp_s)

            # Bottom-front counter: warm brass fairground bulbs + gliding sight
            i_bf = st["bot_front"]
            bulbs = (((x[i_bf] * 2.6 + st["clock"] * 0.85) % 1.0) < 0.40).astype(np.float32)
            paint(rgb, i_bf, c["brass"], bulbs * (0.58 + 0.48 * kick_env) * jp_s)
            sx = st["sight_x"]
            bead = np.clip((0.20 * k_sight - np.abs(x[i_bf] - sx)) * 18.0, 0.0, 1.0)
            paint_max(rgb, i_bf, c["cream"], bead * jp_s * 1.15)

            # Back posts & side bottom rails: deep lipstick-red gallery frame + peach pours
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["red"], (np.abs(y[i_bp]) < 0.72).astype(np.float32) * (0.48 + 0.52 * bass) * jp_s * 0.85)
            i_sb = st["side_bot"]
            s_ch = (((z[i_sb] * 2.2 - st["clock"] * 0.9) % 1.0) < 0.38).astype(np.float32)
            paint(rgb, i_sb, c["peach"], s_ch * (0.45 + 0.50 * bass) * jp_s * 0.80)

        elif act == 1:
            # Scene 1: Double-deck counter-marching galleries!
            draw_heart_row(rgb, st["top_front"], x, centres, st["down"], st["ping"], True, jp_s * (0.88 + 0.28 * kick_env), c)
            opp_raw = (np.arange(N_HEARTS, dtype=np.float32) / N_HEARTS - st["chain"]) % 1.0
            opp_centres = -1.15 + 2.30 * opp_raw
            draw_heart_row(rgb, st["bot_front"], x, opp_centres, st["down"], st["ping"], True, jp_s * (0.85 + 0.32 * bass), c)

            # Front posts: wide brass-and-peach kick bars climbing on every kick
            i_fp = st["front_posts"]
            bar_y = -0.90 + 1.80 * min(1.0, st["kick_age"] * 1.45)
            bar = np.clip((0.32 - np.abs(y[i_fp] - bar_y)) * 10.0, 0.0, 1.0)
            paint_max(rgb, i_fp, c["brass"], bar * (0.72 + 0.45 * kick_env) * jp_s)
            paint(rgb, i_fp, c["red"], (np.abs(y[i_fp]) > 0.58).astype(np.float32) * (0.45 + 0.45 * bass) * jp_s * 0.82)

            # Back posts & side top rails: pierced peach bands pulsing on offbeat hats & bass
            offbeat = float(np.clip(1.0 - abs((st["clock"] % 1.0) - 0.5) * 4.5, 0.0, 1.0)) * max(0.40, ear.air)
            paint_max(rgb, st["top_corners"], c["cream"], offbeat * 0.95 * jp_s)
            i_bp = st["back_posts"]
            paint(rgb, i_bp, c["peach"], (np.abs(y[i_bp]) < 0.62).astype(np.float32) * (0.45 + 0.50 * bass) * jp_s * 0.82)
            i_st = st["side_top"]
            paint(rgb, i_st, c["red"], (((z[i_st] * 2.0 + st["clock"] * 0.8) % 1.0) < 0.40).astype(np.float32) * (0.45 + 0.45 * kick_env) * jp_s * 0.82)

        elif act == 2:
            # Scene 2: Giant spinning bullseye target wheel facing the crowd (3D donuts slicing the front!)
            # Cube edges are at radius 1.3..1.84m from origin, so r=1.45m and r=1.18m cut boldly across the front face!
            yaw = 0.38 * np.sin(st["clock"] * 0.35)
            pitch = np.pi * 0.5 + 0.32 * np.cos(st["clock"] * 0.28)
            q = turned(st["xyz"], yaw, pitch, st["clock"] * 0.38)
            r_out = 1.48 + 0.14 * kick_env
            r_in = 1.12 + 0.10 * bass
            ring_outer = inside(donut(q, r_out, 0.30), 0.03)
            ring_inner = inside(donut(q, r_in, 0.24), 0.03)
            front_w = np.where(z > -0.15, 1.0, 0.62).astype(np.float32)
            j1 = np.flatnonzero(ring_outer > 0.02)
            if j1.size:
                rgb[j1] = np.maximum(rgb[j1], (ring_outer[j1] * front_w[j1] * (0.72 + 0.40 * kick_env) * jp_s)[:, None] * c["red"])
            j2 = np.flatnonzero(ring_inner > 0.02)
            if j2.size:
                rgb[j2] = np.maximum(rgb[j2], (ring_inner[j2] * front_w[j2] * (0.78 + 0.38 * bass) * jp_s)[:, None] * c["peach"])
            # Rotating brass sight notches orbiting top-front, bottom-front, and front posts
            ang = st["clock"] * 0.72
            sx = 0.82 * np.cos(ang)
            sy = 0.75 * np.sin(ang)
            paint_max(rgb, st["top_front"], c["brass"], np.clip((0.24 * k_sight - np.abs(x[st["top_front"]] - sx)) * 16.0, 0.0, 1.0) * jp_s)
            paint_max(rgb, st["bot_front"], c["cream"], np.clip((0.24 * k_sight - np.abs(x[st["bot_front"]] + sx)) * 16.0, 0.0, 1.0) * jp_s)
            paint_max(rgb, st["front_posts"], c["brass"], np.clip((0.22 * k_sight - np.abs(y[st["front_posts"]] - sy * np.sign(x[st["front_posts"]]))) * 14.0, 0.0, 1.0) * jp_s)

        else:
            # Scene 3: Prize lights & rapid twin-sight fanning volley!
            draw_heart_row(rgb, st["top_front"], x, centres, st["down"], st["ping"], True, jp_s * (0.88 + 0.28 * kick_env), c)
            sweep_p = (st["clock"] % 4.0) / 4.0
            sx = 0.95 * sweep_p
            for idx, col_b in ((st["bot_front"], c["brass"]), (st["bot_back"], c["peach"])):
                twin = np.clip((0.22 * k_sight - np.abs(np.abs(x[idx]) - sx)) * 18.0, 0.0, 1.0)
                paint_max(rgb, idx, col_b, twin * (0.80 + 0.35 * kick_env) * jp_s)
            i_fp = st["front_posts"]
            notch = (np.abs(y[i_fp]) > 0.14).astype(np.float32)
            paint(rgb, i_fp, c["peach"], notch * (0.50 + 0.55 * kick_env) * jp_s * 0.92)
            paint_max(rgb, i_fp, c["red"], (np.abs(y[i_fp]) > 0.60).astype(np.float32) * (0.55 + 0.45 * bass) * jp_s)
            i_sr = st["side_rails"]
            bulbs = (((z[i_sr] * 2.4 - st["clock"] * 1.1) % 1.0) < 0.34).astype(np.float32)
            paint(rgb, i_sr, c["cream"], bulbs * (0.45 + 0.50 * kick_env) * jp_s * 0.82)

        # Rapid fanning tracer during first 1.6 beats of drop (or fan pad)
        if fan_active and st["fan_age"] < 1.8:
            i_tf = st["top_front"]
            tracer = np.clip((0.26 * k_sight - np.abs(x[i_tf] - st["sight_x"])) * 14.0, 0.0, 1.0)
            paint_max(rgb, i_tf, c["cream"], tracer * 1.20 * alive)
            i_bf = st["bot_front"]
            paint_max(rgb, i_bf, c["brass"], np.clip((0.24 * k_sight - np.abs(x[i_bf] - st["sight_x"])) * 16.0, 0.0, 1.0) * 1.15 * alive)

    # =========================================================================
    # 3. CLAP SHOT TRACER (jumps from front sight up front posts to aimed heart)
    # =========================================================================
    if shot_env > 0.05:
        i_fp = st["front_posts"]
        side_sel = np.ones(len(i_fp), np.float32) if second and pierced else ((x[i_fp] * (1.0 if st["shot_x"] >= 0 else -1.0)) > 0).astype(np.float32)
        shot_y = -0.95 + 1.95 * min(1.0, st["shot_age"] * 3.8)
        bolt = np.clip((0.30 * k_sight - np.abs(y[i_fp] - shot_y)) * 12.0, 0.0, 1.0) * side_sel
        paint_max(rgb, i_fp, c["cream"], bolt * shot_env * alive * 1.18)

    rgb *= s.light

    # =========================================================================
    # 4. THE HERO (Danielle Moore's disco vocal) — glowing brass/peach crosshair
    # =========================================================================
    note_env = float(max(h.level * (1.0 if h.on else 0.28), np.exp(-st["note_age"] / 0.48) * (st["note_age"] < 2.0)))
    if note_env > 0.06:
        hero_amp = note_env * alive * s.hero_light * (0.80 + 0.30 * st["jackpot"])
        i_fp = st["front_posts"]
        hair = np.clip((0.18 - np.abs(y[i_fp] - st["note_y"])) * 16.0, 0.0, 1.0)
        rgb[i_fp] *= (1.0 - 0.55 * hair * min(1.0, hero_amp))[:, None]
        paint_max(rgb, i_fp, c["peach"] if pierced else c["cream"], hair * hero_amp * 1.15)
        i_tf = st["top_front"]
        spot = np.clip((0.22 - np.abs(x[i_tf] - st["sight_x"])) * 16.0, 0.0, 1.0)
        paint_max(rgb, i_tf, c["cream"], spot * hero_amp * 0.95)
