"""Hide and seek in a dark tenement: a seeker's soft amber lantern stands against the
front-left post counting, climbing one tick up the edge every two beats, while three
cobalt-blue dots scurry across the front frame, squeeze behind corner braces, and hold
still. As the chorus approaches, the count ends and the amber lantern narrows to search
room by room while the three hiders freeze in the dark.

The drop finds all three at once: gold and cobalt discovery bursts flare from the
corners and the tables turn—the three blue dots grow blazing tails and chase the amber
seeker around the tenement frame. Boom-bap kicks surge along the lower hallway, snares
snap the upper corner braces, and Lauryn Hill's vocal flares the pursuit."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ready or Not", "artist": "Fugees", "bpm": 178.27, "seconds": 241}
SWATCHES = {
    "amber": "#ff9e18",  # seeker's warm amber square / lantern
    "gold": "#ffe488",   # bright discovery / vocal core
    "hider": "#1864ff",  # cobalt-blue hiding & chasing dots
    "spark": "#8cd4ff",  # ice-blue glint when scurrying or chasing
    "brick": "#6b2a08",  # warm tenement corridor sill glow
}
KNOBS = {"pace": Knob(1.0, 0.3, 1.8), "beam": Knob(1.0, 0.4, 1.6)}
PADS = {"found": Pad("fire", "gold"), "hide": Pad("hold", "hider")}


def place_max(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * a)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    xyz = cube.xyz.astype(np.float32)
    front_mask = p[:, 2] > 0.35
    front_w = np.where(front_mask, 1.0, np.where(p[:, 2] > -0.35, 0.55, 0.30)).astype(np.float32)

    # Front-left post for the seeker's counting wall (x < 0, z > 0)
    count_post = np.flatnonzero(at.post & (p[:, 0] < -0.5) & front_mask)
    count_y = ((p[count_post, 1] + 1.0) * 0.5).astype(np.float32)  # 0 at floor .. 1 at ceiling
    front_posts = np.flatnonzero(at.post & front_mask)
    front_rails = np.flatnonzero(cube.rails & front_mask)
    front_bot = np.flatnonzero(cube.rails & (p[:, 1] < -0.75) & front_mask)
    front_top = np.flatnonzero(cube.rails & (p[:, 1] > 0.75) & front_mask)
    front_all = np.flatnonzero(front_mask)

    # Identify corner indices: front 4 corners have z > 0
    cxyz = cube.corner_xyz.astype(np.float32)
    # Order front corners clockwise around front face: BL, TL, TR, BR
    c_bl = int(np.argmin(np.linalg.norm(cxyz - np.array([-1.3, -1.3, 1.3], np.float32), axis=1)))
    c_tl = int(np.argmin(np.linalg.norm(cxyz - np.array([-1.3, 1.3, 1.3], np.float32), axis=1)))
    c_tr = int(np.argmin(np.linalg.norm(cxyz - np.array([1.3, 1.3, 1.3], np.float32), axis=1)))
    c_br = int(np.argmin(np.linalg.norm(cxyz - np.array([1.3, -1.3, 1.3], np.float32), axis=1)))
    front_loop = (c_bl, c_tl, c_tr, c_br)

    # Back 4 corners for Act 2 depth weaving
    c_bbl = int(np.argmin(np.linalg.norm(cxyz - np.array([-1.3, -1.3, -1.3], np.float32), axis=1)))
    c_btl = int(np.argmin(np.linalg.norm(cxyz - np.array([-1.3, 1.3, -1.3], np.float32), axis=1)))
    c_btr = int(np.argmin(np.linalg.norm(cxyz - np.array([1.3, 1.3, -1.3], np.float32), axis=1)))
    c_bbr = int(np.argmin(np.linalg.norm(cxyz - np.array([1.3, -1.3, -1.3], np.float32), axis=1)))
    # 8-edge tour covering front heavily and dipping back briefly
    tour = (
        (c_bl, c_tl), (c_tl, c_tr), (c_tr, c_br), (c_br, c_bl),
        (c_bl, c_tl), (c_tl, c_btl), (c_btl, c_btr), (c_btr, c_tr),
        (c_tr, c_br), (c_br, c_bl),
    )

    # Precompute routes for front loop edges & all 8-edge tour segments
    front_routes = [cube.route(front_loop[i], front_loop[(i + 1) % 4]) for i in range(4)]
    tour_routes = [cube.route(a, b) for a, b in tour]

    # Distances from each front corner for fast corner-brace hiding & discovery bursts
    fc_dists = [np.linalg.norm(xyz - cxyz[ci], axis=1).astype(np.float32) for ci in front_loop]
    fc_braces = [np.flatnonzero(cube.corners & (d < 0.55)) for d in fc_dists]
    fc_diags = [np.flatnonzero(cube.diagonals & (d < 0.55)) for d in fc_dists]

    # Precomputed distances from front-face points for seeker's amber square beam
    f_xyz = xyz[front_all]

    # Sparse tenement windowsill ticks along side & back rails and rear posts for 3D building depth
    side_rails = np.flatnonzero(cube.rails & ~front_mask)
    side_sills = (np.sin(p[side_rails, 2] * 8.0 + p[side_rails, 0] * 6.5) > 0.05).astype(np.float32)
    side_fw = front_w[side_rails]
    back_posts = np.flatnonzero(at.post & ~front_mask)
    back_wins = (np.sin(p[back_posts, 1] * 10.5) > 0.10).astype(np.float32)
    back_top = np.flatnonzero(cube.rails & (p[:, 1] > 0.75) & ~front_mask)

    return {
        "hero": Hero("voice", 320, 1250),
        "score": Score(),
        "p": p,
        "xyz": xyz,
        "f_xyz": f_xyz,
        "front_all": front_all,
        "front_w": front_w,
        "count_post": count_post,
        "count_y": count_y,
        "front_posts": front_posts,
        "front_rails": front_rails,
        "front_bot": front_bot,
        "front_top": front_top,
        "front_loop": front_loop,
        "front_routes": front_routes,
        "tour_routes": tour_routes,
        "cxyz": cxyz,
        "fc_dists": fc_dists,
        "fc_braces": fc_braces,
        "fc_diags": fc_diags,
        "side_rails": side_rails,
        "side_sills": side_sills,
        "side_fw": side_fw,
        "back_posts": back_posts,
        "back_wins": back_wins,
        "back_top": back_top,
        "clock": 0.0,
        "ticks": 0,
        "seeker_pos": 0.0,  # 0..4 around front loop (0=BL, 1=TL, 2=TR, 3=BR)
        "chase_dir": 1.0,
        "hider_u": np.array([1.35, 2.55, 3.65], np.float64),  # positions on front loop (0..4)
        "hider_goal": np.array([1.0, 2.0, 3.0], np.float64),  # corner braces (TL, TR, BR)
        "hider_scurry": np.zeros(3, np.float64),
        "found_t": 9.0,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_pair": 0,
        "voice_hit": 0.0,
        "bass": 0.0,
        "pad_cd": 9.0,
    }


def draw_on_loop(rgb, routes, pos, tail, tone, amp, head_tone=None):
    """Draw a moving dot + trailing streak along the 4-edge front perimeter loop (pos in 0..4)."""
    n = len(routes)
    p0 = pos % n
    # Cover current edge and previous edge if tail wraps past corner
    for back in (0, 1):
        seg = (int(np.floor(p0)) - back) % n
        local_head = (p0 - np.floor(p0)) + back
        led, prog = routes[seg]
        gap = local_head - prog
        # Tail behind head (0 <= gap <= tail) and tight nose ahead (-0.06 <= gap < 0)
        in_tail = (gap >= -0.06) & (gap <= tail)
        if not np.any(in_tail):
            continue
        sel = np.flatnonzero(in_tail)
        g = gap[sel]
        shape = np.where(g < 0, 1.0 + g / 0.06, np.clip(1.0 - g / max(tail, 0.08), 0.0, 1.0) ** 0.75)
        val = (shape * amp).astype(np.float32)
        idx = led[sel]
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * val)
        if head_tone is not None:
            nose = np.flatnonzero(np.abs(g) < 0.09)
            if nose.size:
                nv = ((1.0 - np.abs(g[nose]) / 0.09) * amp).astype(np.float32)
                nidx = idx[nose]
                for k in range(3):
                    rgb[nidx, k] = np.maximum(rgb[nidx, k], head_tone[k] * nv)


def ring_paint(rgb, dist, radius, half, tone, amp, weight=None):
    sel = np.flatnonzero(np.abs(dist - radius) < half)
    if sel.size:
        val = (1.0 - np.abs(dist[sel] - radius) / half) * amp
        if weight is not None:
            val = val * weight[sel]
        for k in range(3):
            rgb[sel, k] = np.maximum(rgb[sel, k], tone[k] * val)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, ticks=0, seeker_pos=0.0, chase_dir=1.0,
            found_t=9.0, kick_t=9.0, snap_t=9.0, voice_hit=0.0, bass=0.0, pad_cd=9.0,
        )
        st["hider_u"][:] = (1.35, 2.55, 3.65)
        st["hider_goal"][:] = (1.0, 2.0, 3.0)
        st["hider_scurry"][:] = 0.0

    alive = min(1.0, 3.8 * f.energy)
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    pace_k = f.knob["pace"]
    beam_k = f.knob["beam"]
    hide_held = f.pad["hide"].held

    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    if f.pad["found"].pressed and st["pad_cd"] > 0.40:
        st["found_t"] = 0.0
        st["chase_dir"] = -st["chase_dir"]
        st["pad_cd"] = 0.0

    if s.drop:
        st["found_t"] = 0.0
        st["chase_dir"] = 1.0 if s.drops % 2 else -1.0
        st["kick_t"] = 0.0

    st["found_t"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_pair"] = 1 - st["snap_pair"]
    else:
        st["snap_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.16)))
    if h.note:
        st["voice_hit"] = 1.0
    st["voice_hit"] *= np.exp(-beats / 0.85)

    # Use phrase chorus / score storm to distinguish Hide&Seek (verse) vs Found&Chased (chorus!)
    song = f.track if f.track and f.track.phrase else None
    in_chorus = bool(song and song.phrase.kind == "chorus")
    raging = (s.storm > 0.5 and s.drops > 0) or in_chorus
    if hide_held:
        raging = False
    second = s.drops >= 2
    act = s.scene % 4 if raging else -1
    drive = max(s.drive, 0.90 if raging else 0.0)

    # Pre-drop tension ("Ready or not, here I come...": searching in the dark, hiders frozen still!)
    # Crucial for >10% drop contrast on Ready or Not where verses are nearly as loud as chorus
    tense = 0.0
    if not raging:
        if s.togo < 16:
            tense = float(np.clip(1.0 - s.togo / 16.0, 0.0, 1.0))
        elif ear.lift > 0.15:
            tense = float(np.clip((ear.lift - 0.15) / 0.85, 0.0, 1.0))
    if hide_held:
        tense = 1.0
    # Dim world strongly in the final 10 beats before the drop so "FOUND ALL THREE!" bursts wide open
    build_hold = 1.0 - 0.72 * (tense ** 1.15)

    # --- 1. TENEMENT ATMOSPHERE (warm hallway sills & rear apartment windows, brighter in chorus) ---
    sill_lvl = (0.34 + 0.42 * st["bass"]) * alive * build_hold * (1.20 if raging else 0.72)
    place_max(rgb, c["brick"], st["side_sills"] * sill_lvl * st["side_fw"], st["side_rails"])
    win_lvl = (0.28 + 0.40 * st["bass"] + 0.22 * ear.thump) * alive * build_hold * (1.05 if raging else 0.58)
    place_max(rgb, c["brick"], st["back_wins"] * win_lvl * 0.55, st["back_posts"])

    if not raging:
        # =========================================================================
        # HIDE AND SEEK: Seeker counts at front-left post, then searches room by room
        # =========================================================================
        searching = tense > 0.20 or (s.opened > 24 and (ear.beats // 32) % 2 == 1)

        if not searching:
            # COUNTING: soft amber square stands against front-left post, ticking up 1 notch every 2 beats
            step = (ear.beats // 2) % 8
            tick_h = (step + 1) / 8.0
            cy = st["count_y"]
            # Warm amber counting ticks up the front-left post
            notches = (np.sin(cy * 8.0 * np.pi) > -0.15).astype(np.float32)
            counted = (cy <= tick_h + 0.02).astype(np.float32) * notches
            place_max(rgb, c["amber"], counted * (0.62 + 0.25 * ear.thump) * alive * build_hold, st["count_post"])
            # Bright leading tick notch on each count beat
            tip = np.clip(1.0 - np.abs(cy - tick_h) / 0.10, 0.0, 1.0)
            place_max(rgb, c["gold"], tip * (0.85 + 0.30 * st["voice_hit"]) * alive, st["count_post"])
            # Seeker's soft amber square anchored at bottom-left front corner (facing the wall)
            d_bl = st["fc_dists"][0]
            sq_r = (0.48 + 0.10 * st["voice_hit"]) * beam_k
            sel = np.flatnonzero(d_bl < sq_r)
            if sel.size:
                sq_val = (np.clip(1.0 - d_bl[sel] / sq_r, 0.0, 1.0) ** 0.55) * (0.72 + 0.25 * h.level) * alive * build_hold
                for k in range(3):
                    rgb[sel, k] = np.maximum(rgb[sel, k], c["amber"][k] * sq_val)
            st["seeker_pos"] = 0.0
        else:
            # SEARCHING ROOM BY ROOM: seeker's amber lantern steps along the front perimeter
            search_speed = (0.14 if tense > 0.5 else 0.22) * pace_k
            st["seeker_pos"] = (st["seeker_pos"] + beats * search_speed * way) % 4.0
            # Narrow its lantern during tense pre-drop stalk so drop opens much wider
            lantern_len = (0.34 if tense > 0.5 else 0.50) * beam_k
            lantern_amp = (0.72 if tense > 0.5 else 0.90) * alive
            draw_on_loop(rgb, st["front_routes"], st["seeker_pos"], lantern_len, c["amber"], lantern_amp, c["gold"])

        # THREE BLUE DOTS: scurry along edges on kicks/notes, then squeeze into corner braces & hold still!
        for j in range(3):
            if tense > 0.35 or hide_held:
                # Frozen tight behind the three corners (TL=1, TR=2, BR=3)
                st["hider_goal"][j] = float(j + 1)
                st["hider_scurry"][j] *= np.exp(-beats / 0.4)
            elif (ear.kick or h.note) and ((ear.beats + j * 2) % 3 == 0):
                # Scurry to a new hiding spot along the front frame!
                target = (1.0 + ((ear.beats // 3 + j) % 3)) + (0.0 if searching else 0.36 * np.sin(ear.beats + j * 2.1))
                st["hider_goal"][j] = target % 4.0
                st["hider_scurry"][j] = 1.0
            else:
                st["hider_scurry"][j] *= np.exp(-beats / 1.8)

            # Shortest wraparound step toward goal
            diff = (st["hider_goal"][j] - st["hider_u"][j] + 2.0) % 4.0 - 2.0
            st["hider_u"][j] = (st["hider_u"][j] + diff * (1.0 - np.exp(-beats * 1.4 * pace_k))) % 4.0
            moving = abs(diff) > 0.05 or st["hider_scurry"][j] > 0.20

            if moving and tense < 0.65:
                # Scurrying dot with cobalt-and-ice-blue streak
                draw_on_loop(
                    rgb, st["front_routes"], st["hider_u"][j], 0.30 * beam_k,
                    c["hider"], (0.85 + 0.25 * st["voice_hit"]) * alive * build_hold, c["spark"],
                )
            else:
                # Squeezed inside a corner brace, holding still with a subtle breath
                ci = (j + 1) % 4
                brace = st["fc_diags"][ci]
                breath = 0.48 + 0.30 * np.sin(st["clock"] * 0.5 + j * 2.1)
                dim = (0.52 if tense > 0.5 else 0.90) * alive
                place_max(rgb, c["hider"], np.full(brace.size, breath * dim, np.float32), brace)

        # Warm boom-bap floor & snare presence during active verses (held down right before drop)
        if drive > 0.18 and tense < 0.55:
            v_vis = drive * alive * build_hold * 0.78
            if st["kick_t"] < 0.95:
                kf = float(1.0 - st["kick_t"] / 0.95)
                fb_x = st["p"][st["front_bot"], 0]
                k_bar = np.clip(1.0 - np.abs(fb_x) / (0.45 + 0.65 * st["kick_t"]), 0.0, 1.0)
                place_max(rgb, c["amber"], k_bar * kf * 0.80 * v_vis, st["front_bot"])
            if st["snap_t"] < 0.60:
                sf = float(1.0 - st["snap_t"] / 0.60)
                ci = 1 if st["snap_pair"] == 0 else 2
                brace = st["fc_braces"][ci]
                place_max(rgb, c["amber"], np.full(brace.size, sf * 0.78 * v_vis, np.float32), brace)

    else:
        # =========================================================================
        # CHORUS / DROP: FOUND ALL THREE — NOW THEY ARE CHASING THE SEEKER!
        # =========================================================================
        chase_speed = (0.42 if not second else 0.56) * pace_k * (1.0 + 0.55 * ear.thump)
        d_sign = st["chase_dir"] * way
        if act == 2:
            # Act 2: weave across the full 10-segment front+depth tour
            st["seeker_pos"] = (st["seeker_pos"] + beats * chase_speed * 1.2 * d_sign) % 10.0
            # Golden-amber seeker fleeing fast
            draw_on_loop(rgb, st["tour_routes"], st["seeker_pos"], 0.62 * beam_k, c["amber"], 1.15 * alive, c["gold"])
            # Three huge cobalt chasers closing in from behind
            for j, lag in enumerate((0.95, 2.25, 3.85)):
                ch_pos = (st["seeker_pos"] - lag * st["chase_dir"]) % 10.0
                tail = (0.72 + 0.22 * h.level) * beam_k
                draw_on_loop(rgb, st["tour_routes"], ch_pos, tail, c["hider"], 1.10 * alive, c["spark"])
        elif act == 1:
            # Act 1: Pincer ambush — seeker darts back & forth on front face while 3 blue chasers close in
            st["seeker_pos"] = (st["seeker_pos"] + beats * chase_speed * 0.85 * d_sign) % 4.0
            draw_on_loop(rgb, st["front_routes"], st["seeker_pos"], 0.55 * beam_k, c["amber"], 1.15 * alive, c["gold"])
            # Two blue chasers run OPPOSITE direction to pincer the seeker, third chases from behind
            for j, (mul, off) in enumerate(((1.0, 0.75), (-1.0, 1.85), (-1.0, 3.05))):
                ch_pos = (mul * st["seeker_pos"] + off) % 4.0
                tail = (0.78 + 0.24 * ear.rumble) * beam_k
                draw_on_loop(rgb, st["front_routes"], ch_pos, tail, c["hider"], 1.12 * alive, c["spark"])
        else:
            # Act 0 & Act 3: Relentless high-energy perimeter chase around the front tenement face!
            if second and act == 3 and ear.beat and (ear.beats % 16 == 0):
                st["chase_dir"] = -st["chase_dir"]
                st["found_t"] = 0.25  # mini tag-burst when direction flips!
            st["seeker_pos"] = (st["seeker_pos"] + beats * chase_speed * d_sign) % 4.0
            draw_on_loop(rgb, st["front_routes"], st["seeker_pos"], 0.60 * beam_k, c["amber"], 1.18 * alive, c["gold"])
            # Three blazing cobalt-blue chasers with long streaks hunting the amber seeker
            for j, lag in enumerate((0.68, 1.55, 2.55)):
                # Lunge closer on kicks & vocals!
                lunge = 0.20 * ear.thump + 0.18 * st["voice_hit"]
                ch_pos = (st["seeker_pos"] - (lag - lunge) * st["chase_dir"]) % 4.0
                tail = (0.78 + 0.25 * h.level) * beam_k
                draw_on_loop(rgb, st["front_routes"], ch_pos, tail, c["hider"], 1.12 * alive, c["spark"])

        # BIG CHORUS DRUMS: boom-bap kick shakes the tenement floor & posts, snare snaps upper corners!
        if st["kick_t"] < 1.05:
            kf = float(np.clip(1.0 - st["kick_t"] / 1.05, 0.0, 1.0) ** 1.1)
            # Warm amber hallway shockwave sweeping out along bottom front rail and up front posts
            reach = 0.15 + 1.45 * st["kick_t"]
            fb_x = np.abs(st["p"][st["front_bot"], 0])
            k_bot = np.clip(1.0 - np.abs(fb_x - reach * 0.75) / 0.34, 0.0, 1.0)
            place_max(rgb, c["amber"], k_bot * kf * 1.05 * alive, st["front_bot"])
            fp_y = st["p"][st["front_posts"], 1]
            k_post = np.clip(1.0 - np.abs(fp_y - (-1.0 + 2.2 * st["kick_t"])) / 0.28, 0.0, 1.0)
            place_max(rgb, c["gold"], k_post * kf * 0.85 * alive, st["front_posts"])

        if st["snap_t"] < 0.75:
            sf = float(np.clip(1.0 - st["snap_t"] / 0.75, 0.0, 1.0) ** 1.25)
            # Alternating top front corners + bright blue-white lintel flash across top front rail
            c_idx = (1, 2) if st["snap_pair"] == 0 else (0, 3)
            for ci in c_idx:
                brace = st["fc_braces"][ci]
                place_max(rgb, c["spark"], np.full(brace.size, sf * 1.0 * alive, np.float32), brace)
            ft_x = st["p"][st["front_top"], 0]
            lintel = np.clip(1.0 - np.abs(ft_x) / (0.35 + 0.85 * (1.0 - sf)), 0.0, 1.0)
            place_max(rgb, c["hider"], lintel * sf * 0.92 * alive, st["front_top"])

        # Bass warmth glowing along the tenement doorway posts & subtle rear roofline reflection
        if st["bass"] > 0.12:
            fp_y = st["p"][st["front_posts"], 1]
            door = np.clip(((-0.65 + 1.55 * st["bass"]) - fp_y) * 5.0, 0.0, 1.0)
            place_max(rgb, c["brick"], door * 0.72 * st["bass"] * alive, st["front_posts"])
            bt_x = st["p"][st["back_top"], 0]
            echo = np.clip(0.55 + 0.45 * np.sin(bt_x * 3.5 + st["clock"] * 0.9 * st["chase_dir"]), 0.0, 1.0)
            place_max(rgb, c["hider"], echo * 0.42 * st["bass"] * alive, st["back_top"])

    # --- 2. THE DROP DISCOVERY BURST: ALL THREE HIDERS FOUND AT ONCE! ---
    ft = st["found_t"]
    if ft < 3.8:
        f_fade = float(np.clip(1.0 - ft / 3.8, 0.0, 1.0) ** 0.65)
        r_ring = 0.12 + 0.95 * ft
        # Simultaneous radial rings exploding out of all 3 hiding corners (TL, TR, BR)
        for ci in (1, 2, 3):
            ring_paint(rgb, st["fc_dists"][ci], r_ring, 0.24, c["spark"], f_fade * 1.05 * alive, st["front_w"])
            if ft < 1.2:
                ring_paint(rgb, st["fc_dists"][ci], max(0.0, r_ring - 0.18), 0.18, c["gold"], f_fade * 1.10 * alive, st["front_w"])

    # Fade world before a drop
    rgb *= s.light

    # --- 3. THE HERO: LAURYN HILL'S VOCAL ("Ready or not, here I come...") ---
    # Lights a radiant gold/ice vocal beacon right on the front face that tracks the seeker & pitch
    if h.level > 0.12 or st["voice_hit"] > 0.15:
        v_amp = min(1.15, (0.55 * h.level + 0.75 * st["voice_hit"]) * s.hero_light * alive)
        # Vocal halo glides along the front top rail at h.pitch, illuminating the chase
        vx = (h.pitch - 0.5) * 1.8
        ft_x = st["p"][st["front_top"], 0]
        v_band = np.clip(1.0 - np.abs(ft_x - vx) / (0.28 + 0.24 * h.level), 0.0, 1.0)
        tone = c["gold"] if raging else c["amber"]
        place_max(rgb, tone, v_band * v_amp * (1.0 if raging else (0.55 + 0.45 * build_hold)), st["front_top"])
        if st["voice_hit"] > 0.25 and raging:
            # Bright vocal core spark on the front corners nearest to the seeker
            ci = int(round(st["seeker_pos"])) % 4
            brace = st["fc_diags"][ci]
            place_max(rgb, c["gold"], np.full(brace.size, st["voice_hit"] * 0.95 * s.hero_light * alive, np.float32), brace)
