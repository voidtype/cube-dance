"""A city drowned in smoke: a thick flat bank of ash-grey rises up all four posts and
engulfs the lower frame until only the tower tips show, each pulsing with a slow red
aircraft warning lamp. Beneath the smog, an enormous bio-mechanical mass prowls and
bulges the grey deck upward, leaking cold electric-cyan light from under the crest as
the neurofunk bass growls.

In the build the smoke rises high and darkens beneath the lone red tower lamps. At the
drop the leviathan punches straight up through the roof on the front face: the smoke
tears outward in bright silver-grey rings and rolls back shut. In the chorus, kicks
punch thick torn smoke rings across the frame, snares shear silver-and-red warning cuts
across the top rails and corners, and scenes shift from prowling waves to twin breaches."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Smokescreen", "artist": "Emperor", "bpm": 174.0, "seconds": 286}
SWATCHES = {
    "smoke": "#8294a6",   # thick industrial ash-grey smoke bank
    "mist": "#e2eef8",    # bright silver-white torn smoke rim / crest
    "lamp": "#ff1214",    # slow red aircraft warning lamp
    "beast": "#10dcff",   # cold electric-cyan leviathan beneath the smoke
    "core": "#c6f8ff",    # white-cyan breach edge
}
KNOBS = {"smoke": Knob(1.0, 0.3, 1.6), "beast": Knob(1.0, 0.3, 1.6)}
PADS = {"breach": Pad("fire", "beast"), "lamps": Pad("hold", "lamp")}


def place_max(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * a)


def ring_paint(rgb, dist, radius, half, tone, amp, weight=None):
    """Fast radial ring: only touches LEDs inside the thin shell."""
    sel = np.flatnonzero(np.abs(dist - radius) < half)
    if sel.size:
        val = (1.0 - np.abs(dist[sel] - radius) / half) * amp
        if weight is not None:
            val = val * weight[sel]
        for k in range(3):
            rgb[sel, k] = np.maximum(rgb[sel, k], tone[k] * val)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    front_w = np.where(p[:, 2] > 0.35, 1.0, np.where(p[:, 2] > -0.35, 0.65, 0.38)).astype(np.float32)

    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (p[:, 2] > 0.35))
    bot_rails = np.flatnonzero(cube.rails & (p[:, 1] < -0.75))
    front_top = np.flatnonzero(cube.rails & (p[:, 1] > 0.75) & (p[:, 2] > 0.35))
    front_bot = np.flatnonzero(cube.rails & (p[:, 1] < -0.75) & (p[:, 2] > 0.35))
    top_rails = np.flatnonzero(cube.rails & (p[:, 1] > 0.75))

    # Four tower tips (top corners), ordered front-right, front-left, back-right, back-left
    tip_corners = []
    for sx, sz in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        c_pos = np.array([sx, 1.0, sz], np.float32)
        d = np.linalg.norm(p - c_pos, axis=1).astype(np.float32)
        idx = np.flatnonzero(d < 0.38)
        tip_corners.append((idx, (np.clip(1.0 - d[idx] / 0.38, 0.0, 1.0) ** 0.65).astype(np.float32), 1.0 if sz > 0 else 0.58))

    # Distance from top-front breach origin & side breach points for torn smoke rings
    breach_d = (
        np.linalg.norm(p - np.array([0.0, 0.95, 1.0], np.float32), axis=1).astype(np.float32),
        np.linalg.norm(p - np.array([-0.95, 0.85, 1.0], np.float32), axis=1).astype(np.float32),
        np.linalg.norm(p - np.array([0.95, 0.85, 1.0], np.float32), axis=1).astype(np.float32),
    )

    return {
        "hero": Hero("bass", 45, 260),
        "score": Score(),
        "p": p,
        "front_w": front_w,
        "posts": posts,
        "front_posts": front_posts,
        "bot_rails": bot_rails,
        "front_top": front_top,
        "front_bot": front_bot,
        "top_rails": top_rails,
        "tip_corners": tip_corners,
        "breach_d": breach_d,
        "post_x": p[posts, 0],
        "post_y": p[posts, 1],
        "post_z": p[posts, 2],
        "post_fw": front_w[posts],
        "fpost_x": p[front_posts, 0],
        "fpost_y": p[front_posts, 1],
        "bot_x": p[bot_rails, 0],
        "bot_z": p[bot_rails, 2],
        "bot_fw": front_w[bot_rails],
        "ft_x": p[front_top, 0],
        "fb_x": p[front_bot, 0],
        "clock": 0.0,
        "bank": -0.45,
        "prowl": 0.0,
        "breach": 9.0,
        "breach_idx": 0,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_dir": 1,
        "bass_lvl": 0.0,
        "growl": 0.0,
        "pad_cd": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, bank=-0.45, prowl=0.0, breach=9.0, breach_idx=0,
            kick_t=9.0, snap_t=9.0, bass_lvl=0.0, growl=0.0, pad_cd=9.0,
        )

    alive = min(1.0, 3.8 * f.energy)
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    smoke_k = f.knob["smoke"]
    beast_k = f.knob["beast"]
    lamps_held = f.pad["lamps"].held

    if f.pad["breach"].pressed and st["pad_cd"] > 0.40:
        st["breach"] = 0.0
        st["breach_idx"] = (st["breach_idx"] + 1) % 3
        st["pad_cd"] = 0.0

    if s.drop:
        st["breach"] = 0.0
        st["breach_idx"] = 0
        st["kick_t"] = 0.0

    st["breach"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
    else:
        st["snap_t"] += beats

    st["bass_lvl"] += (ear.rumble - st["bass_lvl"]) * (1.0 - np.exp(-f.dt / (0.025 if ear.rumble > st["bass_lvl"] else 0.13)))
    if h.note:
        st["growl"] = 1.0
    st["growl"] *= np.exp(-beats / 0.78)

    raging = s.storm > 0.5 and s.drops > 0
    second = s.drops >= 2
    act = s.scene % 4 if raging else -1
    drive = max(s.drive, 0.95 if raging else 0.0)

    # Hold the build down in the final bars so the drop punches open much brighter
    build = 0.0
    if not raging:
        if s.togo < 14:
            build = np.clip(1.0 - s.togo / 14.0, 0.0, 1.0)
        elif ear.lift > 0.05:
            build = np.clip(ear.lift, 0.0, 1.0)
    build_hold = 1.0 - 0.72 * (build ** 1.4)

    # --- Height of the rising flat smoke bank ---
    if lamps_held:
        want_bank = -0.30
    elif raging:
        if act == 2:
            want_bank = -0.05 + 0.72 * (0.5 - 0.5 * np.cos(st["clock"] * np.pi / 2.0))
        else:
            want_bank = 0.34 + 0.24 * np.sin(st["clock"] * 0.25) - 0.18 * ear.thump
    else:
        climb = min(1.0, 0.30 + s.opened / 50.0) if s.calm < 4 else 0.52
        want_bank = -0.35 + 0.98 * max(climb, build)

    want_bank = float(np.clip(want_bank * (0.55 + 0.45 * smoke_k), -0.75, 0.68))
    st["bank"] += (want_bank - st["bank"]) * (1.0 - np.exp(-beats / (0.35 if raging else 1.3)))
    bank = st["bank"]

    # --- Enormous leviathan prowling beneath the smoke, bulging the surface ---
    prowl_speed = (0.52 if raging else 0.16) * (1.0 + 0.75 * st["bass_lvl"])
    st["prowl"] += beats * prowl_speed * way
    bx = float(np.sin(st["prowl"] * 1.15))
    bz = float(0.65 + 0.35 * np.cos(st["prowl"] * 0.65))
    bulge_amp = (0.34 + 0.48 * h.level + 0.36 * st["growl"]) * beast_k
    if not raging:
        bulge_amp *= 0.60 + 0.40 * build

    px, py, pz = st["post_x"], st["post_y"], st["post_z"]
    dist_b = np.hypot(px - bx, (pz - bz) * 0.85)
    bulge = bulge_amp * np.exp(-dist_b * dist_b * 1.35)
    surf_y = np.clip(bank + bulge + 0.06 * np.sin(px * 2.5 + st["clock"] * 0.6), -0.80, 0.92)

    # --- 1. THE THICK FLAT SMOKE BANK (posts + engulfed lower rails) ---
    thick = (0.68 + 0.22 * smoke_k) * (1.12 if raging else (0.95 - 0.30 * build))
    below = surf_y - py
    smoke_band = np.clip((below + 0.06) * 14.0, 0.0, 1.0) * np.clip(1.0 - below / thick, 0.0, 1.0)
    wisp = 0.62 + 0.38 * np.sin(py * 7.5 - st["clock"] * 1.3 + px * 2.0)
    smoke_vis = (0.58 + 0.42 * drive) * alive * build_hold * st["post_fw"]
    place_max(rgb, c["smoke"], smoke_band * wisp * 0.88 * smoke_vis, st["posts"])

    # Bright silver-white crest at the flat upper edge of the smog bank
    crest = np.clip(1.0 - np.abs(below) / 0.14, 0.0, 1.0)
    place_max(rgb, c["mist"], crest * (0.58 + 0.42 * np.clip(bulge * 2.0, 0.0, 1.0)) * smoke_vis, st["posts"])

    # Ground smog swirling across the bottom rails (strongest on front bottom rail)
    g_drift = np.clip(0.42 + 0.58 * np.sin(st["bot_x"] * 3.2 + st["bot_z"] * 2.4 - st["clock"] * 0.85), 0.0, 1.0)
    g_vis = (0.45 + 0.45 * drive) * alive * build_hold * st["bot_fw"]
    place_max(rgb, c["smoke"], g_drift * 0.72 * g_vis, st["bot_rails"])

    # --- 2. KICK & SNARE ACTION WHILE DRUMS PLAY ---
    if drive > 0.15 and build < 0.72:
        vis = drive * alive * build_hold * (1.10 if raging else 0.62)
        # Kick: punches a thick torn silver-smoke ring outward from the active breach zone
        if st["kick_t"] < 1.05:
            k_fade = float(np.clip(1.0 - st["kick_t"] / 1.05, 0.0, 1.0) ** 1.1)
            bd = st["breach_d"][0 if act in (-1, 0) else (1 if (ear.beats % 2 == 0) else 2)]
            k_r = 0.18 + 1.85 * st["kick_t"]
            ring_paint(rgb, bd, k_r, 0.22, c["mist"], k_fade * 1.0 * vis, st["front_w"])
            if raging and k_r > 0.26:
                ring_paint(rgb, bd, k_r - 0.16, 0.15, c["beast"], k_fade * 0.92 * vis, st["front_w"])

        # Snare: razor-sharp silver + warning-red shear tearing across the front top rail
        if st["snap_t"] < 0.70:
            s_fade = float(np.clip(1.0 - st["snap_t"] / 0.70, 0.0, 1.0) ** 1.25)
            head = -1.0 + 2.7 * st["snap_t"]
            tear = np.clip(1.0 - np.abs(st["ft_x"] * st["snap_dir"] - head) / 0.48, 0.0, 1.0)
            place_max(rgb, c["mist"], tear * s_fade * 1.05 * vis, st["front_top"])
            place_max(rgb, c["lamp"], (tear > 0.30).astype(np.float32) * s_fade * 0.72 * vis, st["front_top"])

    # --- 3. THE DROP: BREACH THROUGH THE TOP, SMOKE TEARS IN RINGS & ROLLS BACK SHUT ---
    br = st["breach"]
    if br < 4.8:
        bd = st["breach_d"][st["breach_idx"]]
        if br < 2.3:
            r_out = 0.08 + 1.18 * br
            f_out = float(np.clip(1.0 - br / 2.3, 0.0, 1.0) ** 0.5)
            ring_paint(rgb, bd, r_out, 0.25, c["core"], f_out * 1.18 * alive, 0.38 + 0.62 * st["front_w"])
            if br > 0.32:
                ring_paint(rgb, bd, max(0.0, r_out - 0.48), 0.20, c["mist"], f_out * 0.98 * alive, 0.38 + 0.62 * st["front_w"])
            if br < 1.1:
                sel = np.flatnonzero(bd < 0.85 + 0.45 * br)
                if sel.size:
                    pillar = np.clip((0.85 + 0.45 * br - bd[sel]) * 5.0, 0.0, 1.0) * (1.0 - br / 1.1) * 1.18 * alive * st["front_w"][sel]
                    for k in range(3):
                        rgb[sel, k] = np.maximum(rgb[sel, k], c["beast"][k] * pillar)
        else:
            t_in = (br - 2.3) / 2.5
            r_in = 2.5 * (1.0 - t_in)
            f_in = float(np.sin(t_in * np.pi))
            ring_paint(rgb, bd, r_in, 0.28, c["mist"], f_in * 0.98 * alive, st["front_w"])
            ring_paint(rgb, bd, r_in + 0.16, 0.20, c["smoke"], f_in * 0.72 * alive)

    # Second drop Act 3: twin corner vortex rings tearing across the cube
    if raging and second and act == 3:
        phase_r = (st["clock"] * 0.48) % 2.1
        amp_v = (0.50 + 0.45 * st["bass_lvl"]) * alive
        ring_paint(rgb, st["breach_d"][1], phase_r * 1.25, 0.18, c["beast"], amp_v, st["front_w"])
        ring_paint(rgb, st["breach_d"][2], phase_r * 1.25, 0.18, c["beast"], amp_v, st["front_w"])

    # --- 4. FOUR TOWER TIPS WITH SLOW RED AIRCRAFT WARNING LAMPS ---
    for k, (idx, shape, fw) in enumerate(st["tip_corners"]):
        cycle = 0.5 + 0.5 * np.sin(st["clock"] * 0.42 + k * 1.57)
        beacon = (cycle ** 2.2) * (0.98 if not raging else 0.82)
        if lamps_held:
            beacon = 1.0
        elif raging and second and act == 3:
            beacon = 0.98 if ((ear.beats // 2 + k) % 2 == 0) else 0.28
        elif st["snap_t"] < 0.40 and drive > 0.25:
            beacon = max(beacon, 1.0 * (1.0 - st["snap_t"] / 0.40))
        place_max(rgb, c["lamp"], shape * (beacon * fw * max(alive, 0.28)), idx)

    # Fade world before a drop
    rgb *= s.light

    # --- 5. THE HERO: ENORMOUS CYAN LEVIATHAN BULGING & BREACHING ON THE FRONT FACE ---
    hero_pow = (0.45 * h.level + 0.82 * st["growl"] + 0.42 * st["bass_lvl"]) * beast_k * s.hero_light * alive
    f_dist = np.abs(st["fpost_x"] - bx)
    f_bulge = bulge_amp * np.exp(-f_dist * f_dist * 1.1)
    f_surf = np.clip(bank + f_bulge, -0.78, 0.95)
    # Wide glowing cyan body mass pushing beneath the front smoke crest
    spine = np.clip(1.0 - np.abs(st["fpost_y"] - (f_surf - 0.14)) / (0.30 + 0.20 * h.level), 0.0, 1.0)
    place_max(rgb, c["beast"], spine * np.clip(hero_pow * 1.15, 0.0, 1.18), st["front_posts"])
    if st["growl"] > 0.18 or (raging and h.level > 0.35):
        spine_core = np.clip(1.0 - np.abs(st["fpost_y"] - f_surf) / 0.10, 0.0, 1.0)
        place_max(rgb, c["core"], spine_core * max(st["growl"], 0.65 * h.level) * beast_k * s.hero_light * alive, st["front_posts"])
    # Prowling under-glow along the front bottom rail right underneath bx
    if raging or drive > 0.35:
        under_w = 0.45 + 0.40 * st["bass_lvl"]
        under = np.clip(1.0 - np.abs(st["fb_x"] - bx) / under_w, 0.0, 1.0)
        place_max(rgb, c["beast"], under * (0.35 + 0.55 * st["bass_lvl"]) * beast_k * s.hero_light * alive * (1.0 if raging else 0.55), st["front_bot"])
    # Dorsal ridge breaching cleanly across the front top rail when bass growls or in chorus
    if raging or build > 0.30:
        fin_w = (0.42 + 0.52 * h.pitch) if raging else (0.20 + 0.24 * build)
        fin = np.clip(1.0 - np.abs(st["ft_x"] - bx) / fin_w, 0.0, 1.0)
        fin_p = (0.95 * hero_pow) if raging else (0.45 * build * alive * s.hero_light)
        place_max(rgb, c["beast"], fin * fin_p, st["front_top"])
        if st["growl"] > 0.25 and raging:
            fin_tip = np.clip(1.0 - np.abs(st["ft_x"] - bx) / 0.20, 0.0, 1.0)
            place_max(rgb, c["core"], fin_tip * st["growl"] * 1.0 * s.hero_light * alive, st["front_top"])
