"""The bridge that shook itself apart: a long flat steel-grey deck hangs at waist height
from silver-white suspension hangers across the front face, while a storm-green gale
starts it twisting—left side up, right side down—a little further each bar. Lead synth
notes lash bright green gusts across the span and wrench the deck angle.

At each drop the suspension hangers snap in rapid sequence across the top rail: silver
sparks rip from cable to cable, the deck whips violently and breaks at midspan, and the
two steel towers lurch backward down the depth rails. Across the four drops, scenes
shift between anti-phase broken deck halves, a full 3D corkscrewing ribbon, recoiling
towers, and twin counter-twisting storm planes."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, slab, turned

API = 1
SONG = {"title": "Feel The Fury", "artist": "Hamilton", "bpm": 174.0, "seconds": 295}
SWATCHES = {
    "steel": "#9eb0be",   # bridge deck & steel towers
    "cable": "#e8f6ff",   # taut silver-white hangers & snap sparks
    "storm": "#00ee62",   # storm-green wind tearing at the bridge
    "gale": "#94ffb0",    # bright lime-white gale crest / lead whip
    "tower": "#4c685e",   # storm-slate riveted steel bracing
}
KNOBS = {"wind": Knob(1.0, 0.3, 1.8), "deck": Knob(1.0, 0.4, 1.6)}
PADS = {"snap": Pad("fire", "cable"), "gust": Pad("hold", "storm")}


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
    front_w = np.where(front_mask, 1.0, np.where(p[:, 2] > -0.35, 0.65, 0.40)).astype(np.float32)

    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front_mask)
    front_top = np.flatnonzero(cube.rails & (p[:, 1] > 0.75) & front_mask)
    front_bot = np.flatnonzero(cube.rails & (p[:, 1] < -0.75) & front_mask)
    back_rails = np.flatnonzero(cube.rails & (p[:, 2] < -0.35))
    zrails = np.flatnonzero(cube.rails & (np.abs(p[:, 0]) > 0.85))
    front_corners = np.flatnonzero(at.corner & front_mask)

    # 7 evenly spaced suspension hanger anchor points across front top rail
    ft_x = p[front_top, 0]
    hanger_x = np.linspace(-0.84, 0.84, 7, dtype=np.float32)
    hanger_d = np.min(np.abs(ft_x[:, None] - hanger_x[None, :]), axis=1).astype(np.float32)
    hanger_id = np.argmin(np.abs(ft_x[:, None] - hanger_x[None, :]), axis=1)

    # Riveted tower cross-bracing along all 4 posts (crisp sparse ribs)
    post_brace = (np.sin(p[posts, 1] * 11.5) > 0.35).astype(np.float32)
    post_fw = front_w[posts]

    front_all = np.flatnonzero(front_mask)
    front_xyz = xyz[front_all]

    return {
        "hero": Hero("lead", 320, 950),
        "score": Score(),
        "p": p,
        "xyz": xyz,
        "front_w": front_w,
        "front_all": front_all,
        "front_xyz": front_xyz,
        "posts": posts,
        "front_posts": front_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "back_rails": back_rails,
        "zrails": zrails,
        "front_corners": front_corners,
        "ft_x": ft_x,
        "fb_x": p[front_bot, 0],
        "br_x": p[back_rails, 0],
        "fp_x": p[front_posts, 0],
        "fp_y": p[front_posts, 1],
        "post_x": p[posts, 0],
        "post_y": p[posts, 1],
        "post_fw": post_fw,
        "post_brace": post_brace,
        "zr_z": p[zrails, 2],
        "hanger_x": hanger_x,
        "hanger_d": hanger_d,
        "hanger_id": hanger_id,
        "clock": 0.0,
        "twist_phase": 0.0,
        "snap_seq": 9.0,
        "snap_dir": 1,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_side": 1,
        "lead_hit": 0.0,
        "lead_x": 0.0,
        "bass": 0.0,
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
            clock=0.0, twist_phase=0.0, snap_seq=9.0, kick_t=9.0,
            snare_t=9.0, lead_hit=0.0, lead_x=0.0, bass=0.0, pad_cd=9.0,
        )

    alive = min(1.0, 3.8 * f.energy)
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    wind_k = f.knob["wind"]
    deck_k = f.knob["deck"]
    gust_held = f.pad["gust"].held

    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    if f.pad["snap"].pressed and st["pad_cd"] > 0.40:
        st["snap_seq"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
        st["pad_cd"] = 0.0

    if s.drop:
        st["snap_seq"] = 0.0
        st["snap_dir"] = 1 if s.drops % 2 else -1
        st["kick_t"] = 0.0

    st["snap_seq"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snare_t"] = 0.0
        st["snare_side"] = -st["snare_side"]
    else:
        st["snare_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.025 if ear.rumble > st["bass"] else 0.13)))
    if h.note:
        st["lead_hit"] = 1.0
    st["lead_hit"] *= np.exp(-beats / 0.78)
    target_lx = (h.pitch - 0.5) * 1.75
    st["lead_x"] += (target_lx - st["lead_x"]) * (1.0 - np.exp(-beats / 0.28))

    raging = s.storm > 0.5 and s.drops > 0
    later = s.drops >= 2
    act = s.scene % 4 if raging else -1
    drive = max(s.drive, 0.95 if raging else 0.0)

    # Pre-drop structural strain: hold brightness down in the last 12 beats before any drop
    build = 0.0
    if not raging:
        if s.togo < 12:
            build = float(np.clip(1.0 - s.togo / 12.0, 0.0, 1.0))
        elif ear.lift > 0.15:
            build = float(np.clip((ear.lift - 0.15) / 0.85, 0.0, 1.0))
    build_hold = 1.0 - 0.76 * (build ** 1.3)

    # --- Torsional twist physics: grows a little further each bar ---
    twist_rate = (0.78 if raging else 0.44) * (1.0 + 0.55 * wind_k if gust_held else 1.0)
    st["twist_phase"] += beats * twist_rate * way
    if gust_held:
        twist_amp = 0.92
    elif raging:
        twist_amp = 0.80 + 0.16 * ear.thump
    else:
        bar_grow = min(1.0, 0.22 + (s.opened % 64) / 48.0) if s.calm < 4 else 0.36
        twist_amp = 0.24 + 0.62 * max(bar_grow, build)

    twist_amp = float(np.clip(twist_amp * wind_k, 0.15, 0.96))
    twist = twist_amp * float(np.sin(st["twist_phase"])) + 0.16 * st["lead_hit"] * st["snare_side"]
    deck_y = -0.10

    # --- 1. THE STEEL TOWERS & TWISTING BRIDGE DECK ---
    if raging and act == 1:
        # Act 1: Full 3D corkscrewing deck ribbon twisting through the front face
        roll = 0.95 * np.sin(st["twist_phase"] * 1.1)
        yaw = 0.35 * np.cos(st["clock"] * 0.25)
        q = turned(st["front_xyz"], yaw, 0.0, roll, at=(0.0, deck_y * 1.3, 0.0))
        d = slab(q, (0.34 + 0.12 * ear.thump) * deck_k)
        ribbon = np.clip(1.0 - np.abs(d) / 0.24, 0.0, 1.0)
        place_max(rgb, c["steel"], ribbon * 1.0 * alive, st["front_all"])
        edge_g = np.clip(1.0 - np.abs(np.abs(d) - 0.20) / 0.11, 0.0, 1.0)
        place_max(rgb, c["storm"], edge_g * (0.82 + 0.30 * st["bass"]) * alive, st["front_all"])
        if later:
            q2 = turned(st["front_xyz"], -yaw, 0.0, -roll * 1.15)
            d2 = np.abs(slab(q2, 0.18))
            ribbon2 = np.clip(1.0 - d2 / 0.18, 0.0, 1.0)
            place_max(rgb, c["gale"], ribbon2 * 0.82 * alive, st["front_all"])
    else:
        side_sign = np.where(st["post_x"] < 0, 1.0, -1.0)
        broken_offset = 0.0
        if st["snap_seq"] < 3.2:
            broken_offset = -0.55 * np.sin((st["snap_seq"] / 3.2) * np.pi)
        local_deck_y = np.clip(deck_y + side_sign * twist + broken_offset, -0.92, 0.92)
        deck_half = (0.28 + 0.11 * ear.thump) * deck_k * (1.20 if raging else 0.95)
        deck_mask = np.clip(1.0 - np.abs(st["post_y"] - local_deck_y) / deck_half, 0.0, 1.0)
        deck_vis = (0.72 + 0.28 * drive) * alive * (1.08 if raging else (0.65 + 0.35 * build_hold)) * st["post_fw"]
        place_max(rgb, c["steel"], deck_mask * 0.98 * deck_vis, st["posts"])
        deck_rim = np.clip(1.0 - np.abs(st["post_y"] - local_deck_y) / 0.10, 0.0, 1.0)
        place_max(rgb, c["cable"], deck_rim * 0.90 * deck_vis, st["posts"])

        # Riveted steel tower bracing along all 4 posts
        tower_vis = (0.45 + 0.45 * drive) * alive * build_hold * (1.05 if raging else 0.58) * st["post_fw"]
        place_max(rgb, c["tower"], st["post_brace"] * tower_vis, st["posts"])

        # Suspension hangers along the front top rail (7 crisp cables before drop; ragged broken stubs in chorus)
        if not raging:
            h_shape = np.clip(1.0 - st["hanger_d"] / (0.085 * deck_k), 0.0, 1.0)
            strain = 0.65 + 0.35 * np.sin(st["clock"] * 1.8 + st["hanger_id"] * 1.1) * (0.35 + 0.65 * build)
            place_max(rgb, c["cable"], h_shape * strain * (0.82 + 0.28 * build) * alive, st["front_top"])
        elif st["snap_seq"] >= 2.0:
            gap = 0.22 + 0.32 * abs(np.sin(st["twist_phase"]))
            stubs = np.clip((np.abs(st["ft_x"]) - gap) * 14.0, 0.0, 1.0)
            place_max(rgb, c["steel"], stubs * 0.85 * alive, st["front_top"])

    # --- 2. STORM-GREEN WIND & BASS GALE UNDER AND THROUGH THE SPAN ---
    wind_vel = (1.7 if raging else 0.90) * wind_k
    gust_wave = np.clip(0.32 + 0.68 * np.sin(st["fb_x"] * 3.6 - st["clock"] * wind_vel), 0.0, 1.0)
    gust_vis = (0.48 + 0.58 * st["bass"] + (0.42 if gust_held else 0.0)) * alive * build_hold
    if raging:
        gust_vis *= 1.18
    place_max(rgb, c["storm"], gust_wave * np.clip(gust_vis, 0.0, 1.08), st["front_bot"])

    # Streaming wind wake rippling across back rails only in the chorus (depth z-rails stay dark until kicks lurch!)
    if raging:
        bw = np.clip(0.15 + 0.85 * np.sin(st["br_x"] * 3.4 - st["clock"] * wind_vel + 1.2), 0.0, 1.0)
        place_max(rgb, c["storm"], bw * 0.52 * alive * (0.45 + 0.55 * st["bass"]), st["back_rails"])

    # --- 3. KICK (TOWERS LURCH BACK) & SNARE (SNAPPED CABLE WHIP) WHILE DRUMS PLAY ---
    if drive > 0.15 and build < 0.75:
        vis = drive * alive * build_hold * (1.12 if raging else 0.65)
        # Kick: front towers lurch backward down all 4 depth z-rails + gale burst along bottom rail
        if st["kick_t"] < 1.05:
            kf = float(np.clip(1.0 - st["kick_t"] / 1.05, 0.0, 1.0) ** 1.05)
            lurch_z = 1.0 - 2.3 * st["kick_t"]
            z_wave = np.clip(1.0 - np.abs(st["zr_z"] - lurch_z) / 0.44, 0.0, 1.0)
            place_max(rgb, c["steel"], z_wave * kf * 1.08 * vis, st["zrails"])
            if raging:
                place_max(rgb, c["storm"], z_wave * kf * 0.85 * vis, st["zrails"])
            k_bot = np.clip(1.0 - np.abs(np.abs(st["fb_x"]) - 1.25 * st["kick_t"]) / 0.36, 0.0, 1.0)
            place_max(rgb, c["gale"], k_bot * kf * 1.0 * vis, st["front_bot"])

        # Snare: snapped silver-white cable whip ripping across alternating front rail + its front corners
        if st["snare_t"] < 0.72:
            sf = float(np.clip(1.0 - st["snare_t"] / 0.72, 0.0, 1.0) ** 1.2)
            whip_x = (-1.0 + 2.6 * st["snare_t"]) * st["snare_side"]
            target_rail = st["front_top"] if st["snare_side"] > 0 else st["front_bot"]
            tx = st["ft_x"] if st["snare_side"] > 0 else st["fb_x"]
            whip = np.clip(1.0 - np.abs(tx - whip_x) / 0.48, 0.0, 1.0)
            place_max(rgb, c["cable"], whip * sf * 1.08 * vis, target_rail)
            c_pick = (st["p"][st["front_corners"], 1] * st["snare_side"]) > 0.3
            place_max(rgb, c["storm"], c_pick.astype(np.float32) * sf * 0.95 * vis, st["front_corners"])

    # --- 4. THE DROP: HANGERS SNAP ONE AFTER THE NEXT, MIDSPAN BREAKS, TOWERS LURCH BACK ---
    sq = st["snap_seq"]
    if sq < 3.8:
        # Phase A (0..2.2 beats): hangers 0..6 snap violently in sequence across the front top rail!
        if sq < 2.2:
            seq_idx = sq * 4.2
            hid = st["hanger_id"] if st["snap_dir"] > 0 else (6 - st["hanger_id"])
            age = seq_idx - hid
            snap_flash = np.clip(1.0 - np.abs(age - 0.35) / 0.85, 0.0, 1.0) * (age >= -0.15)
            near_h = np.clip(1.0 - st["hanger_d"] / 0.18, 0.0, 1.0)
            place_max(rgb, c["cable"], snap_flash * near_h * 1.35 * alive, st["front_top"])
            arc_x = -0.92 + 1.84 * np.clip(sq / 1.65, 0.0, 1.0)
            if st["snap_dir"] < 0:
                arc_x = -arc_x
            arc = np.clip(1.0 - np.abs(st["ft_x"] - arc_x) / 0.46, 0.0, 1.0) * np.clip(1.0 - sq / 2.2, 0.0, 1.0)
            place_max(rgb, c["gale"], arc * 1.25 * alive, st["front_top"])
            # Instant upper-post cable recoil on first half-beat of the drop
            if sq < 0.9:
                rec = np.clip((st["fp_y"] - (0.35 - 0.8 * sq)) * 6.0, 0.0, 1.0) * (1.0 - sq / 0.9)
                place_max(rgb, c["cable"], rec * 1.15 * alive, st["front_posts"])

        # Phase B (0.25..3.8 beats): midspan fractures outward & towers lurch backward!
        if sq > 0.25:
            t_b = (sq - 0.25) / 3.55
            bfade = float(np.clip(1.0 - t_b, 0.0, 1.0) ** 0.6)
            rip = 0.06 + 1.35 * t_b
            for rail, rx in ((st["front_top"], st["ft_x"]), (st["front_bot"], st["fb_x"])):
                fr = np.clip(1.0 - np.abs(np.abs(rx) - rip) / 0.34, 0.0, 1.0)
                place_max(rgb, c["gale"], fr * bfade * 1.22 * alive, rail)
            lz = 1.0 - 2.2 * min(1.0, t_b * 1.45)
            lurch = np.clip(1.0 - np.abs(st["zr_z"] - lz) / 0.48, 0.0, 1.0)
            place_max(rgb, c["cable"], lurch * bfade * 1.18 * alive, st["zrails"])
            place_max(rgb, c["storm"], lurch * bfade * 0.95 * alive, st["zrails"])
            if t_b < 0.55:
                cf = (1.0 - t_b / 0.55) * 1.15 * alive
                place_max(rgb, c["storm"], np.full(st["front_corners"].size, cf, np.float32), st["front_corners"])

    # Fade world before a drop
    rgb *= s.light

    # --- 5. THE HERO: LEAD SYNTH STORM-GREEN GALE LASHING ACROSS THE SPAN ---
    if h.level > 0.12 or st["lead_hit"] > 0.14:
        l_pow = min(1.20, (0.55 * h.level + 0.88 * st["lead_hit"]) * s.hero_light * alive)
        lash_w = 0.28 + 0.26 * h.level + 0.20 * st["lead_hit"]
        lash = np.clip(1.0 - np.abs(st["ft_x"] - st["lead_x"]) / lash_w, 0.0, 1.0)
        scale = 1.0 if raging else (0.55 + 0.45 * build_hold)
        place_max(rgb, c["storm"], lash * l_pow * scale, st["front_top"])
        if st["lead_hit"] > 0.22:
            lash_core = np.clip(1.0 - np.abs(st["ft_x"] - st["lead_x"]) / 0.14, 0.0, 1.0)
            place_max(rgb, c["gale"], lash_core * st["lead_hit"] * 1.08 * s.hero_light * alive * scale, st["front_top"])
            fp_sign = np.where(st["fp_x"] < 0, 1.0, -1.0)
            fp_dy = np.clip(deck_y + fp_sign * twist, -0.90, 0.90)
            wrench = np.clip(1.0 - np.abs(st["fp_y"] - fp_dy) / 0.28, 0.0, 1.0)
            place_max(rgb, c["gale"], wrench * st["lead_hit"] * 0.95 * s.hero_light * alive * scale, st["front_posts"])
