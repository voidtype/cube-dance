"""The slit of sky between two towers: two black slabs edge inwards from left and right
as the strip of evening peach between them thins to a hair. Vocal phrases brighten the
sky canyon and lift a warm reflection band up the two front posts. As the drop nears,
the black slabs close almost shut, leaving one taut glowing hairline in the dark.

At the drop the slabs touch: the hairline snaps white-hot and pressurized light squeezes
out along the seam in every direction before the towers spring wide apart. In the chorus,
kicks drive crisp coral surges up the posts, snares shear bright jets across alternating
top and bottom front rails, and bass lifts sparse dusk-lit window tiers on the front
posts. Scenes tilt the canyon diagonally, slam it shut every four bars, and on the
second drop cross a second horizontal evening slit across the front face."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, turned

API = 1
SONG = {"title": "Close - Radio Edit", "artist": "Drumsound & Bassline Smith", "bpm": 174.0, "seconds": 182}
SWATCHES = {
    "seam": "#fff0d4",   # white-hot touch hairline
    "peach": "#ff7a38",  # vivid evening peach sky
    "coral": "#f02418",  # deep sunset coral / kick surge
    "dusk": "#681270",   # dusk magenta-violet tower reflection
    "rim": "#ffb058",    # warm golden-peach edge on the advancing tower wall
}
KNOBS = {"slit": Knob(1.0, 0.3, 1.6), "glow": Knob(1.0, 0.3, 1.6)}
PADS = {"slam": Pad("fire", "seam"), "pinch": Pad("hold", "peach")}


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += tone[k] * a


def place_max(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] = np.maximum(rgb[idx, k], tone[k] * a)


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    xyz = cube.xyz.astype(np.float32)
    ax, ay, az = np.abs(p[:, 0]), np.abs(p[:, 1]), np.abs(p[:, 2])

    front_face = p[:, 2] > 0.45
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & front_face)
    xrails = np.flatnonzero(cube.rails & (ax < 0.92))
    front_xrails = np.flatnonzero(cube.rails & (ax < 0.92) & front_face)
    back_xrails = np.flatnonzero(cube.rails & (ax < 0.92) & ~front_face)
    zrails = np.flatnonzero(cube.rails & (ax >= 0.92))
    front_corners = np.flatnonzero(at.corner & front_face)

    # Distance from the central vertical seam (x=0) spreading outward across rails and posts
    seam_dist = np.hypot(p[:, 0], 0.55 * np.maximum(0.0, 1.0 - ay)).astype(np.float32)
    post_y = p[posts, 1]
    fpost_y = p[front_posts, 1]
    # Sparse narrow horizontal window-slits along front posts (about 30% duty)
    fpost_slit = (np.sin(fpost_y * 14.0) > 0.45).astype(np.float32)
    post_front_w = np.where(p[posts, 2] > 0.3, 1.0, 0.35).astype(np.float32)
    # Outer edge of z-rails for subtle depth parallax only on beats
    zrail_notch = (np.abs(p[zrails, 2]) < 0.35).astype(np.float32)

    return {
        "hero": Hero("voice", 320, 1100),
        "score": Score(),
        "at": at,
        "p": p,
        "xyz": xyz,
        "ax": ax,
        "ay": ay,
        "front_face": front_face.astype(np.float32),
        "posts": posts,
        "front_posts": front_posts,
        "xrails": xrails,
        "front_xrails": front_xrails,
        "back_xrails": back_xrails,
        "zrails": zrails,
        "front_corners": front_corners,
        "seam_dist": seam_dist,
        "post_y": post_y,
        "fpost_y": fpost_y,
        "fpost_slit": fpost_slit,
        "post_front_w": post_front_w,
        "zrail_notch": zrail_notch,
        "clock": 0.0,
        "gap": 0.66,
        "squeeze": 9.0,
        "kick_t": 9.0,
        "snap_t": 9.0,
        "snap_side": 1,
        "voice_y": 0.0,
        "voice_hit": 0.0,
        "bass": 0.0,
        "pad_cd": 9.0,
        "was_pinch": False,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, gap=0.66, squeeze=9.0, kick_t=9.0, snap_t=9.0,
            voice_hit=0.0, bass=0.0, pad_cd=9.0, was_pinch=False,
        )

    alive = min(1.0, 3.5 * f.energy)
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    st["pad_cd"] += f.dt

    slit_k = f.knob["slit"]
    glow_k = f.knob["glow"]

    pinch_held = f.pad["pinch"].held
    if f.pad["slam"].pressed and st["pad_cd"] > 0.40:
        st["squeeze"] = 0.0
        st["pad_cd"] = 0.0
    if st["was_pinch"] and not pinch_held and st["pad_cd"] > 0.35:
        st["squeeze"] = 0.0
        st["pad_cd"] = 0.0
    st["was_pinch"] = pinch_held

    if s.drop:
        st["squeeze"] = 0.0
        st["kick_t"] = 0.0
        st["gap"] = 0.03

    st["squeeze"] += beats
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snap_t"] = 0.0
        st["snap_side"] = -st["snap_side"]
    else:
        st["snap_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    if h.note:
        st["voice_hit"] = 1.0
    st["voice_hit"] *= np.exp(-beats / 0.75)
    target_vy = (h.pitch - 0.5) * 1.55
    st["voice_y"] += (target_vy - st["voice_y"]) * (1.0 - np.exp(-beats / 0.35))

    p, ax, ay = st["p"], st["ax"], st["ay"]
    raging = s.storm > 0.5 and s.drops > 0
    second = s.drops >= 2
    act = s.scene % 4 if raging else -1

    # --- Build tension: the two black slabs edge inwards to a razor hairline ---
    build = 0.0
    if not raging:
        if s.togo < 16:
            build = np.clip(1.0 - s.togo / 16.0, 0.0, 1.0)
        elif ear.lift > 0.05:
            build = np.clip(ear.lift, 0.0, 1.0)
    if pinch_held:
        build = 1.0

    if pinch_held:
        want_gap = 0.05
    elif st["squeeze"] < 0.85:
        want_gap = 0.03 + 0.82 * np.clip((st["squeeze"] - 0.18) / 0.67, 0.0, 1.0) ** 0.75
    elif raging:
        if act == 2:
            bar_pos = (ear.beats % 16) / 16.0
            want_gap = 0.80 - 0.68 * (bar_pos ** 2)
        else:
            want_gap = 0.76 - 0.18 * ear.thump + 0.08 * np.sin(st["clock"] * 0.4)
    else:
        base_gap = 0.60 - 0.20 * min(1.0, s.opened / 48.0) if s.calm < 4 else 0.64
        want_gap = base_gap * (1.0 - 0.90 * (build ** 1.2))

    want_gap = float(np.clip(want_gap * slit_k, 0.04, 0.90))
    speed = 0.10 if st["squeeze"] < 1.5 or pinch_held else 0.42
    st["gap"] += (want_gap - st["gap"]) * (1.0 - np.exp(-beats / speed))
    gap = st["gap"]

    build_hold = 1.0 - 0.82 * (build ** 1.35)
    drive = max(s.drive, 0.95 if raging else 0.0)

    # --- 1. THE SLIT OF EVENING PEACH SKY BETWEEN TWO BLACK SLABS ---
    if raging and act == 1:
        # Act 1: Looking up a tilted canyon between skyscrapers across the front face
        tilt = 0.62 * np.sin(st["clock"] * np.pi / 16.0) + 0.20 * ear.thump * st["snap_side"]
        q = turned(st["xyz"], 0.14 * np.sin(st["clock"] * 0.25), 0.0, tilt)
        u = np.abs(q[:, 0]) / 1.3
        sky_w = np.clip((gap * 0.72 - u) * 18.0, 0.0, 1.0) * st["front_face"]
        heart = np.clip(1.0 - u / max(gap * 0.72, 0.08), 0.0, 1.0)
        place_max(rgb, c["peach"], sky_w * (0.45 + 0.55 * heart) * (0.78 + 0.22 * ear.thump) * alive)
        place_max(rgb, c["coral"], sky_w * (1.0 - heart) * 0.75 * alive)
        rim = np.clip(1.0 - np.abs(u - gap * 0.72) / 0.08, 0.0, 1.0) * st["front_face"]
        place_max(rgb, c["rim"], rim * 0.95 * alive * glow_k)
    else:
        # Crisp vertical slit on the front top & bottom rails (black slabs cover everything outside gap)
        fx = ax[st["front_xrails"]]
        sky_f = np.clip((gap - fx) * 20.0, 0.0, 1.0)
        heart_f = np.clip(1.0 - fx / max(gap, 0.06), 0.0, 1.0)
        sky_lvl = (0.48 + 0.42 * drive + 0.18 * ear.thump * drive) * alive * (1.0 if raging else (0.55 + 0.45 * build_hold))
        place_max(rgb, c["peach"], sky_f * (0.35 + 0.65 * heart_f) * sky_lvl, st["front_xrails"])
        place_max(rgb, c["coral"], sky_f * (1.0 - heart_f) * 0.85 * sky_lvl, st["front_xrails"])

        # Advancing sharp inner edge of the two black slabs
        rim_f = np.clip(1.0 - np.abs(fx - gap) / (0.065 if not raging else 0.085), 0.0, 1.0)
        rim_lvl = (0.55 + 0.45 * build + 0.30 * ear.thump * drive) * alive * glow_k
        place_max(rgb, c["rim"], rim_f * rim_lvl, st["front_xrails"])

        # Back rails stay dark in intro/build; in chorus they show a narrower dusk sunset echo
        if raging and act != 2:
            bx = ax[st["back_xrails"]]
            sky_b = np.clip((gap * 0.65 - bx) * 18.0, 0.0, 1.0)
            place_max(rgb, c["dusk"], sky_b * 0.55 * alive * glow_k, st["back_xrails"])

    # Second drop cross-slit: a horizontal evening slit cutting across the front posts
    if raging and second and act in (0, 3):
        h_gap = (0.28 + 0.24 * st["bass"] + 0.14 * ear.thump) * slit_k
        fy = np.abs(st["fpost_y"])
        h_band = np.clip((h_gap - fy) * 16.0, 0.0, 1.0)
        h_rim = np.clip(1.0 - np.abs(fy - h_gap) / 0.075, 0.0, 1.0)
        place_max(rgb, c["peach"], h_band * 0.72 * alive, st["front_posts"])
        place_max(rgb, c["rim"], h_rim * 0.95 * alive * glow_k, st["front_posts"])

    # --- 2. BASS-LIT SPARSE WINDOW TIERS ON THE FRONT TOWERS ---
    # Keep the towers genuinely black in the build; lift crisp dusk/coral window bars on bass
    if drive > 0.15 and build < 0.70:
        tier_vis = drive * alive * build_hold * glow_k * (0.95 if raging else 0.48)
        bass_h = -0.90 + 1.85 * np.clip(0.18 + 0.82 * st["bass"], 0.0, 1.0)
        lit_tier = np.clip((bass_h - st["fpost_y"]) * 8.0, 0.0, 1.0) * st["fpost_slit"]
        place_max(rgb, c["dusk"], lit_tier * 0.75 * tier_vis, st["front_posts"])
        low_tier = np.clip((bass_h - 0.35 - st["fpost_y"]) * 7.0, 0.0, 1.0) * st["fpost_slit"] * st["bass"]
        place_max(rgb, c["coral"], low_tier * 0.85 * tier_vis, st["front_posts"])

    # --- 3. KICK & SNARE ACTION WHEN DRIVE IS HIGH ---
    if drive > 0.15 and build < 0.75:
        vis = drive * alive * build_hold * (1.0 if raging else 0.58)
        # Kick: crisp coral compression bar shooting up the posts (front always, rear softer in chorus)
        if st["kick_t"] < 0.95:
            p_reach = -1.05 + 2.55 * st["kick_t"]
            k_fade = np.clip(1.0 - st["kick_t"] / 0.95, 0.0, 1.0) ** 1.1
            if raging:
                p_wave = np.clip(1.0 - np.abs(st["post_y"] - p_reach) / 0.19, 0.0, 1.0)
                place_max(rgb, c["coral"], p_wave * k_fade * 0.95 * vis * st["post_front_w"], st["posts"])
                # Brief depth-rail anchor pulse at mid-depth
                if st["kick_t"] < 0.45:
                    place_max(rgb, c["dusk"], st["zrail_notch"] * (1.0 - st["kick_t"] / 0.45) * 0.55 * vis, st["zrails"])
            else:
                p_wave = np.clip(1.0 - np.abs(st["fpost_y"] - p_reach) / 0.18, 0.0, 1.0)
                place_max(rgb, c["coral"], p_wave * k_fade * 0.85 * vis, st["front_posts"])

        # Snare: razor-bright pressure jet shearing outward along ONE front rail + its 2 front corners
        if st["snap_t"] < 0.65:
            s_fade = np.clip(1.0 - st["snap_t"] / 0.65, 0.0, 1.0) ** 1.35
            fx_y = p[st["front_xrails"], 1] * st["snap_side"] > 0.4
            jet_r = 1.55 * st["snap_t"]
            jet = fx_y & (np.abs(ax[st["front_xrails"]] - jet_r) < 0.24)
            place_max(rgb, c["seam"], jet.astype(np.float32) * s_fade * 0.95 * vis, st["front_xrails"])
            c_hit = (p[st["front_corners"], 1] * st["snap_side"]) > 0.4
            place_max(rgb, c["peach"], c_hit.astype(np.float32) * s_fade * 0.88 * vis, st["front_corners"])

    # --- 4. THE DROP SQUEEZE: HAIRLINE GOES WHITE AND LIGHT SQUEEZES OUT ALONG THE SEAM ---
    sq = st["squeeze"]
    if sq < 3.0:
        if sq < 0.65:
            # Instant they touch: razor-sharp white-hot hairline right at x=0 on front rails
            hair = np.clip(1.0 - ax[st["front_xrails"]] / (0.12 + 0.18 * sq), 0.0, 1.0) * (1.0 - sq / 0.65)
            place_max(rgb, c["seam"], hair * 1.25 * alive, st["front_xrails"])
        # Hollow shock-shell squeezing outward in every direction (thin ring = stark & dramatic, never whole-cube wash)
        front_r = 0.06 + 0.92 * sq
        shell = np.clip(1.0 - np.abs(st["seam_dist"] - front_r) / 0.15, 0.0, 1.0)
        sq_fade = np.clip(1.0 - sq / 3.0, 0.0, 1.0) ** 0.7
        # Front gets blazing white-peach shell; rear gets narrower coral ring
        front_bias = 0.35 + 0.65 * st["front_face"]
        place_max(rgb, c["seam"], shell * sq_fade * 1.05 * alive * st["front_face"])
        trail = np.clip(1.0 - np.abs(st["seam_dist"] - (front_r - 0.14)) / 0.14, 0.0, 1.0) * (front_r > 0.18)
        place_max(rgb, c["peach"], trail * sq_fade * 0.95 * alive * front_bias)

    # Fade world before a drop
    rgb *= s.light

    # --- 5. THE HERO: VOCAL HAIRLINE CORE & FRONT POST REFLECTION ---
    voice_pow = max(0.24 * alive, 0.72 * h.level + 0.60 * st["voice_hit"]) * s.hero_light * alive
    core_w = min(gap, 0.08 + 0.11 * h.level + 0.09 * st["voice_hit"])
    core = np.clip((core_w - ax[st["front_xrails"]]) * 26.0, 0.0, 1.0)
    place_max(rgb, c["seam"], core * voice_pow * 0.92, st["front_xrails"])
    # Vocal pitch band gliding up/down the two front posts (only when singing, never floods posts)
    if h.level > 0.18 or st["voice_hit"] > 0.18:
        v_band = np.clip(1.0 - np.abs(st["fpost_y"] - st["voice_y"]) / (0.16 + 0.12 * st["voice_hit"]), 0.0, 1.0)
        place_max(rgb, c["rim"], v_band * (0.45 * h.level + 0.70 * st["voice_hit"]) * s.hero_light * alive, st["front_posts"])
        if st["voice_hit"] > 0.25:
            v_core = np.clip(1.0 - np.abs(st["fpost_y"] - st["voice_y"]) / 0.06, 0.0, 1.0)
            place_max(rgb, c["seam"], v_core * st["voice_hit"] * 0.85 * s.hero_light * alive, st["front_posts"])
