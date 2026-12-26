"""Powder that shows you the sound: a long Kundt's tube lies along the bottom front edge with a flat dusting
of dun-grey powder. As the bass growls in from the left end, the dust jumps into evenly spaced standing-
wave humps — three, then five, then nine — snapping to a new harmonic count with each note and slumping
between them. On the drop the tube bursts: the humps leap off the edge as tall shuddering grey acoustic
blades standing right through the front and side frame, blazing burnt orange at their roots. Kicks slam
burnt-orange waves up the posts, snares snap harmonic modes with chalk-grey dust shocks on the corners,
and Noisia's growling bass modulates the shuddering blades."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Dustup", "artist": "Noisia, The Upbeats", "bpm": 172.0, "seconds": 301}
SWATCHES = {
    "dust": "#bab0a2",
    "crest": "#f5f0e6",
    "burnt": "#ff4a08",
    "growl": "#ff9e1c",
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
    floor_all = np.flatnonzero(floor)

    # Precomputed standing-wave harmonic hump patterns (3, 5, 9 humps) along front_floor & front_all!
    ff_x01 = ((px[front_floor] + 1.0) * 0.5).astype(np.float32)
    f_x01 = ((px[front_all] + 1.0) * 0.5).astype(np.float32)
    f_y01 = ((py[front_all] + 1.0) * 0.5).astype(np.float32)
    s_z01 = ((pz[side_all] + 1.0) * 0.5).astype(np.float32)

    # Precompute modes 3, 5, 9 on front_floor, front_all, and side_all (zero trig per frame!)
    modes = (3, 5, 9)
    fl_modes = tuple(np.abs(np.sin(ff_x01 * np.float32(m * np.pi))).astype(np.float32) ** 1.6 for m in modes)
    f_modes = tuple(np.abs(np.sin(f_x01 * np.float32(m * np.pi))).astype(np.float32) ** 1.8 for m in modes)
    s_modes = tuple(np.abs(np.sin(s_z01 * np.float32(m * np.pi))).astype(np.float32) ** 1.8 for m in modes)

    return {
        "hero": Hero("bass", 45, 280),
        "score": Score(),
        "front_all": front_all,
        "f_x01": f_x01,
        "f_y01": f_y01,
        "f_modes": f_modes,
        "fl_modes": fl_modes,
        "s_modes": s_modes,
        "side_all": side_all,
        "s_y01": ((py[side_all] + 1.0) * 0.5).astype(np.float32),
        "front_posts": front_posts,
        "fp_y01": ((py[front_posts] + 1.0) * 0.5).astype(np.float32),
        "front_corners": front_corners,
        "front_floor": front_floor,
        "ff_x01": ff_x01,
        "front_roof": front_roof,
        "floor_all": floor_all,
        "floor_w": (0.35 + 0.65 * np.clip((pz[floor_all] + 1.0) * 0.5, 0.0, 1.0)).astype(np.float32),
        "phase": 0.0,
        "burst_t": 9.0,
        "mode_idx": 0,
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
        st["burst_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["mode_idx"] = 0

    alive = min(1.0, 3.0 * f.energy)
    storm = s.storm
    drive = s.drive
    act = s.scene % 4
    second = s.drops >= 2
    st["phase"] += beats

    if s.drop:
        st["burst_t"] = 0.0
        st["mode_idx"] = 2  # Snap straight to 9 tall blades on the drop!
    st["burst_t"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    # Snap standing-wave count (3 -> 5 -> 9) on each bass note or snare!
    if h.note or ear.snap:
        st["mode_idx"] = (st["mode_idx"] + 1) % 3

    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.28, 1.0)) if pre_drop else 1.0
    burst_on = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - burst_on
    vis = max(alive, 0.20)
    mi = 2 if pre_drop else st["mode_idx"]

    # --- 1. QUIET / BUILD: KUNDT'S TUBE ON THE FRONT FLOOR (3 -> 5 -> 9 DUST HUMPS) -------------
    if calm > 0.03:
        # Dust humps jump up with bass level and slump flat between notes!
        jump = 0.35 + 0.65 * max(h.level, st["bass"])
        humps = st["fl_modes"][mi] * np.float32(jump)
        paint(rgb, c["dust"], (np.float32(0.28) + humps * np.float32(0.85)) * np.float32(vis * calm * narrow), st["front_floor"])
        # Acoustic growl driver pulsing in from the left end of the tube!
        drv = np.clip(1.0 - st["ff_x01"] * np.float32(2.8), 0.0, 1.0)
        paint(rgb, c["growl"], drv * np.float32((0.55 + 0.55 * h.level) * vis * calm * narrow), st["front_floor"])
        # Faint trembling acoustic dust rising slightly up the lower front posts
        low_d = np.clip((np.float32(0.22 + 0.30 * jump) - st["fp_y01"]) * np.float32(5.0), 0.0, 1.0)
        paint(rgb, c["dust"], low_d * np.float32(0.45 * vis * calm * narrow), st["front_posts"])

    # --- 2. THE DROP & STORM: NINE TALL SHUDDERING GREY BLADES, BURNT ORANGE AT THE ROOTS! ------
    if burst_on > 0.03:
        burst = math.exp(-st["burst_t"] / 1.4) if st["burst_t"] < 4.5 else 0.0
        shudder = 0.80 + 0.20 * math.sin(st["phase"] * 10.0)
        b_pow = (0.92 + 0.40 * ear.thump * drive + 0.55 * burst) * shudder * burst_on * alive

        # Tall shuddering grey acoustic blades standing right through the front face!
        blades_f = st["f_modes"][2 if act in (0, 2) else mi]
        # Burnt orange at the roots (lower 38% of cube), dun grey & chalk crest rising tall above!
        root_w = np.clip((np.float32(0.42 + (0.14 if second else 0.0)) - st["f_y01"]) * np.float32(3.2), 0.0, 1.0)
        upper_w = np.float32(1.0) - root_w * np.float32(0.65)
        paint(rgb, c["dust"], blades_f * upper_w * np.float32(1.05 * b_pow), st["front_all"])
        paint(rgb, c["crest"], np.clip((blades_f - 0.55) * 2.2, 0.0, 1.0) * upper_w * np.float32(0.85 * b_pow), st["front_all"])
        paint(rgb, c["burnt"], blades_f * root_w * np.float32(1.25 * b_pow), st["front_all"])

        # Standing-wave dust blades extending right through the side rails too (3D acoustic cavity!)
        blades_s = st["s_modes"][2 if second else mi]
        s_root = np.clip((np.float32(0.38) - st["s_y01"]) * np.float32(3.5), 0.0, 1.0)
        paint(rgb, c["dust"], blades_s * np.float32(0.75 * burst_on * alive), st["side_all"])
        paint(rgb, c["burnt"], blades_s * s_root * np.float32(0.95 * burst_on * alive), st["side_all"])

    # --- 3. MONSTER NOISIA & UPBEATS DRUMS & SUB (whenever s.drive is high) ---------------------
    go = drive * alive * (0.18 + 0.94 * burst_on) * narrow
    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap and go > 0.14:
        st["snare_t"] = 0.0
    else:
        st["snare_t"] += beats

    # KICK: burnt-orange acoustic root shock slamming up both front posts!
    if st["kick_t"] < 1.10 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.34)
        gap = np.float32(1.50 * st["kick_t"]) - st["fp_y01"]
        slam = np.clip(gap * np.float32(10.5), 0.0, 1.0) * np.clip(1.0 - gap * np.float32(2.3), 0.0, 1.0)
        paint(rgb, c["burnt"] if burst_on > 0.4 else c["growl"], slam * np.float32(1.18 * go * k_env), st["front_posts"])
        paint(rgb, c["crest"], slam * np.float32(0.50 * go * k_env), st["front_posts"])

    # SNARE: chalk-grey dust shock on front corners & roof!
    if st["snare_t"] < 0.78 and go > 0.12:
        s_env = math.exp(-st["snare_t"] / 0.20)
        paint(rgb, c["crest"], 0.95 * go * s_env, st["front_corners"])
        paint(rgb, c["dust"], 0.72 * go * s_env, st["front_roof"])

    # BASS: blazing burnt-orange roots roaring along the entire floor square!
    if st["bass"] > 0.12 and go > 0.08:
        b_lvl = float(st["bass"]) * go
        paint(rgb, c["burnt"], st["floor_w"] * np.float32(0.92 * b_lvl), st["floor_all"])

    rgb *= s.light

    # --- 4. THE HERO: FILTHY NOISIA BASS MODULATION (stays on top via s.hero_light) -------------
    if h.level > 0.24 and (burst_on > 0.3 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.35 + 0.80 * burst_on)
        pos_x = np.float32(h.pitch)
        wave = np.clip(1.0 - np.abs(st["f_x01"] - pos_x) * np.float32(5.2), 0.0, 1.0)
        paint(rgb, c["crest"], wave * np.float32(h_pow * 0.90), st["front_all"])
        paint(rgb, c["growl"], wave * np.float32(h_pow * 0.55), st["front_all"])
