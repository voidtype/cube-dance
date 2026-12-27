"""Talking by sunlight across a desert: over a wide flat of hot ochre sand and faded cyan sky,
a small mirror on the top-front-right corner tips and fires hard white Morse winks (long, short,
short). From the furthest corner behind, a tiny turquoise pinprick answers; through the build the
two points close the gap with racing telegraph pulses. At the drop both mirrors catch the sun full on:
a blinding optical beam joins the corners straight across the frame, splitting into crossed beams and
sweeping heliograph planes on later drops."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Signal", "artist": "Fresh", "bpm": 174.24, "seconds": 329}
SWATCHES = {
    "sand": "#e08414",
    "sky": "#2a96c0",
    "mirror": "#ffffff",
    "sunbeam": "#ffe252",
    "answer": "#3af2ff",
}
KNOBS = {
    "beam": Knob(1.0, 0.3, 1.8),
    "mirage": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "morse": Pad("fire", "mirror"),
    "lock": Pad("hold", "sunbeam"),
}
# Corners: 7=(+,+,+) top-front-right mirror, 0=(-,-,-) furthest back-left answer,
# 3=(-,+,+) top-front-left, 1=(-,-,+) bottom-front-left, 5=(+,-,+) bottom-front-right
MIRROR_C = 7
FAR_C = 0
FRONT_ANS_C = 1


def add(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if not lit.size:
        return
    m = mask[lit].astype(np.float32)[:, None]
    if idx is None:
        rgb[lit] += col * m
    else:
        rgb[idx[lit]] += col * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    depth = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.52, 0.30)).astype(np.float32)
    front_w = np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.62, 0.40)).astype(np.float32)
    c_pos = (cube.corner_xyz / 1.3).astype(np.float32)

    # Distances to the key heliograph corners
    d_mir = np.linalg.norm(p - c_pos[MIRROR_C], axis=1).astype(np.float32)
    d_far = np.linalg.norm(p - c_pos[FAR_C], axis=1).astype(np.float32)
    d_fl = np.linalg.norm(p - c_pos[FRONT_ANS_C], axis=1).astype(np.float32)
    d_tl = np.linalg.norm(p - c_pos[3], axis=1).astype(np.float32)
    d_br = np.linalg.norm(p - c_pos[5], axis=1).astype(np.float32)

    mir_near = np.flatnonzero(d_mir < 0.95)
    far_near = np.flatnonzero(d_far < 0.95)
    fl_near = np.flatnonzero(d_fl < 0.95)
    tl_near = np.flatnonzero(d_tl < 0.95)
    br_near = np.flatnonzero(d_br < 0.95)

    # Distance to the main 3D diagonal line (1,1,1) <-> (-1,-1,-1) and front diagonal (1,1,1) <-> (-1,-1,1)
    # Line through origin with unit dir u = (1,1,1)/sqrt(3): dist = ||p - (p.u)u||
    dot3 = (x + y + z) * (1.0 / 3.0)
    diag3_d = np.sqrt(np.square(x - dot3) + np.square(y - dot3) + np.square(z - dot3)).astype(np.float32)
    # Front diagonal plane x == y (joins top-front-right (1,1,1) to bottom-front-left (-1,-1,1))
    diag_f1 = np.abs(x - y).astype(np.float32)
    # Counter diagonal plane x == -y (joins top-front-left (-1,1,1) to bottom-front-right (1,-1,1))
    diag_f2 = np.abs(x + y).astype(np.float32)
    # Progress along diagonal from mirror (0 at top-right) to bottom-left (1)
    diag_prog = np.clip(0.5 - 0.25 * (x + y), 0.0, 1.0).astype(np.float32)

    # Edge paths for racing Morse telegraph packets between mirror (7) and answer (1 / 0)
    routes_call = (cube.route(7, 3), cube.route(7, 5), cube.route(3, 1), cube.route(5, 1))
    routes_ans = (cube.route(1, 5), cube.route(1, 3), cube.route(0, 1), cube.route(0, 2))

    low_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))
    front_posts = np.flatnonzero(cube.posts & (z > 0.35))
    front_diag = np.flatnonzero(cube.diagonals & (z > 0.25))
    # Two-hop edge bridge joining mirror corner (7) to opposite front corner (1) around the front frame
    front_frame = np.flatnonzero(z > 0.35)
    return {
        "hero": Hero("stab", 320, 1450),
        "score": Score(),
        "grain": at.grain,
        "x": x,
        "y": y,
        "z": z,
        "depth": depth,
        "front_w": front_w,
        "mir_near": mir_near,
        "mir_d": d_mir[mir_near],
        "far_near": far_near,
        "far_d": d_far[far_near],
        "fl_near": fl_near,
        "fl_d": d_fl[fl_near],
        "tl_near": tl_near,
        "tl_d": d_tl[tl_near],
        "br_near": br_near,
        "br_d": d_br[br_near],
        "diag3_d": diag3_d,
        "diag_f1": diag_f1,
        "diag_f2": diag_f2,
        "diag_prog": diag_prog,
        "routes_call": routes_call,
        "routes_ans": routes_ans,
        "low_rails": low_rails,
        "top_rails": top_rails,
        "front_posts": front_posts,
        "front_diag": front_diag,
        "front_frame": front_frame,
        "clock": 0.0,
        "bass": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "snare_flip": 1.0,
        "slam": 9.0,
        "morse_pad": 9.0,
        "morse_cd": 0.0,
        "beam_amt": 0.0,
        "drop_num": 0,
        "stab_flare": 0.0,
        "stab_n": 0,
        "beat_n": 0,
        "sweep": 0.0,
        "packets": [],
    }


def morse_env(phase_8):
    """Long, short, short heliograph wink pattern over an 8-beat phrase (0..8)."""
    # Long: 0.0..1.4, short: 2.0..2.55, short: 3.0..3.55
    if 0.0 <= phase_8 < 1.45:
        return 1.0 - 0.15 * (phase_8 / 1.45)
    if 2.0 <= phase_8 < 2.60:
        return 0.95
    if 3.0 <= phase_8 < 3.60:
        return 0.95
    return 0.0


def answer_env(phase_8, tight):
    """Distant pinprick answer in the silence after the call; closes the gap as build tightens."""
    start = 5.4 - 1.4 * tight
    if start <= phase_8 < start + 0.65:
        return 1.0
    if tight > 0.45 and (start + 1.0) <= phase_8 < (start + 1.55):
        return 0.85
    return 0.0


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st["packets"] = []
        st.update(
            clock=0.0, bass=0.0, kick=9.0, snare=9.0, slam=9.0, morse_pad=9.0, morse_cd=0.0,
            beam_amt=0.0, drop_num=0, stab_flare=0.0, stab_n=0, beat_n=0, sweep=0.0,
        )

    alive = min(1.0, 0.22 + 2.8 * f.energy)
    beam_k = f.knob["beam"]
    mirage_k = f.knob["mirage"]

    st["clock"] += beats * way
    st["morse_cd"] = max(0.0, st["morse_cd"] - f.dt)
    if f.pad["morse"].pressed and st["morse_cd"] <= 0.0:
        st["morse_pad"] = 0.0
        st["morse_cd"] = 0.48
        st["packets"] = st["packets"][-5:] + [[0, 0.0, 1.0, True]]

    if s.drop:
        st["slam"] = 0.0
        st["beam_amt"] = 1.0
        st["beat_n"] = 0
        dn = s.drops
        if f.track and f.track.phrase and getattr(f.track, "phrases", None):
            el = f.track.elapsed or 0.0
            dn = max(dn, sum(
                ph.kind == "chorus" and (not i or f.track.phrases[i - 1].kind != "chorus")
                for i, ph in enumerate(f.track.phrases) if ph.time <= el + 0.5
            ))
        st["drop_num"] = dn

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick"] + beats)
    if ear.snap:
        st["snare"] = 0.0
        st["snare_flip"] = -st["snare_flip"]
    else:
        st["snare"] = min(9.0, st["snare"] + beats)
    st["slam"] = min(9.0, st["slam"] + beats)
    st["morse_pad"] = min(9.0, st["morse_pad"] + beats)

    if h.note:
        st["stab_flare"] = 1.0
        st["stab_n"] += 1
        # Launch a crisp telegraph packet along a front edge on hero stabs
        if len(st["packets"]) < 6:
            st["packets"].append([st["stab_n"] % 4, 0.0, 0.95, st["stab_n"] % 2 == 0])
    st["stab_flare"] *= np.exp(-beats / 0.55)

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.045 if ear.rumble > st["bass"] else 0.16)))
    bass = st["bass"]
    raging = (s.storm > 0.45 and s.drops > 0) or f.pad["lock"].held
    want_beam = 1.0 if raging else 0.0
    st["beam_amt"] += (want_beam - st["beam_amt"]) * (1.0 - np.exp(-beats / (0.25 if want_beam > st["beam_amt"] else 1.8)))
    beam_amt = st["beam_amt"]
    talk = 1.0 - beam_amt

    # Pre-drop silence across the desert: tighten to just the two winking mirrors in the last 8 beats!
    pre_drop = (s.togo < 8.0) and (not raging) and (s.since > 4.0)
    squeeze = float(np.clip((s.togo - 0.5) / 7.5, 0.18, 1.0)) if pre_drop else 1.0

    x, y, z = st["x"], st["y"], st["z"]
    depth = st["depth"]
    dn = st["drop_num"]
    act = (s.scene + max(0, dn - 1)) % 4
    kick_env = float(np.exp(-st["kick"] / 0.55)) if st["kick"] < 2.2 else 0.0
    snare_env = float(np.exp(-st["snare"] / 0.50)) if st["snare"] < 2.0 else 0.0

    # --- 1. THE DESERT WORLD: wide flat of hot ochre sand & faded desert sky ---
    if mirage_k > 0.02:
        lr = st["low_rails"]
        tr = st["top_rails"]
        shimmer_s = 0.68 + 0.32 * np.sin(4.2 * x[lr] - 1.6 * st["clock"] + 2.5 * z[lr])
        shimmer_k = 0.70 + 0.30 * np.sin(3.1 * x[tr] + 1.1 * st["clock"])
        env_w = mirage_k * alive * (0.58 * squeeze if talk > 0.5 else 0.85)
        add(rgb, c["sand"], shimmer_s * (0.42 + 0.38 * bass + 0.25 * kick_env * s.drive) * env_w * depth[lr], lr)
        add(rgb, c["sky"], shimmer_k * (0.34 + 0.24 * bass + 0.22 * snare_env * s.drive) * env_w * depth[tr], tr)

    # --- 2. BEFORE THE DROP: HELIOGRAPH CONVERSATION (two points talking across the desert) ---
    if talk > 0.02:
        tight = 1.0 - squeeze if pre_drop else min(0.75, s.opened / 48.0)
        # Speed up the Morse dialogue slightly as the build closes in
        p8 = (st["clock"] * (1.0 + 0.5 * tight)) % 8.0
        call = max(morse_env(p8), 1.0 if st["morse_pad"] < 0.75 else 0.0)
        # Answer stays silent in the very opening ("Nothing."), then answers back in the gaps!
        can_answer = (s.opened >= 12) or (s.drops > 0) or pre_drop or (s.drive > 0.35)
        ans = answer_env(p8, tight) if can_answer else 0.0

        # Top-front-right mirror (corner 7): stark hard white wink + brief angled beam flare
        mir_r = (0.32 + 0.36 * call + 0.14 * kick_env * s.drive) * beam_k
        mir_m = np.clip(1.0 - st["mir_d"] / mir_r, 0.0, 1.0)
        mir_pwr = (0.28 + 0.95 * call) * talk * alive
        add(rgb, c["mirror"], mir_m * mir_pwr, st["mir_near"])
        if call > 0.2:
            # Directed flash slashing briefly down the right front post & top-front rail from corner 7
            slash = np.clip(1.0 - st["diag_f1"] / (0.14 * beam_k), 0.0, 1.0) * (z > 0.3) * ((x > 0.15) | (y > 0.15))
            add(rgb, c["sunbeam"], slash * call * 0.72 * talk * alive * (0.45 + 0.55 * squeeze))

        # Distant answer pinprick at furthest rear corner (0) + crisp cyan relay glint on bottom-front-left (1)
        if ans > 0.05 or tight > 0.3:
            ans_r = (0.24 + 0.32 * ans) * beam_k
            ans_pwr = (0.18 + 0.95 * ans) * talk * alive
            add(rgb, c["answer"], np.clip(1.0 - st["far_d"] / ans_r, 0.0, 1.0) * ans_pwr, st["far_near"])
            add(rgb, c["answer"], np.clip(1.0 - st["fl_d"] / (ans_r * 0.95), 0.0, 1.0) * ans_pwr * 0.90, st["fl_near"])
            add(rgb, c["mirror"], np.clip(1.0 - st["fl_d"] / (ans_r * 0.40), 0.0, 1.0) * ans * talk * alive, st["fl_near"])

        # During intense drum sections outside chorus (e.g. 66.6s Up 1 or 131-142s loud Down!), make drums hit hard!
        if s.drive > 0.45 and not pre_drop:
            # Kick fires a sharp gold-sand pulse across the front posts & bottom rail
            if kick_env > 0.08:
                fp = st["front_posts"]
                k_y = 1.0 - 2.0 * (1.0 - kick_env)
                k_bar = np.clip(1.0 - np.abs(y[fp] - k_y) / 0.28, 0.0, 1.0)
                add(rgb, c["sunbeam"], k_bar * kick_env * s.drive * talk * alive * 0.92, fp)
            # Snare cracks a turquoise-white reflection across the opposite front post & top rail
            if snare_env > 0.06:
                glint = (np.abs(x - st["snare_flip"] * 0.65) < 0.38) & (z > 0.30) & (np.abs(y) > 0.15)
                add(rgb, c["answer"], glint.astype(np.float32) * snare_env * s.drive * talk * alive * 0.85)

    # --- 3. THE DROP: FULL SUN — BLINDING BEAM BAR JOINING THE CORNERS ---
    if beam_amt > 0.02:
        st["sweep"] += beats * way * (0.48 + 0.42 * bass)
        bw = (0.20 + 0.08 * bass + 0.08 * kick_env) * beam_k
        pwr = beam_amt * alive * st["front_w"]

        # Both anchor mirrors wide open & blazing!
        open_r = (0.52 + 0.18 * kick_env + 0.12 * bass) * beam_k
        add(rgb, c["sunbeam"], np.clip(1.0 - st["mir_d"] / open_r, 0.0, 1.0) * 1.05 * beam_amt * alive, st["mir_near"])
        add(rgb, c["mirror"], np.clip(1.0 - st["mir_d"] / (open_r * 0.52), 0.0, 1.0) * 1.10 * beam_amt * alive, st["mir_near"])
        add(rgb, c["answer"], np.clip(1.0 - st["fl_d"] / open_r, 0.0, 1.0) * 1.00 * beam_amt * alive, st["fl_near"])
        add(rgb, c["mirror"], np.clip(1.0 - st["fl_d"] / (open_r * 0.48), 0.0, 1.0) * 1.05 * beam_amt * alive, st["fl_near"])
        add(rgb, c["answer"], np.clip(1.0 - st["far_d"] / (open_r * 0.85), 0.0, 1.0) * 0.85 * beam_amt * alive, st["far_near"])

        if act == 0:
            # Drop 1 Signature: ONE blinding bar joining top-front-right (7) straight across to bottom-left (1 & 0)!
            # Wide diagonal searchlight wedge + 3D diagonal tube + rapid optical pulse racing from mirror 7 to 1!
            bar = np.maximum(
                np.clip(1.0 - st["diag_f1"] / (bw * 1.45), 0.0, 1.0) * (z > 0.15),
                np.clip(1.0 - st["diag3_d"] / (bw * 1.65), 0.0, 1.0),
            )
            core = np.clip(1.0 - st["diag_f1"] / (bw * 0.55), 0.0, 1.0) * (z > 0.25)
            # Continuous blazing optical beam bridge tracing the front wireframe from corner 7 to corner 1
            ff = st["front_frame"]
            bridge_wave = np.clip(np.sin(6.5 * st["diag_prog"][ff] - 5.2 * st["clock"]) * 1.6 + 0.35, 0.0, 1.0)
            bolt_p = 1.0 - kick_env
            bolt = np.clip(1.0 - np.abs(st["diag_prog"][ff] - bolt_p) / 0.26, 0.0, 1.0) * kick_env
            add(rgb, c["sunbeam"], bar * (0.90 + 0.30 * bass) * pwr)
            add(rgb, c["sunbeam"], bridge_wave * (0.42 + 0.38 * bass) * beam_amt * alive, ff)
            add(rgb, c["mirror"], core * 0.85 * pwr)
            add(rgb, c["mirror"], bolt * 1.05 * beam_amt * alive, ff)
            # Blazing 45-degree corner diagonals lock the visual laser line!
            add(rgb, c["mirror"], np.full(st["front_diag"].size, (0.65 + 0.35 * kick_env) * beam_amt * alive, np.float32), st["front_diag"])
        elif act == 1:
            # Drop 2 Signature: CROSSED HELIOGRAPHS — twin gold & turquoise beams forming a blazing X-prism!
            b1 = np.clip(1.0 - st["diag_f1"] / (bw * 1.35), 0.0, 1.0)
            b2 = np.clip(1.0 - st["diag_f2"] / (bw * 1.35), 0.0, 1.0)
            add(rgb, c["sunbeam"], b1 * (0.92 + 0.30 * kick_env) * pwr)
            add(rgb, c["answer"], b2 * (0.90 + 0.30 * snare_env) * pwr)
            add(rgb, c["mirror"], (b1 * b2 * 1.25) * pwr)
            # Also light the secondary cross corners (top-front-left 3 & bottom-front-right 5)
            add(rgb, c["answer"], np.clip(1.0 - st["tl_d"] / (open_r * 0.90), 0.0, 1.0) * 0.95 * beam_amt * alive, st["tl_near"])
            add(rgb, c["sunbeam"], np.clip(1.0 - st["br_d"] / (open_r * 0.90), 0.0, 1.0) * 0.95 * beam_amt * alive, st["br_near"])
            # Cross-beam pulse sweeping vertically up/down front posts
            fp = st["front_posts"]
            cy = float(np.sin(st["clock"] * np.pi / 2.0)) * 0.85
            c_bar = np.clip(1.0 - np.abs(y[fp] - cy) / 0.28, 0.0, 1.0)
            add(rgb, c["mirror"], c_bar * (0.55 + 0.45 * kick_env) * beam_amt * alive, fp)
        elif act == 2:
            # Drop 3 Signature: ROTATING HELIOGRAPH PLANE — razor-sharp sunlight & turquoise planes pivoting cleanly through the cube!
            ang = st["sweep"] * 1.10 + 0.45
            ca, sa = float(np.cos(ang)), float(np.sin(ang))
            plane1 = np.abs(ca * x + sa * y - 0.16 * z)
            plane2 = np.abs(-sa * x + ca * y + 0.16 * z)
            s1 = np.clip(1.0 - plane1 / (bw * 1.25), 0.0, 1.0)
            s2 = np.clip(1.0 - plane2 / (bw * 0.95), 0.0, 1.0)
            add(rgb, c["sunbeam"], s1 * (0.96 + 0.28 * bass) * pwr)
            add(rgb, c["answer"], s2 * (0.82 + 0.35 * kick_env) * pwr)
            add(rgb, c["mirror"], np.clip(1.0 - plane1 / (bw * 0.42), 0.0, 1.0) * 0.85 * pwr)
        else:
            # Drop 4 Signature: TELEGRAPH BARRAGE — alternating gold & turquoise horizontal/vertical laser bars on the beat!
            pick = (st["beat_n"] // 2) % 2 == 0
            b_main = np.clip(1.0 - st["diag_f1"] / (bw * 1.15), 0.0, 1.0)
            stripe = np.clip(np.sin(4.8 * (y if pick else x) - 3.5 * st["clock"]) * 2.0 - 0.35, 0.0, 1.0) * (z > 0.2)
            add(rgb, c["sunbeam"] if pick else c["answer"], b_main * 0.95 * pwr)
            add(rgb, c["answer"] if pick else c["sunbeam"], stripe * (0.78 + 0.38 * kick_env) * pwr)

        # Snare counter-flash: crisp cyan-white flash across the front posts!
        if snare_env > 0.06:
            fp = st["front_posts"]
            sn_m = np.where(x[fp] * st["snare_flip"] > 0, 1.0, 0.25).astype(np.float32)
            add(rgb, c["answer"], sn_m * snare_env * 0.85 * beam_amt * alive, fp)

        # Subtle mirror glint sparks on hats
        if ear.air > 0.34:
            sp = ((st["grain"] + 0.43 * int(st["clock"] * 2)) % 1.0 < 0.008 * ear.air) & (z > 0.15)
            add(rgb, c["mirror"], sp.astype(np.float32) * 0.85 * beam_amt * alive)

    # --- 4. DROP SLAM & MORSE PAD BURST ---
    for age, strength, col in ((st["slam"], 1.0, c["sunbeam"]), (st["morse_pad"], 0.85, c["mirror"])):
        if age < 1.8:
            fade = float(np.clip(1.0 - age / 1.8, 0.0, 1.0))
            wave_p = min(1.1, age * 0.95)
            wave = np.clip(1.0 - np.abs(st["diag_prog"] - wave_p) / 0.22, 0.0, 1.0) * fade
            add(rgb, col, wave * strength * 1.05 * alive * st["front_w"])
            if age < 0.5:
                add(rgb, c["mirror"], np.clip(1.0 - st["diag_f1"] / 0.24, 0.0, 1.0) * (z > 0.2) * (1.0 - age / 0.5) * strength * alive)

    # Fade background before drops (hero Morse packets & mirror beacon stay last!)
    rgb *= s.light * (1.0 - 0.25 * h.shine * (0.28 if raging else 0.60))

    # --- 5. THE HERO: TELEGRAPH SIGNAL PACKETS & STAB FLASHES RACING ALONG THE FRONT EDGES ---
    for pkt in st["packets"]:
        pkt[1] += beats * (0.95 if raging else 0.62)
    st["packets"] = [pkt for pkt in st["packets"] if pkt[1] < 1.08]

    for r_idx, pos, strength, is_call in st["packets"]:
        led, along = (st["routes_call"] if is_call else st["routes_ans"])[r_idx]
        rad = (0.10 + 0.06 * st["stab_flare"]) * f.size
        seg = np.clip(1.0 - np.abs(along - pos) / rad, 0.0, 1.0)
        col = c["mirror"] if is_call else c["answer"]
        add(rgb, col, seg * strength * alive * s.hero_light * 1.05, led)

    # Always keep a crisp mirror glint on top-front-right during hero stabs so the melody reads note-for-note!
    if st["stab_flare"] > 0.08:
        mir_hit = np.clip(1.0 - st["mir_d"] / (0.34 + 0.20 * st["stab_flare"]), 0.0, 1.0)
        add(rgb, c["mirror"], mir_hit * st["stab_flare"] * alive * s.hero_light, st["mir_near"])

    f.light("morse", c["mirror"], 0.25 + 0.75 * max(0.0, 1.0 - st["morse_pad"] / 1.8))
    f.light("lock", c["sunbeam"], 0.25 + 0.75 * beam_amt)
