"""SOS on an empty beach. In the dark intro only the single front floor edge is lit: three dots, three dashes,
three dots laid cleanly in pale driftwood, gently scattered by each incoming cold-sea tide and patiently slid
back into place while a tiny distant ship's speck glides across the top rail and misses it.

At the drop the whole signal pyre goes up in roaring tangerine flame leaping up the front posts, and the ship's
warm-white halogen lamp answers from the roof in bold rhythmic Morse beams synced to the vocal lead. Across
8-bar acts the rescue shifts from blazing pyre and lamp replies to sweeping searchlight cones, call-and-response
beach signals, and converging twin rescue lamps on the second drop."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Alive", "artist": "Mind Vortex", "bpm": 173.0, "seconds": 213}
SWATCHES = {
    "wood": "#d8c4a0",
    "tide": "#18627a",
    "pyre": "#ff6200",
    "ember": "#cc2200",
    "lamp": "#fff2be",
}
KNOBS = {
    "pyre": Knob(1.0, 0.3, 1.5),
    "lamp": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "flare": Pad("fire", "pyre"),
    "answer": Pad("hold", "lamp"),
}
TAU = 2 * np.pi
# Exact SOS Morse layout along front floor x in [-1.2, +1.2]: (center_x, half_width)
SOS_MARKS = (
    (-1.06, 0.048), (-0.86, 0.048), (-0.66, 0.048),  # S: dot dot dot
    (-0.34, 0.110), (0.00, 0.110), (0.34, 0.110),    # O: dash dash dash
    (0.66, 0.048), (0.86, 0.048), (1.06, 0.048),     # S: dot dot dot
)
# Deterministic scatter offsets when the tide washes over the driftwood
TIDE_SCATTER = (0.09, -0.11, 0.07, -0.08, 0.12, -0.07, 0.10, -0.09, 0.06)


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        rgb[idx] += tone * much[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    beach = np.flatnonzero((y < -1.04) & (z > 0.70))
    sky = np.flatnonzero((y > 1.04) & (z > 0.70))
    side_floor = np.flatnonzero((y < -1.04) & (z <= 0.70) & (z > -0.65))
    side_sky = np.flatnonzero((y > 1.04) & (z <= 0.70) & (z > -0.35))
    front_posts = np.flatnonzero(cube.posts & (z > 0.20))
    back_posts = np.flatnonzero(cube.posts & (z < -0.20))
    front_corners = np.flatnonzero(cube.corners & (z > 0.20))
    return {
        "hero": Hero("voice", 320, 1150),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "beach": beach,
        "sky": sky,
        "side_floor": side_floor,
        "side_sky": side_sky,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "front_corners": front_corners,
        "bx": x[beach],
        "sx": x[sky],
        "fpy": ((y[front_posts] + 1.3) / 2.6).astype(np.float32),
        "fpx": x[front_posts],
        "fpl": (at.lane[front_posts] * TAU).astype(np.float32),
        "bpy": ((y[back_posts] + 1.3) / 2.6).astype(np.float32),
        "bpl": (at.lane[back_posts] * TAU).astype(np.float32),
        "fc_y": y[front_corners],
        "clock": 0.0,
        "ship_u": 0.15,
        "pyre_lit": 0.0,
        "roar": 0.0,
        "kick_age": 9.0,
        "snare_age": 9.0,
        "note_age": 9.0,
        "pitch": 0.5,
        "bass": 0.0,
        "flare_age": 9.0,
        "burst_age": 9.0,
        "rms": 0.0,
        "rms_peak": 0.22,
        "calm_beats": 0.0,
        "big_drops": 0,
        "began": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st.update(clock=0.0, ship_u=0.15, pyre_lit=0.0, roar=0.0, kick_age=9.0, snare_age=9.0,
                  note_age=9.0, bass=0.0, flare_age=9.0, burst_age=9.0, rms=0.0, rms_peak=0.22,
                  calm_beats=0.0, big_drops=0, began=0)

    alive = min(1.0, 0.16 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["kick_age"] += beats
    st["snare_age"] += beats
    st["note_age"] += beats
    st["flare_age"] += beats
    st["burst_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    # Raw waveform RMS to catch the massive full-power DnB drops (46.8s & 157.8s) in addition to Chorus (24.6s)
    wave = f.audio.wave
    if wave is not None and len(wave) >= 32:
        mono = np.asarray(wave, np.float32).mean(axis=1)
        raw_rms = float(np.sqrt(np.mean(mono * mono)))
    else:
        raw_rms = float(f.audio.level) * 0.28
    st["rms"] += (raw_rms - st["rms"]) * (1.0 - np.exp(-dt / (0.12 if raw_rms > st["rms"] else 0.45)))
    st["rms_peak"] = max(st["rms_peak"] * np.exp(-dt / 180.0), st["rms"], 0.24)
    in_intro = bool(f.track and f.track.phrase and f.track.phrase.kind == "intro")
    # Stay strictly on the empty beach during the intro; roar immediately whenever full-power DnB plays
    # (works from any cue point, even jumping straight into Verse 1 / Bridge at 46s-96s!)
    allow_roar = (not in_intro) and (s.drops > 0 or s.opened >= 4 or st["rms"] > 0.22)
    full_power = allow_roar and (st["rms"] > max(0.19, 0.72 * st["rms_peak"])) and (ear.rumble > 0.30 or ear.drive > 0.48)

    if not full_power:
        st["calm_beats"] += beats
    else:
        if st["calm_beats"] > 12.0 and (ear.drop or ear.kick or ear.beat):
            st["big_drops"] += 1
            st["began"] = ear.beats
            st["burst_age"] = 0.0
            st["flare_age"] = 0.0
            st["calm_beats"] = 0.0
        else:
            st["calm_beats"] = max(0.0, st["calm_beats"] - beats * 0.5)

    if s.drop:
        st["burst_age"] = 0.0
        st["flare_age"] = 0.0
        st["began"] = ear.beats
        st["pyre_lit"] = 1.0
        st["roar"] = 0.80

    # Hold & dim cleanly in the last 6-8 beats before a drop so ignition jumps dramatically brighter!
    d_in = f.drop_in(2.8)
    tighten = 0.0
    if s.togo < 8.0 and s.since > 4.0:
        tighten = float(np.clip(1.0 - s.togo / 8.0, 0.0, 1.0))
    elif allow_roar and d_in is not None and d_in < 2.4 and st["burst_age"] > 16.0:
        tighten = float(np.clip(1.0 - d_in / 2.4, 0.0, 1.0))

    # Empty beach in intro & calm breakdowns; roaring tangerine pyre & answering lamp on drops & full-power!
    ignited = (
        (not in_intro)
        and ((s.drops > 0 and (s.storm > 0.35 or s.since < 28.0) and s.calm < 7.0) or full_power)
        and (tighten < 0.45)
    )
    pyre_goal = 1.0 if ignited else 0.0
    roar_goal = 1.0 if (full_power and tighten < 0.45) else (0.78 if ignited else 0.0)
    st["pyre_lit"] += (pyre_goal - st["pyre_lit"]) * (1.0 - np.exp(-beats / (0.20 if pyre_goal > st["pyre_lit"] else 2.2)))
    st["roar"] += (roar_goal - st["roar"]) * (1.0 - np.exp(-beats / (0.25 if roar_goal > st["roar"] else 2.0)))
    lit = st["pyre_lit"]
    roar = st["roar"]

    if ear.kick and (s.drive > 0.25 or lit > 0.3):
        st["kick_age"] = 0.0
    if ear.snap and (s.drive > 0.25 or lit > 0.3):
        st["snare_age"] = 0.0
    if h.note:
        st["note_age"] = 0.0
        st["pitch"] = h.pitch

    if f.pad["flare"].pressed:
        st["flare_age"] = 0.0

    pyre_k = f.knob["pyre"]
    lamp_k = f.knob["lamp"]
    hold_answer = f.pad["answer"].held

    kick_env = np.exp(-st["kick_age"] / 0.48)
    snare_env = np.exp(-st["snare_age"] / 0.50)
    note_env = np.exp(-st["note_age"] / 0.55)
    hold_dim = 1.0 - 0.55 * tighten

    scene = max(0, (ear.beats - st["began"]) // 32)
    second = st["big_drops"] >= 2
    act = (scene + (3 if second else 0)) % 4

    xyz, x, y, z = st["xyz"], st["x"], st["y"], st["z"]

    # =========================================================================
    # 1. THE BEACH: PALE DRIFTWOOD "S O S" REARRANGED BY TIDE -> TANGERINE PYRE!
    # =========================================================================
    bx = st["bx"]
    # Tide washes in every 16 beats when calm, gently scattering driftwood, then patiently slid back!
    tide_cycle = (st["clock"] / 16.0) % 1.0
    # Tide peaks around phase 0.30..0.48, scatter peaks right after and slides cleanly back to 0 by 0.85
    tide_in = float(np.clip(1.0 - abs(tide_cycle - 0.36) / 0.14, 0.0, 1.0)) * (1.0 - lit)
    scatter_amt = float(np.clip(1.0 - abs(tide_cycle - 0.52) / 0.28, 0.0, 1.0)) * (1.0 - lit)

    sos = np.zeros(bx.size, np.float32)
    for (cx, hw), off in zip(SOS_MARKS, TIDE_SCATTER):
        pos = cx + off * scatter_amt
        # When pyre ignites, driftwood symbols swell slightly with flame
        w_eff = hw * (1.0 + 0.28 * lit * pyre_k)
        sos = np.maximum(sos, np.clip((w_eff - np.abs(bx - pos)) * 34.0, 0.0, 1.0))

    # Before drop: pale sun-bleached driftwood on ONE single floor edge in all that dark!
    if lit < 0.96:
        beach_w = (1.0 - lit) * alive * hold_dim
        wood_lvl = (0.72 + 0.28 * note_env + 0.18 * h.level) * beach_w
        paint(rgb, c["wood"], sos * wood_lvl, st["beach"])
        # Cold sea tide washing softly across the driftwood & lapping the side shore
        if tide_in > 0.02:
            tide_front = -1.3 + 2.6 * ((tide_cycle - 0.22) / 0.28)
            foam = np.clip((0.55 - np.abs(bx - tide_front)) * 4.5, 0.0, 1.0)
            paint(rgb, c["tide"], foam * tide_in * 0.85 * beach_w, st["beach"])
        # Subtle moonlit sea-line shimmer along the side shore edges near the beach
        shore_w = np.clip((z[st["side_floor"]] + 0.15) / 0.85, 0.0, 1.0)
        ripple = 0.45 + 0.55 * np.sin(z[st["side_floor"]] * 5.0 - st["clock"] * 1.4)
        paint(rgb, c["tide"], shore_w * ripple * (0.28 + 0.30 * tide_in) * beach_w, st["side_floor"])

    # At the drop: the driftwood pyre CATCHES FIRE TANGERINE!
    if lit > 0.03:
        fire_w = lit * alive * hold_dim
        # Roaring tangerine SOS pyre along the front beach, flickering organically with bass & kick
        flick = 0.76 + 0.24 * np.sin(bx * 7.5 - st["clock"] * 4.2)
        base_fire = np.maximum(sos * (0.95 + 0.35 * kick_env), (0.42 + 0.48 * roar * st["bass"]) * flick)
        paint(rgb, c["ember"], base_fire * 0.65 * fire_w * pyre_k, st["beach"])
        paint(rgb, c["pyre"], base_fire * (0.95 + 0.35 * kick_env) * fire_w * pyre_k, st["beach"])
        # Warm firelight spilling onto the side floor rails from the roaring bonfire
        sf_w = np.clip((z[st["side_floor"]] + 0.65) / 1.35, 0.0, 1.0)
        paint(rgb, c["ember"], sf_w * (0.55 + 0.48 * st["bass"]) * max(0.55, roar) * fire_w * pyre_k, st["side_floor"])
        paint(rgb, c["pyre"], sf_w * (0.45 + 0.45 * kick_env) * roar * fire_w * pyre_k, st["side_floor"])
        # Warm halogen spill along the side roof rails near the answering ship's lamp
        ss_w = np.clip((z[st["side_sky"]] + 0.35) / 1.05, 0.0, 1.0)
        paint(rgb, c["lamp"], ss_w * (0.35 + 0.45 * max(snare_env, note_env)) * max(0.55, roar) * fire_w * lamp_k, st["side_sky"])

    # =========================================================================
    # 2. THE SIGNAL PYRE FLAMES LEAPING UP THE POSTS (DROP & FULL POWER!)
    # =========================================================================
    if lit > 0.04:
        go = lit * alive * hold_dim
        fpy = st["fpy"]
        fpl = st["fpl"]
        # Ragged licking tangerine flame tongues climbing the two front posts!
        lick = 0.14 * np.sin(fpl * 3.0 + st["clock"] * 3.6) + 0.10 * np.sin(fpy * 10.0 - st["clock"] * 5.2)
        flame_h = (0.50 + 0.45 * roar + 0.24 * kick_env + 0.16 * st["bass"]) * pyre_k + lick
        if act == 2:
            # Call & response: alternate taller left/right flame columns every 2 bars
            left_hot = (ear.beats // 8 % 2 == 0)
            side_boost = np.where((st["fpx"] < 0) == left_hot, 0.26, -0.22).astype(np.float32)
            flame_h = flame_h + side_boost
        in_flame = np.clip((flame_h - fpy) * 10.0, 0.0, 1.0)
        heat = np.clip(1.18 - fpy / np.maximum(flame_h, 0.15), 0.0, 1.0)
        paint(rgb, c["ember"], in_flame * (1.0 - 0.45 * heat) * 0.95 * go, st["front_posts"])
        paint(rgb, c["pyre"], in_flame * heat * 1.18 * go, st["front_posts"])
        # Rising ember sparks shooting up the front posts above the flame tips on hats/roar
        spark_y = (fpy - st["clock"] * 0.55 + fpl * 0.16) % 0.38
        sparks = np.clip((0.038 - spark_y) * 38.0, 0.0, 1.0) * (fpy > flame_h - 0.1) * (fpy < flame_h + 0.48)
        paint(rgb, c["lamp"], sparks * (0.55 + 0.55 * ear.air) * max(0.5, roar) * go, st["front_posts"])

        # Back-post ember flames licking low during full-power roar for bold 3D bonfire depth
        if roar > 0.35:
            b_h = (0.36 + 0.28 * kick_env + (0.16 if (act == 3 or second) else 0.0)) * pyre_k + 0.12 * np.sin(st["bpl"] * 2.0 + st["clock"] * 3.0)
            b_flame = np.clip((b_h - st["bpy"]) * 10.0, 0.0, 1.0)
            paint(rgb, c["ember"], b_flame * 0.72 * roar * go, st["back_posts"])

        # Act 1: Ship's sweeping halogen searchlight cone slicing across the front face & side rails!
        if act == 1:
            ang = 0.65 * np.sin(st["clock"] * np.pi / 4.0)
            beam = inside(slab(turned(xyz, ang, 0.20, 0.85 + 0.55 * np.cos(st["clock"] * np.pi / 4.0)), 0.14 * lamp_k)) * (z > -0.15)
            paint(rgb, c["lamp"], beam * (0.72 + 0.45 * note_env) * max(0.65, roar) * go)

        # Front bottom corners glow hot ember-tangerine on kicks; top front corners catch lamp flashes on snares
        bot_c = (st["fc_y"] < 0.0).astype(np.float32)
        paint(rgb, c["pyre"], bot_c * (0.62 + 0.48 * kick_env) * go, st["front_corners"])

    # Distress flare pad (or drop ignition): a blazing tangerine flare rockets up both front posts!
    if st["flare_age"] < 2.2:
        fa = st["flare_age"]
        fy = min(1.0, fa * 0.95)
        head = np.clip((0.16 - np.abs(st["fpy"] - fy)) * 16.0, 0.0, 1.0) * (1.0 - fa / 2.2)
        paint(rgb, c["lamp"], head * 1.15 * alive, st["front_posts"])
        paint(rgb, c["pyre"], np.clip((0.35 - np.abs(st["fpy"] - fy)) * 8.0, 0.0, 1.0) * (1.0 - fa / 2.2) * 0.85 * alive, st["front_posts"])

    rgb *= s.light

    # =========================================================================
    # 3. HERO LAYER: DISTANT SHIP'S SPECK (MISSES SOS) -> ANSWERING HALOGEN LAMP!
    # =========================================================================
    sx = st["sx"]
    hero_w = s.hero_light * alive * lamp_k

    # Advance ship smoothly across the dark top horizon edge (slow & lonely before drop)
    st["ship_u"] = (st["ship_u"] + beats * (0.045 if lit < 0.5 else 0.095) * way) % 1.0
    if lit < 0.45 and not hold_answer:
        # Lonely tiny distant ship speck gliding across the top edge and missing the SOS
        ship_x = -1.25 + 2.50 * st["ship_u"]
        # Fade gently at the far edges as it sails past into the dark
        edge_vis = float(np.sin(st["ship_u"] * np.pi))
        speck = np.clip((0.085 - np.abs(sx - ship_x)) * 28.0, 0.0, 1.0) * (0.55 + 0.45 * edge_vis)
        paint(rgb, c["lamp"], speck * (0.72 + 0.35 * note_env) * hero_w, st["sky"])
    else:
        # THE SHIP'S LAMP ANSWERS! Bold warm-white halogen Morse replies on the top front edge!
        ans_w = max(lit, 1.0 if hold_answer else 0.0) * hero_w
        # Rhythmic Morse answer blocks synced to vocal/lead notes & snares (zero harsh strobing!)
        lamp_pulse = 0.48 + 0.52 * max(note_env, snare_env, 0.7 * h.level)
        if act == 3 or second:
            # Second drop: TWIN rescue lamps converging from both sides of the top rail!
            sep = 0.25 + 0.82 * abs(np.cos(st["clock"] * np.pi / 8.0))
            w_beam = (0.28 + 0.16 * max(note_env, kick_env)) * lamp_k
            twin = np.maximum(
                np.clip((w_beam - np.abs(sx - sep)) * 18.0, 0.0, 1.0),
                np.clip((w_beam - np.abs(sx + sep)) * 18.0, 0.0, 1.0),
            )
            paint(rgb, c["lamp"], twin * (0.85 + 0.35 * lamp_pulse) * ans_w, st["sky"])
        else:
            # Answering Morse signal lamp centered/tracking on top front rail, flashing SOS dashes back!
            lamp_x = 0.55 * np.sin(st["clock"] * np.pi / 8.0 + (st["pitch"] - 0.5) * 1.2)
            # Three crisp answering signal bars around lamp_x (dot-dash-dot rescue reply!)
            reply = np.maximum(
                np.clip((0.24 * lamp_k - np.abs(sx - lamp_x)) * 20.0, 0.0, 1.0),
                np.maximum(
                    np.clip((0.10 * lamp_k - np.abs(sx - (lamp_x - 0.44))) * 24.0, 0.0, 1.0),
                    np.clip((0.10 * lamp_k - np.abs(sx - (lamp_x + 0.44))) * 24.0, 0.0, 1.0),
                ),
            )
            if act == 2:
                # Call & response: answer from the opposite side of the burning beach!
                right_ans = (ear.beats // 8 % 2 == 0)
                gate = ((sx > 0.0) == right_ans).astype(np.float32)
                reply = np.maximum(reply * 0.45, gate * np.clip((0.75 - np.abs(np.abs(sx) - 0.65)) * 14.0, 0.0, 1.0))
            paint(rgb, c["lamp"], reply * (0.82 + 0.42 * lamp_pulse) * ans_w, st["sky"])

        # Top front corners glint halogen-white on snare/vocal answers
        if max(snare_env, note_env) > 0.18:
            top_c = (st["fc_y"] > 0.0).astype(np.float32)
            paint(rgb, c["lamp"], top_c * max(snare_env, note_env) * 0.85 * ans_w, st["front_corners"])

    # Drop ignition flash: a warm halogen-and-tangerine horizon burst right when the lamp first answers
    if st["burst_age"] < 1.6:
        ba = st["burst_age"]
        br = 0.25 + 1.45 * ba
        b_ring = np.clip((0.22 - np.abs(np.abs(sx) - br)) * 16.0, 0.0, 1.0) * (1.0 - ba / 1.6)
        paint(rgb, c["lamp"], b_ring * 1.15 * alive, st["sky"])

    f.light("flare", c["pyre"], 0.25 + 0.75 * max(0.0, 1.0 - st["flare_age"] / 2.2))
    f.light("answer", c["lamp"], 0.25 + 0.75 * (1.0 if hold_answer else lit))
