"""Two halves of a sandstone arch built out from opposite walls, locking together at the keystone.

In the intro and breakdown, carved sandstone and burnt-ochre blocks with crisp dark mortar joints
land alternately on the left and right halves of the front face—climbing the posts and
cantilevering outward along the top rail over an empty central gap—cradled by green timber props
along the floor and depth struts. Before a drop both halves reach the edge of the keystone gap and
hold still in tension. At the drop a blazing molten-gold keystone slams into top-centre, kicking
the green timber props backward off the frame as twin warm-gold thrust waves pour symmetrically out
of the keystone, down both posts and into the pillar plinths, leaving an open archway beneath. Kicks
drive golden load waves down the arch, snares hammer counter-thrust locks inward along the depth
buttresses, bass swells the ochre foundation plinths, and the euphoric lead riff lights individual
voussoir stones in pitch order. Scenes expand into crossed side thrusts, alternating stone cascades
and seismic buttress rings; the second drop locks a counter-phase molten-gold rear vault.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Together - DC Breaks RMX",
    "artist": "Disaszt",
    "bpm": 173.0,
    "seconds": 266,
}
SWATCHES = {
    "sandstone": "#ea8024",
    "ochre": "#a8380a",
    "timber": "#2ad456",
    "gold": "#ffe030",
    "spark": "#fff6cc",
}
KNOBS = {
    "thrust": Knob(1.0, 0.3, 1.8),
    "stones": Knob(1.0, 0.4, 1.5),
}
PADS = {
    "keystone": Pad("fire", "gold"),
    "props": Pad("hold", "timber"),
}


def paint(rgb, tone, much, where=None):
    lit = np.flatnonzero(much > 0.008)
    if not lit.size:
        return
    idx = lit if where is None else where[lit]
    rgb[idx] += much[lit].astype(np.float32)[:, None] * tone


def arch_distance(x, y, is_post):
    """Symmetric distance 0..4 along a vertical face arch: 0 top-centre keystone, 1 top corners, 3 bottom corners, 4 bottom-centre."""
    s = np.empty_like(x, dtype=np.float32)
    top = (~is_post) & (y >= 0.0)
    bot = (~is_post) & (y < 0.0)
    s[top] = np.abs(x[top])
    s[is_post] = 1.0 + (1.0 - y[is_post])
    s[bot] = 3.0 + (1.0 - np.abs(x[bot]))
    return s


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]

    front = np.flatnonzero(z > 0.72)
    back = np.flatnonzero(z < -0.72)
    side = np.flatnonzero(np.abs(x) > 0.72)
    depth = np.flatnonzero(np.abs(z) <= 0.76)
    depth_bot = np.flatnonzero((np.abs(z) <= 0.76) & (y < -0.5))
    depth_top = np.flatnonzero((np.abs(z) <= 0.76) & (y > 0.5))
    ffloor = np.flatnonzero((~at.post) & (z > 0.72) & (y < -0.78))
    floor = np.flatnonzero((~at.post) & (y < -0.78))
    fbot_corners = np.flatnonzero(at.corner & (z > 0.5) & (y < -0.5))

    s_front = arch_distance(x[front], y[front], at.post[front])
    s_back = arch_distance(x[back], y[back], at.post[back])
    s_side = arch_distance(z[side], y[side], at.post[side])

    # Chunky mortared stone blocks with clear dark mortar joints between blocks
    bf_u = s_front * 4.0
    bf_id = np.floor(bf_u).astype(np.int32)
    bf_mortar = np.clip((0.30 - np.abs((bf_u % 1.0) - 0.5)) * 18.0, 0.0, 1.0).astype(np.float32)

    bb_u = s_back * 4.0
    bb_id = np.floor(bb_u).astype(np.int32)
    bb_mortar = np.clip((0.28 - np.abs((bb_u % 1.0) - 0.5)) * 18.0, 0.0, 1.0).astype(np.float32)

    return {
        "hero": Hero("lead", 380, 1300),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "front": front,
        "back": back,
        "side": side,
        "depth": depth,
        "depth_bot": depth_bot,
        "depth_top": depth_top,
        "ffloor": ffloor,
        "floor": floor,
        "fbot_corners": fbot_corners,
        "s_front": s_front,
        "s_back": s_back,
        "s_side": s_side,
        "bf_id": bf_id,
        "bf_mortar": bf_mortar,
        "bb_id": bb_id,
        "bb_mortar": bb_mortar,
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "lead_glow": 0.0,
        "lead_s": 1.0,
        "left_reach": 0.55,
        "right_reach": 0.55,
        "last_land": 9.0,
        "land_side": -1,
        "slam": 9.0,
        "slam_cd": 0.0,
        "kick_away": 9.0,
        "locked": 0.0,
        "beat_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, kick=9.0, snap=9.0, bass=0.0, lead_glow=0.0,
            left_reach=0.55, right_reach=0.55, last_land=9.0,
            slam=9.0, kick_away=9.0, locked=0.0, beat_n=0,
        )

    alive = max(0.18, min(1.0, 0.18 + 2.6 * f.energy))
    k_thrust = float(f.knob["thrust"])
    k_stones = float(f.knob["stones"])
    show_props = bool(f.pad["props"].held)

    st["clock"] += beats * way
    st["slam_cd"] = max(0.0, st["slam_cd"] - f.dt)
    if f.pad["keystone"].pressed and st["slam_cd"] <= 0.0:
        st["slam"] = 0.0
        st["kick_away"] = 0.0
        st["slam_cd"] = 0.45

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["last_land"] += beats
    st["slam"] += beats * k_thrust
    st["kick_away"] += beats

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-beats / (0.10 if ear.rumble > st["bass"] else 0.36)))
    if h.note:
        st["lead_glow"] = 1.0
        st["lead_s"] = float(2.55 * (1.0 - h.pitch) + 0.15)
    else:
        st["lead_glow"] = max(st["lead_glow"] * np.exp(-beats / 0.48), 0.35 * h.level if h.on else 0.0)

    raging = (s.storm > 0.45 or (s.drops > 0 and s.drive > 0.56)) and (not show_props)
    second = s.drops >= 2
    act = (s.scene + (1 if second else 0)) % 4
    pre_drop = (s.togo < 8.5 and s.since > 4.0) and (not show_props)

    if s.drop:
        st["slam"] = 0.0
        st["kick_away"] = 0.0
        st["locked"] = 1.0
        st["left_reach"] = 2.80
        st["right_reach"] = 2.80

    if not raging and s.calm > 8.0 and st["locked"] > 0.5:
        st["locked"] = 0.0
        st["left_reach"] = 0.45
        st["right_reach"] = 0.45

    if ear.beat:
        st["beat_n"] += 1
        if not raging:
            step = 0.18 if s.calm < 4.0 else 0.14
            if st["beat_n"] % 2 == 0:
                st["left_reach"] = min(2.78, st["left_reach"] + step)
                st["land_side"] = -1
            else:
                st["right_reach"] = min(2.78, st["right_reach"] + step)
                st["land_side"] = 1
            if st["left_reach"] >= 2.76 and st["right_reach"] >= 2.76 and s.togo > 12.0:
                st["left_reach"] = 2.52
                st["right_reach"] = 2.66
            st["last_land"] = 0.0

    want_lock = 1.0 if raging else 0.0
    st["locked"] += (want_lock - st["locked"]) * (1.0 - np.exp(-beats / (0.18 if want_lock else 1.2)))
    locked = st["locked"]
    open_build = 1.0 - locked

    x, y, z = st["x"], st["y"], st["z"]
    fr = st["front"]
    sf = st["s_front"]
    go = max(s.drive, s.storm)
    pre_dim = 0.52 + 0.48 * max(0.0, (s.togo - 1.0) / 7.5) if pre_drop else 1.0

    # --- 1. Unfinished Two-Half Sandstone Arch + Green Timber Props (Before Drop / Pad Held) ---
    if open_build > 0.02:
        from_base = 3.0 - sf
        in_arch_zone = sf <= 3.02
        reach_arr = np.where(x[fr] < 0.0, st["left_reach"], st["right_reach"])
        built = in_arch_zone & (from_base <= reach_arr) & (sf >= 0.22)

        is_alt = (st["bf_id"] % 2 == 0)
        stone_m = built.astype(np.float32) * st["bf_mortar"] * open_build * alive * pre_dim * k_stones
        paint(rgb, c["sandstone"], stone_m * is_alt * 0.95, fr)
        paint(rgb, c["ochre"], stone_m * (~is_alt) * 0.88, fr)

        # Crisp white-gold chisel impact flash on the newest stone that landed
        if st["last_land"] < 0.85:
            lf = np.clip(1.0 - st["last_land"] / 0.85, 0.0, 1.0)
            side_match = (x[fr] < 0.0) if st["land_side"] < 0 else (x[fr] >= 0.0)
            tip_pos = st["left_reach"] if st["land_side"] < 0 else st["right_reach"]
            newest = side_match & (np.abs(from_base - (tip_pos - 0.10)) < 0.16) & (sf >= 0.22)
            paint(rgb, c["spark"], newest.astype(np.float32) * st["bf_mortar"] * lf * open_build * 1.25 * alive, fr)

        # Green Timber Scaffolding Props cradling the cantilevered stone halves
        ff = st["ffloor"]
        strut_f = np.clip((0.20 - np.abs((np.abs(x[ff]) * 3.0) % 1.0 - 0.5)) * 14.0, 0.0, 1.0)
        prop_pwr = open_build * alive * pre_dim * (0.58 + 0.30 * ear.thump * s.drive)
        paint(rgb, c["timber"], strut_f * prop_pwr * 0.92, ff)
        paint(rgb, c["timber"], np.full(len(st["fbot_corners"]), prop_pwr * 0.82, np.float32), st["fbot_corners"])
        dt_idx = st["depth_top"]
        t_strut = (z[dt_idx] > 0.25).astype(np.float32) * np.clip((0.22 - np.abs((z[dt_idx] * 3.5) % 1.0 - 0.5)) * 14.0, 0.0, 1.0)
        paint(rgb, c["timber"], t_strut * prop_pwr * 0.72, dt_idx)

    # --- 2. Kicked-Away Green Timber Props Flying Backward on the Drop! ---
    if st["kick_away"] < 1.8 and not show_props:
        ka = st["kick_away"]
        ka_fade = np.clip(1.0 - ka / 1.8, 0.0, 1.0)
        dp = st["depth"]
        fly_z = 0.85 - 1.95 * min(1.0, ka / 1.2)
        splinter = np.clip((0.26 - np.abs(z[dp] - fly_z)) * 12.0, 0.0, 1.0)
        paint(rgb, c["timber"], splinter * ka_fade * 1.20 * alive, dp)

    # --- 3. Locked Self-Supporting Archway & Warm Gold Thrust (During Drops / High Drive) ---
    if locked > 0.02:
        k_age = st["kick"] * k_thrust
        # Open archway silhouette: stones strictly along the two posts + top span (sf <= 3.08),
        # leaving the floor doorway underneath OPEN and dark!
        is_alt = ((st["bf_id"] + (st["beat_n"] // 2 if act == 2 else 0)) % 2 == 0)
        arch_base = locked * alive * k_stones * (0.58 + 0.34 * go)
        stone_zone = ((sf >= 0.22) & (sf <= 3.10)).astype(np.float32) * st["bf_mortar"]
        paint(rgb, c["sandstone"], stone_zone * is_alt * arch_base * 0.96, fr)
        paint(rgb, c["ochre"], stone_zone * (~is_alt) * arch_base * 0.82, fr)

        # The Molten Keystone wedged dead-centre at top-front (sf < 0.26)
        key_m = np.clip((0.25 - sf) * 18.0, 0.0, 1.0)
        key_pulse = 0.85 + 0.45 * np.exp(-k_age / 0.45) + 0.35 * st["lead_glow"]
        paint(rgb, c["gold"], key_m * locked * key_pulse * alive * 1.25, fr)
        paint(rgb, c["spark"], np.clip((0.11 - sf) * 28.0, 0.0, 1.0) * locked * key_pulse * alive * 0.95, fr)

        # Kick: Crisp Twin Warm Gold Thrust Waves pouring out of the keystone, down BOTH sides!
        if k_age < 1.65:
            tfade = np.clip(1.0 - k_age / 1.65, 0.0, 1.0) ** 1.25
            wave_s = 0.16 + 2.25 * k_age
            in_span = (sf <= 3.35).astype(np.float32)
            thrust_f = np.clip((0.28 - np.abs(sf - wave_s)) * 10.0, 0.0, 1.0) * in_span
            core_f = np.clip((0.12 - np.abs(sf - wave_s)) * 18.0, 0.0, 1.0) * in_span
            paint(rgb, c["gold"], thrust_f * tfade * locked * 1.25 * alive, fr)
            paint(rgb, c["spark"], core_f * tfade * locked * 0.80 * alive, fr)

        # Drop / Pad Slam Wave: bold blazing gold load wave coursing down the entire arch
        if st["slam"] < 2.2:
            sl = st["slam"]
            sfade = np.clip(1.0 - sl / 2.2, 0.0, 1.0)
            sl_s = 0.12 + 1.80 * sl
            sl_wave = np.clip((0.42 - np.abs(sf - sl_s)) * 8.0, 0.0, 1.0) * (sf <= 3.55)
            paint(rgb, c["gold"], sl_wave * sfade * 1.35 * alive, fr)
            paint(rgb, c["spark"], np.clip((0.16 - np.abs(sf - sl_s)) * 16.0, 0.0, 1.0) * sfade * 1.10 * alive, fr)

        # Snare: Buttress Counter-Thrust hammering inward along depth rails & back up the arch
        sn = st["snap"]
        if sn < 0.95:
            sn_fade = np.clip(1.0 - sn / 0.95, 0.0, 1.0)
            back_s = 3.0 - 2.2 * min(1.0, sn * 1.4)
            c_wave = np.clip((0.22 - np.abs(sf - back_s)) * 12.0, 0.0, 1.0)
            paint(rgb, c["spark"], c_wave * sn_fade * locked * 1.05 * alive, fr)
            dp = st["depth"]
            dz = -0.95 + 1.90 * min(1.0, sn * 1.4)
            d_lock = np.clip((0.20 - np.abs(z[dp] - dz)) * 14.0, 0.0, 1.0)
            paint(rgb, c["gold"], d_lock * sn_fade * locked * 0.85 * alive, dp)
            if second and st["beat_n"] % 4 == 2:
                paint(rgb, c["timber"], d_lock * sn_fade * locked * 0.55 * alive, dp)

        # Bass: Warm Ochre & Gold Plinth Foundations ONLY near the four grounded pillar bases (keeps doorway open!)
        if st["bass"] > 0.16:
            fl = st["floor"]
            plinth = (np.abs(x[fl]) > 0.45).astype(np.float32) * np.where(z[fl] > 0.0, 1.0, 0.48).astype(np.float32)
            paint(rgb, c["ochre"], plinth * st["bass"] * locked * 0.92 * alive, fl)
            paint(rgb, c["gold"], plinth * (st["bass"] ** 2) * locked * 0.55 * alive, fl)

        # --- Scene Variations & Second Drop (Crisp 3D Vault without over-lighting!) ---
        bk = st["back"]
        sb = st["s_back"]
        if second:
            # Drop 2: Counter-phase molten-gold rear keystone + sparse sandstone voussoirs + thrust wave!
            b_alt = (st["bb_id"] % 2 == 0) & (sb >= 0.24) & (sb <= 3.05)
            paint(rgb, c["ochre"], b_alt.astype(np.float32) * st["bb_mortar"] * locked * 0.72 * alive * k_stones, bk)
            bk_key = np.clip((0.24 - sb) * 18.0, 0.0, 1.0)
            paint(rgb, c["gold"], bk_key * locked * 1.15 * alive, bk)
            b_wave_s = (0.16 + 2.25 * k_age + 1.5) % 3.2
            b_thrust = np.clip((0.26 - np.abs(sb - b_wave_s)) * 10.0, 0.0, 1.0) * (sb <= 3.2)
            paint(rgb, c["gold"], b_thrust * locked * 0.95 * alive, bk)
        elif act == 3:
            b_ring = np.clip((0.22 - np.abs(sb - ((st["clock"] * 1.6) % 3.4))) * 12.0, 0.0, 1.0)
            paint(rgb, c["ochre"], b_ring * locked * 0.65 * alive, bk)
        elif k_age < 1.45:
            b_wave = np.clip((0.22 - np.abs(sb - (0.16 + 2.25 * k_age))) * 12.0, 0.0, 1.0) * (sb <= 3.2)
            paint(rgb, c["ochre"], b_wave * np.clip(1.0 - k_age / 1.45, 0.0, 1.0) * locked * 0.58 * alive, bk)

        # Scene 1: Crossed Cathedral Vault — twin gold thrust waves pour down side arches too!
        if act == 1 and k_age < 1.55:
            sd = st["side"]
            ss = st["s_side"]
            s_wave = np.clip((0.26 - np.abs(ss - (0.16 + 2.15 * k_age))) * 10.0, 0.0, 1.0) * (ss <= 3.2)
            paint(rgb, c["gold"], s_wave * np.clip(1.0 - k_age / 1.55, 0.0, 1.0) * locked * 0.92 * alive, sd)
            s_key = np.clip((0.22 - ss) * 18.0, 0.0, 1.0)
            paint(rgb, c["sandstone"], s_key * locked * 0.72 * alive, sd)

    rgb *= s.light

    # --- 4. Hero (Together euphoric lead riff): pitch-mapped bright voussoir stones on front arch ---
    if st["lead_glow"] > 0.06:
        lg = st["lead_glow"] * alive * s.hero_light
        ls = st["lead_s"]
        if open_build > 0.5:
            from_base = 3.0 - sf
            reach_arr = np.where(x[fr] < 0.0, st["left_reach"], st["right_reach"])
            valid = (sf <= 3.02) & (from_base <= reach_arr) & (sf >= 0.22)
        else:
            valid = sf <= 3.05
        voussoir = np.clip((0.24 - np.abs(sf - ls)) * 14.0, 0.0, 1.0) * st["bf_mortar"] * valid
        paint(rgb, c["spark"], voussoir * lg * 1.25, fr)
        paint(rgb, c["gold"], np.clip((0.36 - np.abs(sf - ls)) * 8.0, 0.0, 1.0) * valid * lg * 0.50, fr)

    f.light("keystone", c["gold"], 1.0 if st["slam"] < 1.2 else 0.3 + 0.5 * locked)
    f.light("props", c["timber"], 1.0 if show_props else 0.25 + 0.65 * open_build)
