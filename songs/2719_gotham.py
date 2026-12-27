"""A Gotham bank vault's brass-and-iron time-lock door. The front face is a heavy slate-blue
steel vault ring lined with twelve brass locking bolts that slide out to bite the front
edges beat by beat while a cold cyan alarm laser sweeps the grille and every metallic stab
ratchets the tungsten combination dial. Before a drop the last bolt locks dead in the dark.
At the drop the hinge charge blows: the giant vault door swings open through the cube on a
burning brass arc, exposing solid bullion bars pounding with the sub-bass and crisscrossing
cyan tripwires, and on the second drop twin armored blast doors slide inward from the posts
to slam together and rebound on every beat."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {"title": "Gotham - Original Mix", "artist": "Audio", "bpm": 172.0, "seconds": 315}
SWATCHES = {
    "slate": "#1e58b8",
    "brass": "#ffaa14",
    "gold": "#fff0b0",
    "alarm": "#14f0ff",
}
KNOBS = {
    "bolts": Knob(1.0, 0.3, 1.8),
    "alarm": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "breach": Pad("fire", "gold"),
    "lockdown": Pad("hold", "alarm"),
}


def paint(rgb, tone, much, where=None):
    """Add colour only where brightness is meaningful."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        w = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * w


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    front = np.flatnonzero(z > 0.72)
    back = np.flatnonzero(z < -0.72)
    zrails = np.flatnonzero((np.abs(z) <= 0.85) & (~at.post))
    posts = np.flatnonzero(at.post)

    # Perimeter coordinate [0, 1) cleanly round the front square for 12 evenly spaced bolts
    side_x = np.abs(x) >= np.abs(y)
    perim_raw = np.where(
        side_x,
        np.where(x > 0, y, 4.0 - y),
        np.where(y > 0, 2.0 - x, 6.0 + x),
    )
    perim = ((perim_raw / 8.0) % 1.0).astype(np.float32)
    bolt_id = (np.floor(perim * 12.0).astype(int)) % 12
    bolt_local = np.abs((perim * 12.0) % 1.0 - 0.5).astype(np.float32)

    return {
        "hero": Hero("stab", 280, 1050),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "x": x,
        "y": y,
        "z": z,
        "perim": perim,
        "bolt_id": bolt_id,
        "bolt_local": bolt_local,
        "front": front,
        "back": back,
        "zrails": zrails,
        "posts": posts,
        "corners": np.flatnonzero(at.corner),
        "clock": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "snap_dir": 1.0,
        "breach": 9.0,
        "pad_breach": 0.0,
        "dial": 0.0,
        "dial_goal": 0.0,
        "stab_glow": 0.0,
        "locked_n": 3,
        "bass": 0.0,
        "laser_ang": 0.0,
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
            clock=0.0, kick=9.0, snap=9.0, breach=9.0, pad_breach=0.0,
            stab_glow=0.0, locked_n=3, bass=0.0,
        )

    bolts_k = f.knob["bolts"]
    alarm_k = f.knob["alarm"]
    lockdown = f.pad["lockdown"].held
    if f.pad["breach"].pressed:
        st["pad_breach"] = 1.0

    st["clock"] += beats * way
    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["snap_dir"] = -st["snap_dir"]
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.035 if ear.rumble > st["bass"] else 0.13)))

    if s.drop:
        st["breach"] = 0.0
        st["stab_glow"] = 1.0
    st["breach"] += beats
    st["pad_breach"] *= np.exp(-beats / 1.2)
    st["stab_glow"] *= np.exp(-beats / 0.48)

    if ear.beat and s.drive > 0.3:
        st["locked_n"] = (st["locked_n"] % 12) + 1

    # Metallic bass stabs ratchet the combination dial & jump the laser tripwire
    if h.note or s.drop:
        st["stab_glow"] = 1.0
        step = (1.0 / 12.0) * (1.0 + int(h.pitch * 3))
        st["dial_goal"] = st["dial_goal"] + step * way * (-1.0 if ear.beats % 8 < 4 else 1.0)
        st["laser_ang"] = (st["laser_ang"] + 0.58 + 0.42 * h.pitch) % np.pi
    st["dial"] += (st["dial_goal"] - st["dial"]) * (1.0 - np.exp(-beats / 0.22))

    alive = 0.28 + 0.72 * min(1.0, 3.2 * f.energy)
    # Pre-drop lockdown: bolts narrow & dim in the 12 beats before drop so the breach explodes
    lock_pre = 0.0
    if s.togo < 12.0 and s.since > 20.0:
        lock_pre = float(np.clip((12.0 - s.togo) / 10.0, 0.0, 1.0))

    raging = s.storm > 0.52 and s.drops > 0 and lock_pre < 0.42
    second = s.drops >= 2
    act = (s.scene + (2 if second else 0)) % 4

    x, y, z = st["x"], st["y"], st["z"]
    fr, bk, zr = st["front"], st["back"], st["zrails"]
    k_hit = float(np.exp(-st["kick"] / 0.38))
    snap_hit = float(np.exp(-st["snap"] / 0.22))

    if not raging:
        # =================================================================================
        # LOCKED VAULT PHASE: Twelve brass locking bolts biting the front steel ring
        # =================================================================================
        vis = 1.0 - 0.72 * lock_pre

        # 1. Twelve crisp brass locking bolts around the front square
        b_id = st["bolt_id"][fr]
        b_loc = st["bolt_local"][fr]
        bolt_w = (0.145 + 0.075 * k_hit) * min(1.35, bolts_k) * vis
        bolt_shape = np.clip((bolt_w - b_loc) * 28.0, 0.0, 1.0)
        engaged = (b_id < st["locked_n"]).astype(np.float32)
        newest = (b_id == (st["locked_n"] - 1)).astype(np.float32)
        bolt_lvl = (0.24 + 0.52 * engaged * (0.52 + 0.48 * s.drive) + 0.58 * newest * k_hit) * alive * vis
        paint(rgb, c["brass"], bolt_shape * bolt_lvl, fr)
        paint(rgb, c["gold"], bolt_shape * newest * (0.4 + 0.75 * k_hit) * alive * vis, fr)

        # 2. Dark slate-blue steel notches between locked bolts
        recess = (b_loc > bolt_w + 0.07) & (b_loc < 0.40) & (engaged > 0.5)
        paint(rgb, c["slate"], recess.astype(np.float32) * (0.26 + 0.42 * st["bass"]) * alive * vis, fr)

        # 3. Time-lock clockwork escapement ticks along the depth rails on hi-hats & bass
        tick_pos = (z[zr] * 1.2 + st["clock"] * 0.42) % 1.0
        tooth = np.clip((0.075 + 0.035 * ear.air - np.abs(tick_pos - 0.5)) * 28.0, 0.0, 1.0)
        paint(rgb, c["slate"], tooth * (0.32 + 0.52 * s.drive) * alive * vis, zr)
        if ear.air > 0.35:
            paint(rgb, c["brass"], tooth * ear.air * 0.68 * alive * vis, zr)

        # 4. Combination tumbler dial notch (ratchets cleanly around front perimeter on every stab)
        dial_u = st["dial"] % 1.0
        d_gap = np.abs((st["perim"][fr] - dial_u + 0.5) % 1.0 - 0.5)
        notch = np.clip((0.048 + 0.025 * st["stab_glow"] - d_gap) * 34.0, 0.0, 1.0)
        paint(rgb, c["gold"], notch * (0.58 + 0.65 * st["stab_glow"]) * alive, fr)
    else:
        # =================================================================================
        # BREACHED VAULT DROP: Bold solid vault doors swinging/slamming + bullion monoliths
        # =================================================================================
        va = alive * (0.90 + 0.25 * s.drive)
        front_w = np.where(z > 0.0, 1.12, 0.55).astype(np.float32)

        if second:
            # SECOND DROP SIGNATURE: Twin solid steel blast doors sliding horizontally across front rails!
            # Doors close toward x=0 on kicks (|x| >= gap), revealing hot gold bullion core in the middle
            gap_x = 0.16 + 0.64 * (1.0 - k_hit * 0.85)
            # Solid armored doors cover top & bottom front rails and posts outside gap_x
            door_mask = ((np.abs(x[fr]) >= gap_x) & (np.abs(y[fr]) > 0.28)).astype(np.float32)
            # Crisp brass bevel right on the meeting edges of both blast doors
            bevel = np.clip((0.12 - np.abs(np.abs(x[fr]) - gap_x)) * 20.0, 0.0, 1.0)
            paint(rgb, c["slate"], door_mask * (0.78 + 0.45 * k_hit) * va, fr)
            paint(rgb, c["brass"], bevel * (0.85 + 0.65 * k_hit) * va, fr)
            # Glowing gold bullion core revealed in the middle gap on the front top/bottom rails & back posts
            core_gap = (np.abs(x[fr]) < gap_x - 0.06) & (np.abs(y[fr]) > 0.80)
            paint(rgb, c["gold"], core_gap.astype(np.float32) * (0.68 + 0.55 * st["bass"]) * va, fr)
            # Far wall counter-doors echo in deep slate-blue
            back_doors = (np.abs(x[bk]) >= gap_x) & (np.abs(y[bk]) > 0.62)
            paint(rgb, c["slate"], back_doors.astype(np.float32) * 0.62 * va, bk)
        elif act == 0:
            # Giant hinged vault door swinging across the cube on kicks, exposing a solid brass bullion bar!
            door_yaw = 0.28 + 1.15 * (0.5 + 0.5 * np.sin(st["clock"] * 0.48)) + 0.35 * k_hit
            q_door = turned(st["xyz"], door_yaw, 0.16 * np.sin(st["clock"] * 0.6), 0.0)
            door_slab = inside(slab(q_door, 0.24 * bolts_k), edge=0.03)
            paint(rgb, c["slate"], door_slab * (0.85 + 0.48 * k_hit) * front_w * va)
            rim = np.clip((0.08 - np.abs(np.abs(q_door[:, 1]) - 0.24 * bolts_k)) * 26.0, 0.0, 1.0)
            paint(rgb, c["brass"], rim * (0.85 + 0.55 * k_hit) * va)
            # Solid rising bullion block pounding up the front top/bottom rails & posts with sub-bass!
            bull_h = -0.95 + (1.05 + 1.05 * max(st["bass"], k_hit * 0.7))
            bull_f = (y[fr] < bull_h) & (y[fr] > bull_h - 0.72)
            paint(rgb, c["brass"], bull_f.astype(np.float32) * (0.78 + 0.45 * k_hit) * va, fr)
            paint(rgb, c["gold"], (np.abs(y[fr] - bull_h) < 0.12).astype(np.float32) * 0.95 * va, fr)
        elif act == 1:
            # Twelve heavy brass bolts machine-gunning in alternating odd/even clusters + rotating lock ring!
            parity = ear.beats % 2
            for face_idx, w_f in ((fr, 1.15), (bk, 0.58)):
                b_id = st["bolt_id"][face_idx]
                b_loc = st["bolt_local"][face_idx]
                active_b = (b_id % 2 == parity).astype(np.float32)
                b_w = (0.20 + 0.10 * k_hit) * min(1.35, bolts_k)
                shape = np.clip((b_w - b_loc) * 24.0, 0.0, 1.0)
                paint(rgb, c["brass"], shape * active_b * (0.72 + 0.65 * k_hit) * w_f * va, face_idx)
                paint(rgb, c["slate"], shape * (1.0 - active_b) * 0.58 * w_f * va, face_idx)
            q_ring = turned(st["xyz"], st["clock"] * 0.36, 0.72, 0.25)
            ring = inside(slab(q_ring, 0.16), edge=0.025)
            paint(rgb, c["slate"], ring * 0.80 * va)
        elif act == 2:
            # Counter-rotating geared combination tumbler wheels (steel-blue & brass, gold where they lock!)
            t_g = st["clock"] * 0.34
            q1 = turned(st["xyz"], t_g, 0.58, 0.3)
            q2 = turned(st["xyz"], -t_g * 0.9 + 0.8, 1.12, -0.35)
            w1 = inside(slab(q1, 0.18 * bolts_k), edge=0.025) * (np.sin(np.arctan2(q1[:, 2], q1[:, 0]) * 5.0 + t_g * 3.0) > -0.25)
            w2 = inside(slab(q2, 0.18 * bolts_k), edge=0.025) * (np.sin(np.arctan2(q2[:, 2], q2[:, 0]) * 5.0 - t_g * 3.0) > -0.25)
            paint(rgb, c["slate"], w1 * (1.0 - w2) * (0.78 + 0.48 * k_hit) * front_w * va)
            paint(rgb, c["brass"], w2 * (1.0 - w1) * (0.78 + 0.48 * st["bass"]) * front_w * va)
            paint(rgb, c["gold"], (w1 * w2) * 1.15 * va)
        else:
            # Bullion vault slam: heavy brass bar slams down all four posts on every kick
            drop_y = 1.05 - 2.25 * min(1.0, st["kick"] * 1.45)
            ps = st["posts"]
            slam_bar = np.clip((0.32 + 0.14 * st["bass"] - np.abs(y[ps] - drop_y)) * 12.0, 0.0, 1.0)
            paint(rgb, c["brass"], slam_bar * np.where(z[ps] > 0, 1.15, 0.62) * va, ps)
            paint(rgb, c["slate"], (np.abs((y[ps] * 2.4 + st["clock"] * 0.6) % 1.0 - 0.5) < 0.16).astype(np.float32) * 0.55 * va, ps)
            lintel = (np.abs(y[fr]) > 0.85) & (np.abs(x[fr]) < (0.42 + 0.52 * st["bass"]))
            paint(rgb, c["brass"], lintel.astype(np.float32) * (0.68 + 0.55 * k_hit) * va, fr)

        # Snare slams a forged brass crossbar across the front face (alternating left/right)
        if st["snap"] < 0.58:
            sx = st["snap_dir"] * (-1.05 + 2.1 * min(1.0, st["snap"] * 2.2))
            bar = np.clip((0.20 - np.abs(x[fr] - sx)) * 15.0, 0.0, 1.0)
            paint(rgb, c["gold"], bar * snap_hit * 0.92 * va, fr)

        # Crisp steel-and-brass bolt-pins pulsing on depth rails
        pin = np.clip((0.11 - np.abs((z[zr] * 1.05 - st["clock"] * 0.65) % 1.0 - 0.5)) * 24.0, 0.0, 1.0)
        paint(rgb, c["slate"], pin * 0.65 * va, zr)
        paint(rgb, c["brass"], pin * k_hit * 0.78 * va, zr)

    # --- Explosive hinge breach arc (on drop or breach pad) — bold amber & cyan ---
    b_lvl = max(
        (1.0 - st["breach"] / 2.4) if st["breach"] < 2.4 else 0.0,
        st["pad_breach"],
    )
    if b_lvl > 0.02:
        arc_r = 0.25 + 2.15 * (1.0 - b_lvl)
        hinge_d = np.sqrt(np.square(x + 1.0) + np.square(y) + np.square(z - 1.0) * 0.55)
        wave = np.clip((0.26 - np.abs(hinge_d - arc_r)) * 13.0, 0.0, 1.0) * min(1.0, b_lvl * 1.45)
        paint(rgb, c["brass"], wave * 1.15 * alive)
        paint(rgb, c["alarm"], (wave > 0.62) * 0.95 * alive)

    rgb *= s.light

    # =====================================================================================
    # HERO: COLD CYAN LASER ALARM TRIPWIRES (bold diagonal beam slashing across the front!)
    # =====================================================================================
    a_vis = (0.42 + 0.78 * st["stab_glow"] + 0.35 * h.level + (0.65 if lockdown else 0.0)) * min(1.4, alarm_k) * alive * s.hero_light
    if a_vis > 0.05:
        sweep = st["laser_ang"] + 0.24 * np.sin(st["clock"] * 0.75)
        ca, sa = float(np.cos(sweep)), float(np.sin(sweep))
        beam_d = np.abs(x[fr] * ca + y[fr] * sa - 0.22 * np.sin(st["clock"] * 1.1))
        beam_w = (0.105 + 0.055 * st["stab_glow"] + (0.04 if lockdown else 0.0)) * min(1.4, alarm_k)
        laser = np.clip((beam_w - beam_d) * 24.0, 0.0, 1.0)
        rgb[fr] *= 1.0 - np.clip(laser * 0.75, 0.0, 0.88)[:, None]
        paint(rgb, c["alarm"], laser * min(1.2, a_vis), fr)
        if raging or lockdown or st["stab_glow"] > 0.42:
            beam2_d = np.abs(-x[fr] * sa + y[fr] * ca + 0.18 * np.cos(st["clock"] * 0.9))
            laser2 = np.clip((beam_w * 0.9 - beam2_d) * 25.0, 0.0, 1.0) * (0.48 + 0.65 * max(st["stab_glow"], snap_hit, 0.7 if lockdown else 0.0))
            paint(rgb, c["alarm"], laser2 * min(1.15, a_vis), fr)
            paint(rgb, c["gold"], (laser * laser2) * 1.15 * alive * s.hero_light, fr)
