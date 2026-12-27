"""Did I lock it: a deadbolt paranoia show for Icicle's Anxious.

Before the drop, the right-front post is the edge of a shut door framed in cold steel blue,
with a single deadbolt plainly home at mid-height. A nervous sodium-yellow glow walks away
along the front floor rail toward the far corner, stops, and hurries back to rattle the bolt —
each trip shorter, each return faster. At the drop the paranoia erupts across the cage: twelve
discrete deadbolts stack up the posts and horizontal latches slam across the rails in cold
steel and ice-white on every kick, while checking each bolt pops another ajar in warning red
behind it, trapping the yellow glow racing frantically up and down like a trapped wasp.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Anxious", "artist": "Icicle", "bpm": 170.0, "seconds": 299}
SWATCHES = {
    "steel": "#1e88ff",
    "latch": "#d4f2ff",
    "wasp": "#ffe214",
    "ajar": "#ff240c",
}
KNOBS = {
    "bolts": Knob(1.0, 0.4, 1.5),
    "panic": Knob(1.0, 0.3, 2.0),
}
PADS = {
    "rattle": Pad("fire", "latch"),
    "unlatch": Pad("hold", "ajar"),
}
N_BOLTS = 12


def paint(rgb, tone, much, where=None):
    """Add weighted colour only where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += a * tone[k]


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    front = z > 0.28
    right_fpost = at.post & (x > 0.55) & front
    left_fpost = at.post & (x < -0.55) & front
    back_posts = at.post & (~front)
    floor_front = (y < -0.78) & (~at.post) & front
    top_front = (y > 0.78) & (~at.post) & front
    top_back = (y > 0.78) & (~at.post) & (~front)
    floor_back = (y < -0.78) & (~at.post) & (~front)
    depth_rails = (~at.post) & (np.abs(x) > 0.78) & (np.abs(z) < 0.88)

    # 12 discrete bolt slots evenly spaced along y in [-0.92, 0.92]
    slot_f = np.clip((y + 0.92) / 1.84 * N_BOLTS, 0.0, N_BOLTS - 1e-4)
    bolt_id = slot_f.astype(np.int32)
    bolt_local = np.abs((slot_f % 1.0) - 0.5).astype(np.float32)

    # 8 discrete horizontal bolt slots along x rails and z depth rails
    h_slot_f = np.clip((x + 0.92) / 1.84 * 8.0, 0.0, 7.999)
    h_bolt_id = h_slot_f.astype(np.int32)
    h_bolt_local = np.abs((h_slot_f % 1.0) - 0.5).astype(np.float32)

    z_slot_f = np.clip((z + 0.92) / 1.84 * 8.0, 0.0, 7.999)
    z_bolt_id = z_slot_f.astype(np.int32)
    z_bolt_local = np.abs((z_slot_f % 1.0) - 0.5).astype(np.float32)

    return {
        "hero": Hero("bass", 55, 260),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "post": at.post,
        "front": front,
        "right_fpost": right_fpost,
        "left_fpost": left_fpost,
        "back_posts": back_posts,
        "floor_front": floor_front,
        "top_front": top_front,
        "top_back": top_back,
        "floor_back": floor_back,
        "depth_rails": depth_rails,
        "bolt_id": bolt_id,
        "bolt_local": bolt_local,
        "h_bolt_id": h_bolt_id,
        "h_bolt_local": h_bolt_local,
        "z_bolt_id": z_bolt_id,
        "z_bolt_local": z_bolt_local,
        "clock": 0.0,
        "count": 0,
        "walk_x": 0.85,
        "walk_mode": 0,
        "walk_timer": 0.0,
        "trip": 0,
        "rattle": 0.0,
        "bolted": np.ones(N_BOLTS, np.float32),
        "slam": np.zeros(N_BOLTS, np.float32),
        "ajar_flash": np.zeros(N_BOLTS, np.float32),
        "wasp_y": 0.0,
        "wasp_target": 0.0,
        "wasp_x": 1.0,
        "wasp_dir": 1,
        "check_idx": 6,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "drop_age": 99.0,
        "note_gap": 9.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, count=0, walk_x=0.85, walk_mode=0, walk_timer=0.0, trip=0,
            rattle=0.0, wasp_y=0.0, wasp_target=0.0, wasp_x=1.0, wasp_dir=1,
            check_idx=6, kick_age=9.0, snap_age=9.0, bass=0.0, drop_age=99.0, note_gap=9.0,
        )
        st["bolted"][:] = 1.0
        st["slam"][:] = 0.0
        st["ajar_flash"][:] = 0.0

    alive = min(1.0, 3.2 * f.energy)
    bolt_k = float(f.knob["bolts"])
    panic_k = float(f.knob["panic"])
    force_ajar = f.pad["unlatch"].held

    st["clock"] += beats * way
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["drop_age"] += beats
    st["note_gap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.12)))

    if ear.beat:
        st["count"] += 1

    if f.pad["rattle"].pressed:
        st["rattle"] = 1.0
        st["slam"][:] = np.maximum(st["slam"], 0.85)
    st["rattle"] *= np.exp(-beats / 1.4)

    raging = (s.storm > 0.45 and s.drops > 0) or (s.drops > 0 and s.drive > 0.58 and s.togo > 8.5)
    second = s.drops >= 2
    tighten = float(np.clip((9.0 - s.togo) / 7.5, 0.0, 1.0)) if s.togo < 10.0 else 0.0

    if s.drop:
        st["drop_age"] = 0.0
        st["bolted"][:] = 1.0
        st["bolted"][::3] = 0.0
        st["slam"][:] = 0.90
        st["ajar_flash"][::3] = 1.0
        st["check_idx"] = 0
        st["wasp_y"] = -0.85
        st["wasp_x"] = 1.0

    x, y, z = st["x"], st["y"], st["z"]
    front = st["front"]
    steel, latch, wasp, ajar = c["steel"], c["latch"], c["wasp"], c["ajar"]
    act = (s.scene + max(0, s.drops - 1)) % 4
    bar_flip = 1.0 if (st["count"] // 8) % 2 == 0 else -1.0

    # --- 1. DID I LOCK IT? (Intro, Breakdowns, Pre-Drop Builds) --------------------------------
    if not raging:
        build_dim = 1.0 - 0.60 * tighten
        active = alive * build_dim

        # Cold steel door-frame outline (right lock post + top lintel + faint hinge post)
        paint(rgb, steel, st["right_fpost"] * (0.24 + 0.16 * s.drive) * active)
        paint(rgb, steel, st["top_front"] * (0.14 + 0.14 * s.drive) * active)
        paint(rgb, steel, st["left_fpost"] * (0.10 + 0.12 * s.drive) * active)

        # Nervous yellow glow walking away along the floor, stopping, hurrying back to rattle the bolt
        turn_at = (-0.88, -0.45, -0.05, 0.35)[st["trip"] % 4]
        speed_scale = (1.0 + 0.35 * (st["trip"] % 4)) * (0.65 + 0.55 * s.drive) * panic_k
        if tighten > 0.35:
            st["walk_x"] += (0.92 - st["walk_x"]) * (1.0 - np.exp(-beats * 3.0))
            st["walk_mode"] = 3
        elif st["walk_mode"] == 0:
            st["walk_x"] -= beats * 0.24 * speed_scale * abs(way)
            if st["walk_x"] <= turn_at:
                st["walk_x"] = turn_at
                st["walk_mode"] = 1
                st["walk_timer"] = 0.0
        elif st["walk_mode"] == 1:
            st["walk_timer"] += beats
            if st["walk_timer"] > max(0.5, 1.8 - 0.3 * (st["trip"] % 4)):
                st["walk_mode"] = 2
        elif st["walk_mode"] == 2:
            st["walk_x"] += beats * 0.62 * speed_scale * abs(way)
            if st["walk_x"] >= 0.92:
                st["walk_x"] = 0.92
                st["walk_mode"] = 3
                st["walk_timer"] = 0.0
                st["rattle"] = max(st["rattle"], 0.95)
        else:
            st["walk_timer"] += beats
            if st["walk_timer"] > 1.6 and tighten <= 0.35:
                st["walk_mode"] = 0
                st["trip"] += 1

        # The single steel bolt plainly home at mid-height on the right-front post
        jitter = 0.045 * np.sin(st["clock"] * 38.0) * (st["rattle"] + 0.5 * tighten + 0.4 * h.level)
        bolt_w = 0.20 * bolt_k
        bolt_m = st["right_fpost"] & (np.abs(y - jitter) < bolt_w)
        bolt_col = ajar if force_ajar else steel
        paint(rgb, bolt_col, bolt_m * (1.05 + 0.35 * ear.thump) * active)
        pin_m = st["right_fpost"] & (np.abs(y - jitter) < 0.065)
        paint(rgb, latch, pin_m * (0.60 + 0.75 * max(st["rattle"], ear.thump * s.drive)) * active)

        # Higher-drive pre-drop verses: ghost bolt notches & floor ripples build tension
        if s.drive > 0.30 and st["kick_age"] < 0.90:
            k_fade = float(np.clip(1.0 - st["kick_age"] / 0.90, 0.0, 1.0))
            ghost = (st["right_fpost"] | st["left_fpost"]) & (st["bolt_local"] < 0.22 * bolt_k) & ((st["bolt_id"] % 2) == 0)
            paint(rgb, steel, ghost * k_fade * s.drive * active * 0.85)
            f_kick = (st["floor_front"] | st["top_front"]) & (np.abs(x - (0.95 - 1.9 * st["kick_age"])) < 0.28)
            paint(rgb, steel, f_kick * k_fade * s.drive * active * 0.78)

        # Nervous yellow glow pacing along the front floor rail (with faint worn floor trail)
        if st["walk_mode"] == 3:
            wasp_y_pos = -0.05 + 0.24 * np.sin(st["clock"] * 26.0)
            wasp_m = np.clip(1.0 - np.abs(y - wasp_y_pos) / 0.26, 0.0, 1.0) * st["right_fpost"]
            paint(rgb, wasp, wasp_m * (1.0 + 0.45 * st["rattle"]) * active * 1.15)
        else:
            trem = 0.04 * np.sin(st["clock"] * 24.0) if st["walk_mode"] == 1 else 0.0
            glow = np.clip(1.0 - np.abs(x - (st["walk_x"] + trem)) / 0.28, 0.0, 1.0) * st["floor_front"]
            trail = (x > st["walk_x"]) * st["floor_front"] * (0.18 + 0.24 * (st["walk_mode"] == 2))
            paint(rgb, wasp, (glow + trail) * (0.85 + 0.35 * st["bass"]) * active * 1.15)

    # --- 2. TWELVE BOLTS & THE TRAPPED WASP (Drops & High-Drive Neuro Sections) ----------------
    else:
        st["slam"] *= np.exp(-beats / 0.55)
        st["ajar_flash"] *= np.exp(-beats / 0.65)

        # Each kick/bass onset slams 2 bolts home and pops 1 bolt behind it ajar -> ~60% steel blue, ~40% ajar red!
        trigger_check = ear.kick or s.drop or (h.note and st["note_gap"] > 0.35)
        if trigger_check:
            st["note_gap"] = 0.0
            nxt = st["check_idx"] + st["wasp_dir"]
            if nxt >= N_BOLTS or nxt < 0:
                st["wasp_dir"] *= -1
                nxt = max(0, min(N_BOLTS - 1, st["check_idx"] + st["wasp_dir"]))
            st["check_idx"] = nxt
            prev = (nxt - st["wasp_dir"]) % N_BOLTS
            st["bolted"][nxt] = 1.0
            st["bolted"][prev] = 1.0
            st["slam"][nxt] = 1.0
            undo = (nxt - 3 * st["wasp_dir"]) % N_BOLTS
            st["bolted"][undo] = 0.0
            st["ajar_flash"][undo] = 1.0
            st["wasp_target"] = -0.84 + 1.68 * (nxt / (N_BOLTS - 1))

        if ear.snap:
            pop_a = (st["count"] * 5) % N_BOLTS
            st["bolted"][pop_a] = 0.0
            st["ajar_flash"][pop_a] = 1.0
            if act >= 1:
                st["wasp_x"] *= -1.0

        if force_ajar:
            st["bolted"][::2] = 0.0
            st["ajar_flash"][::2] = 1.0

        st["wasp_y"] += (st["wasp_target"] - st["wasp_y"]) * (1.0 - np.exp(-beats * 5.5 * panic_k))
        wasp_jitter = 0.11 * np.sin(st["clock"] * 30.0 * panic_k) * (0.45 + 0.55 * st["bass"])
        wy = float(np.clip(st["wasp_y"] + wasp_jitter, -0.95, 0.95))

        b_id = st["bolt_id"]
        b_band = (st["bolt_local"] < (0.33 * bolt_k)).astype(np.float32)
        is_locked = st["bolted"][b_id]
        is_ajar = 1.0 - is_locked
        s_flash = st["slam"][b_id]
        a_flash = st["ajar_flash"][b_id]

        b_id2 = (b_id + 4) % N_BOLTS
        is_locked2 = st["bolted"][b_id2]
        is_ajar2 = 1.0 - is_locked2
        s_flash2 = st["slam"][b_id2]
        a_flash2 = st["ajar_flash"][b_id2]

        h_band = (st["h_bolt_local"] < (0.30 * bolt_k)).astype(np.float32)
        h_lock = st["bolted"][st["h_bolt_id"]]
        h_ajar = 1.0 - h_lock

        z_band = (st["z_bolt_local"] < (0.28 * bolt_k)).astype(np.float32)
        z_lock = st["bolted"][st["z_bolt_id"]]

        pwr = (0.88 + 0.36 * ear.thump + 0.25 * st["bass"]) * alive
        rf, lf, bp = st["right_fpost"], st["left_fpost"], st["back_posts"]
        tf, ff = st["top_front"], st["floor_front"]

        if act == 0:
            # Act 0: Full front 12-bolt door rack + horizontal rail latches + depth-rail lock chains
            paint(rgb, steel, rf * b_band * is_locked * pwr * 1.18)
            paint(rgb, ajar, rf * b_band * is_ajar * (0.85 + 0.55 * a_flash) * alive * 1.18)
            paint(rgb, latch, rf * b_band * s_flash * alive * 1.35)

            paint(rgb, steel, lf * b_band * is_locked2 * pwr * 0.92)
            paint(rgb, ajar, lf * b_band * is_ajar2 * (0.75 + 0.45 * a_flash2) * alive * 0.98)

            # Front top & floor horizontal bolts + bass-driven depth rail chains
            paint(rgb, steel, (tf | ff) * h_band * h_lock * pwr * 0.85)
            paint(rgb, ajar, (tf | ff) * h_band * h_ajar * alive * 0.92)
            paint(rgb, steel, st["depth_rails"] * z_band * z_lock * (0.35 + 0.55 * st["bass"]) * alive)

            if st["kick_age"] < 0.85:
                k_fade = float(np.clip(1.0 - st["kick_age"] / 0.85, 0.0, 1.0))
                reach_x = 1.0 - 1.9 * min(1.0, st["kick_age"] / 0.65)
                slam_bar = (tf | ff) & (x > reach_x) & (x < reach_x + 0.45)
                paint(rgb, latch, slam_bar * k_fade * alive * 1.10)

        elif act == 1:
            # Act 1: Double-Bolted Cage — both front posts + front rails + dim back posts locking in tandem
            paint(rgb, steel, rf * b_band * is_locked * pwr * 1.15)
            paint(rgb, ajar, rf * b_band * is_ajar * (0.85 + 0.55 * a_flash) * alive * 1.15)
            paint(rgb, latch, rf * b_band * s_flash * alive * 1.30)

            paint(rgb, steel, lf * b_band * is_locked2 * pwr * 1.10)
            paint(rgb, ajar, lf * b_band * is_ajar2 * (0.85 + 0.55 * a_flash2) * alive * 1.12)
            paint(rgb, latch, lf * b_band * s_flash2 * alive * 1.25)

            paint(rgb, steel, (tf | ff) * h_band * h_lock * pwr * 0.92)
            paint(rgb, ajar, (tf | ff) * h_band * h_ajar * alive * 0.95)
            b_id3 = (b_id + 6) % N_BOLTS
            paint(rgb, steel, bp * b_band * st["bolted"][b_id3] * pwr * 0.55)
            paint(rgb, ajar, bp * b_band * (1.0 - st["bolted"][b_id3]) * alive * 0.58)

        elif act == 2:
            # Act 2: Every Door in the House — all four posts + depth-rail bars + wasp darting across floor
            paint(rgb, steel, rf * b_band * is_locked * pwr * 1.15)
            paint(rgb, ajar, rf * b_band * is_ajar * alive * 1.15)
            paint(rgb, latch, rf * b_band * s_flash * alive * 1.30)

            paint(rgb, steel, lf * b_band * is_locked2 * pwr * 1.08)
            paint(rgb, ajar, lf * b_band * is_ajar2 * alive * 1.10)

            b_id3 = (b_id + 6) % N_BOLTS
            paint(rgb, steel, bp * b_band * st["bolted"][b_id3] * pwr * 0.62)
            paint(rgb, ajar, bp * b_band * (1.0 - st["bolted"][b_id3]) * alive * 0.68)
            paint(rgb, steel, st["depth_rails"] * z_band * z_lock * pwr * 0.65)
            paint(rgb, ajar, st["depth_rails"] * z_band * (1.0 - z_lock) * alive * 0.65)

            if st["kick_age"] < 0.80:
                k_fade = float(np.clip(1.0 - st["kick_age"] / 0.80, 0.0, 1.0))
                wx_run = bar_flip * (1.0 - 2.0 * min(1.0, st["kick_age"] / 0.65))
                paint(rgb, wasp, (ff | tf) * np.clip(1.0 - np.abs(x - wx_run) / 0.34, 0.0, 1.0) * k_fade * alive * 1.20)

        else:
            # Act 3: Chain-Lock Panic — full 3D bolted vault flipping polarity every 8 beats
            active_post = rf if bar_flip > 0 else lf
            other_post = lf if bar_flip > 0 else rf
            paint(rgb, steel, active_post * b_band * is_locked * pwr * 1.20)
            paint(rgb, ajar, active_post * b_band * is_ajar * (0.90 + 0.55 * a_flash) * alive * 1.25)
            paint(rgb, latch, active_post * b_band * s_flash * alive * 1.40)

            paint(rgb, steel, other_post * b_band * is_locked2 * pwr * 0.95)
            paint(rgb, ajar, other_post * b_band * is_ajar2 * alive * 1.05)

            h_alt = ((st["h_bolt_id"] + st["count"]) % 2) == 0
            paint(rgb, steel, (tf | st["top_back"]) * h_band * h_alt * pwr * 0.85)
            paint(rgb, ajar, (ff | st["floor_back"]) * h_band * (~h_alt) * alive * (0.65 + 0.50 * ear.thump))
            paint(rgb, steel, st["depth_rails"] * z_band * (0.45 + 0.45 * st["bass"]) * alive)

        # Snare panic crack: warning red on opposite corner + icy rattle flash
        if st["snap_age"] < 0.55:
            s_fade = float(np.clip(1.0 - st["snap_age"] / 0.55, 0.0, 1.0))
            opp = (x * (-st["wasp_x"]) > 0.60) & front & (np.abs(y) > 0.58)
            paint(rgb, ajar, opp * s_fade * alive * 1.22)
            paint(rgb, latch, ((np.abs(x) > 0.85) & front & (np.abs(y - wy) < 0.22)) * s_fade * alive * 1.05)

        # Crisp drop-entry deadbolt slam bar (never washes out the bolts to plain white)
        if st["drop_age"] < 1.0:
            d_fade = float(np.clip(1.0 - st["drop_age"] / 1.0, 0.0, 1.0))
            d_ring = front & (np.abs(np.abs(y) - (0.95 - 0.85 * st["drop_age"])) < 0.12)
            paint(rgb, steel, d_ring * d_fade * alive * 1.05)
            paint(rgb, wasp, (d_ring & (np.abs(x) > 0.65)) * d_fade * alive * 1.10)

    rgb *= (1.0 - 0.20 * h.shine * (0.35 if raging else 0.85)) * s.light

    # --- 3. HERO: THE TRAPPED WASP & NEURO-BASS RATTLE -----------------------------------------
    if raging:
        w_post = st["right_fpost"] if st["wasp_x"] > 0 else st["left_fpost"]
        wy = float(np.clip(st["wasp_y"] + 0.11 * np.sin(st["clock"] * 30.0 * panic_k), -0.95, 0.95))
        w_core = np.clip(1.0 - np.abs(y - wy) / 0.24, 0.0, 1.0) * w_post
        tail_dir = -float(st["wasp_dir"])
        dist_behind = (y - wy) * tail_dir
        w_tail = np.clip(1.0 - dist_behind / 0.78, 0.0, 1.0) * (dist_behind > 0.0) * w_post * 0.58
        w_mask = np.maximum(w_core, w_tail)
        if second:
            o_post = st["left_fpost"] if st["wasp_x"] > 0 else st["right_fpost"]
            w_mask = np.maximum(w_mask, np.clip(1.0 - np.abs(y + wy) / 0.22, 0.0, 1.0) * o_post * 0.90)
        w_lvl = (0.90 + 0.45 * max(h.level, st["bass"])) * alive * s.hero_light
        k = np.flatnonzero(w_mask > 0.04)
        if k.size:
            w = (w_mask[k] * w_lvl).astype(np.float32)[:, None]
            rgb[k] = rgb[k] * (1.0 - 0.75 * np.minimum(1.0, w)) + wasp * w * 1.35
    else:
        if h.level > 0.35 or st["rattle"] > 0.15:
            jit = 0.06 * np.sin(st["clock"] * 34.0)
            r_band = np.clip(1.0 - np.abs(y - jit) / 0.20, 0.0, 1.0) * st["right_fpost"]
            r_lvl = max(st["rattle"], h.level * 0.85) * alive * s.hero_light
            paint(rgb, latch, r_band * r_lvl * 0.95)
