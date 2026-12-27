"""A stack of lenticular plates parked over the hill. Three smooth lens-shaped clouds hover dead
still one above another in the top of the frame—lilac on top, lit warm apricot from under—while
fine quick wind threads stream straight through them. Down on the floor road, small warm torch
dots blink up politely on the beat and lead melody: hello, hello.

Before the drop the dusk clouds hush as the torches blink faster. On the drop the answer nobody
wanted arrives: all three plates ignite round their rims in alien seafoam-mint, counter-rotate
against each other in crisp saucer port-lights, tilt as one solid stack and shoot straight up,
leaving the county torches swaying wildly in the dark below. Every lead note flashes clearly
across the front rims in call-and-response."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Aliens", "artist": "Evan Pollack", "bpm": 124.0, "seconds": 344}
SWATCHES = {
    "lilac": "#b47cff",
    "apricot": "#ff7e38",
    "wind": "#e8d6ff",
    "torch": "#fff0b4",
    "rim": "#00ffc4",
    "beam": "#d8fff6",
}
KNOBS = {
    "tilt": Knob(1.0, 0.0, 1.8),
    "torches": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "hello": Pad("fire", "torch"),
    "liftoff": Pad("hold", "rim"),
}
TAU = np.float32(2.0 * np.pi)
# Base heights and widths of the three stacked lenticular plates (top, mid, bottom)
PLATE_Y = (0.86, 0.46, 0.08)
PLATE_THICK = (0.11, 0.14, 0.11)
# Six roadside county torches parked along the floor (4 across the front road, 2 on the sides)
TORCH_POS = (
    (-0.82, 0.96), (-0.30, 0.98), (0.30, 0.98), (0.82, 0.96),
    (-0.98, 0.12), (0.98, 0.12),
)


def paint(rgb, col, amt, idx=None):
    """Add colour only where brightness is meaningful."""
    m = np.flatnonzero(amt > 0.02)
    if not m.size:
        return
    a = amt[m].astype(np.float32, copy=False)
    if idx is None:
        rgb[m] += a[:, None] * col
    else:
        rgb[idx[m]] += a[:, None] * col


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.y.astype(np.float32)
    z = at.z.astype(np.float32)
    around = at.around.astype(np.float32)
    lane = at.lane.astype(np.float32)
    grain = at.grain.astype(np.float32)

    floor_idx = np.flatnonzero(y < -0.78)
    front_idx = np.flatnonzero(z > 0.55)
    posts_idx = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.55))
    upper_idx = np.flatnonzero(y > -0.25)

    # Precompute floor distance to each of the 6 roadside torches
    fx, fz = x[floor_idx], z[floor_idx]
    torch_d = [np.hypot(fx - tx, fz - tz).astype(np.float32) for tx, tz in TORCH_POS]
    # Precompute wind thread spatial coordinate on upper cube
    wind_u = (TAU * (x[upper_idx] * 0.85 + z[upper_idx] * 0.45 + 0.35 * lane[upper_idx])).astype(np.float32)

    return {
        "hero": Hero("lead", 270, 950),
        "score": Score(),
        "x": x, "y": y, "z": z, "around": around, "lane": lane, "grain": grain,
        "floor": floor_idx, "front": front_idx, "posts": posts_idx,
        "front_posts": front_posts, "upper": upper_idx, "wind_u": wind_u,
        "torch_d": torch_d,
        "wind_t": 0.0, "rot": 0.0, "sway_t": 0.0,
        "hello": 0.0, "reply": 0.0, "reply_tier": 1, "reply_x": 0.0,
        "slam": 0.0, "kick_t": 9.0, "snare_t": 9.0, "bass": 0.0,
        "torch_blink": np.zeros(len(TORCH_POS), np.float32),
        "next_torch": 0, "beat_n": 0, "tilt_dir": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st["torch_blink"][:] = 0.0
        st.update(
            wind_t=0.0, rot=0.0, sway_t=0.0, hello=0.0, reply=0.0,
            slam=0.0, kick_t=9.0, snare_t=9.0, bass=0.0, beat_n=0,
        )

    alive = min(1.0, 0.12 + 3.2 * f.energy)
    k_tilt = f.knob["tilt"]
    k_torch = f.knob["torches"]
    lift_pad = 1.0 if f.pad["liftoff"].held else 0.0
    if f.pad["hello"].pressed:
        st["hello"] = 1.0
        st["torch_blink"][:] = 1.0
        st["reply"] = max(st["reply"], 0.85)

    raging = (s.storm > 0.5 and s.drops > 0) or lift_pad > 0.5
    second = s.drops >= 2
    fresh_drop = raging and (s.since < 9.5)
    act = 0 if fresh_drop else (s.scene + (1 if second else 0)) % 4
    drive = max(s.drive, lift_pad)

    # Hold build down cleanly in the last 9 beats before a drop so alien rim ignition hits HUGE!
    pre_build = (not raging) and (s.togo < 9.5) and (s.since > 12.0)
    build_hold = float(np.clip((s.togo - 0.5) / 8.5, 0.20, 1.0)) if pre_build else 1.0

    if s.drop:
        st["slam"] = 1.0
        st["reply"] = 1.0
        st["torch_blink"][:] = 1.0

    st["slam"] *= np.exp(-beats / 1.55)
    st["hello"] *= np.exp(-beats / 1.10)
    st["reply"] *= np.exp(-beats / 0.58)
    st["torch_blink"] *= np.exp(-beats / 0.65)
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick_t"] + beats)
    st["snare_t"] = 0.0 if ear.snap else min(9.0, st["snare_t"] + beats)
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    st["wind_t"] += way * beats * (0.95 if not raging else 1.55)
    st["rot"] += way * beats * (0.42 if second and raging else 0.28)
    st["sway_t"] += way * beats * (1.65 if raging else 0.45)

    if ear.beat:
        st["beat_n"] += 1
        # Polite torch blinks up from the road on beats: hello, hello
        t_idx = st["next_torch"] % len(TORCH_POS)
        st["torch_blink"][t_idx] = 1.0
        if pre_build or raging:
            st["torch_blink"][(t_idx + 2) % len(TORCH_POS)] = 0.85
        st["next_torch"] += 1
        if st["beat_n"] % 8 == 0:
            st["tilt_dir"] *= -1.0

    if ear.snap and raging:
        st["tilt_dir"] *= -1.0

    # Hero lead riff note-for-note: pitch picks plate tier (bottom/mid/top) & front horizontal spot!
    if h.note:
        st["reply"] = 1.0
        st["reply_tier"] = int(np.clip(h.pitch * 3.0, 0, 2))
        st["reply_x"] = (h.pitch * 2.0 - 1.0) * 0.82
        # Floor torch blinks up right beneath the hero note
        st["torch_blink"][int(np.clip(h.pitch * 4.0, 0, 3))] = 1.0

    x, y, z = st["x"], st["y"], st["z"]
    around = st["around"]

    # --- 1. Compute plate tilt & vertical lift (dead still before drop; tilt & go up on drop!) ---
    if not raging:
        # DEAD STILL hovering over the hill! Zero tilt, zero vertical lift.
        tilt_x = 0.0
        tilt_z = 0.0
        lift_y = 0.0
    elif fresh_drop:
        # First 8+ beats of the drop tell the full climax:
        # beats 0..3: ignite & counter-rotate level; beats 3..6: tilt as one; beats 6..9: launch up!
        p_t = float(s.since)
        tilt_amt = float(np.clip((p_t - 2.5) / 2.5, 0.0, 1.0)) * 0.55 * k_tilt
        launch = float(np.clip((p_t - 5.5) / 3.0, 0.0, 1.0))
        tilt_x = tilt_amt * st["tilt_dir"]
        tilt_z = 0.22 * tilt_amt
        lift_y = 1.25 * (launch ** 1.6)
    elif act == 1:
        # Every 8 beats: tilt as one solid stack and rocket straight up, leaving contrails!
        ph = (st["beat_n"] % 8 + min(1.0, st["kick_t"])) / 8.0
        tilt_amt = float(np.clip((ph - 0.25) / 0.25, 0.0, 1.0)) * 0.62 * k_tilt
        launch = float(np.clip((ph - 0.52) / 0.36, 0.0, 1.0))
        tilt_x = tilt_amt * st["tilt_dir"]
        tilt_z = 0.25 * tilt_amt
        lift_y = 1.45 * (launch ** 1.5)
    elif act == 2:
        # Low flyover: drops slightly lower over the road with a steady sinister banking tilt
        tilt_x = 0.28 * np.sin(st["rot"] * 2.2) * k_tilt
        tilt_z = 0.16 * np.cos(st["rot"] * 1.6) * k_tilt
        lift_y = -0.34 + 0.12 * ear.thump
    else:
        # Act 0 / Act 3: hovering high, subtle rhythmic banking tilt with counter-rotating rims
        tilt_x = 0.22 * np.sin(st["rot"] * 2.0) * k_tilt * st["tilt_dir"]
        tilt_z = 0.14 * np.cos(st["rot"] * 2.0) * k_tilt
        lift_y = 0.04 * ear.thump

    # --- 2. The three stacked lenticular plates --------------------------------------------------
    # Before drop: smooth dusk clouds (lilac top, apricot under, fine quick wind threads).
    # In drop: alien seafoam-mint rims ignite, counter-rotate against each other, tilt & go up!
    if not raging:
        # Lean, haunting dusk scene (~15-20% lit, ~0.07-0.10 light) so drop explodes wide!
        dusk_gain = alive * build_hold * (0.72 + 0.18 * drive)
        front_w = np.where(z > 0.20, 1.0, 0.34).astype(np.float32)
        for ti, (py0, th) in enumerate(zip(PLATE_Y, PLATE_THICK)):
            dy = y - py0
            # Lenticular lens profile: slightly thicker toward center of front face
            lens_th = th * (1.0 - 0.18 * (x * x))
            in_plate = np.clip(1.0 - np.abs(dy) / lens_th, 0.0, 1.0) * front_w
            # Lilac on top (dy > 0), lit warm apricot from underneath (dy < 0)
            top_side = np.clip(dy / lens_th + 0.5, 0.0, 1.0)
            bot_side = 1.0 - top_side
            paint(rgb, c["lilac"], in_plate * top_side * 0.82 * dusk_gain)
            paint(rgb, c["apricot"], in_plate * bot_side * (0.78 + 0.28 * st["bass"] * drive) * dusk_gain)

        # Fine quick wind threads streaming straight through the motionless plates!
        ui = st["upper"]
        wy = y[ui]
        in_cloud_zone = ((np.abs(wy - 0.86) < 0.11) | (np.abs(wy - 0.46) < 0.13) | (np.abs(wy - 0.08) < 0.11)).astype(np.float32)
        thread = np.clip(np.sin(st["wind_u"] - np.float32(st["wind_t"] * 4.5)) - np.float32(0.70), 0.0, 1.0) * np.float32(3.3)
        paint(rgb, c["wind"], in_cloud_zone * thread * 0.72 * alive * build_hold, ui)

        # Last 4 beats of build (or hello pad): ominous tiny mint rim glint on lowest plate!
        hint = (1.0 - s.togo / 4.2) if (pre_build and s.togo < 4.2) else 0.0
        hint = max(hint, st["hello"] * 0.65)
        if hint > 0.05:
            fi = st["front"]
            center_rim = np.clip(1.0 - np.abs(y[fi] - 0.08) / 0.09, 0.0, 1.0) * np.clip(1.0 - np.abs(x[fi]) / (0.25 + 0.65 * hint), 0.0, 1.0)
            paint(rgb, c["rim"], center_rim * hint * 0.95 * alive, fi)
    else:
        # --- DROP: Alien rims ignite, counter-rotate, tilt as one & launch straight up! ----------
        surge = 1.48 if fresh_drop else 1.02
        d_gain = alive * surge
        # Shared tilted plane offset so all three plates tilt AS ONE solid stack!
        plane_tilt = np.float32(tilt_x) * x + np.float32(tilt_z) * z + np.float32(lift_y)

        for ti, (py0, th) in enumerate(zip(PLATE_Y, PLATE_THICK)):
            dy = y - (np.float32(py0) + plane_tilt)
            # Slightly thicker blazing rim on fresh_drop and kick hits
            rim_th = np.float32(th * (1.28 if fresh_drop else 0.96) + 0.05 * ear.thump)
            in_rim = np.clip(1.0 - np.abs(dy) / rim_th, 0.0, 1.0)
            if not np.any(in_rim > 0.02):
                continue

            # Plates TURN AGAINST EACH OTHER: tier 0 CW, tier 1 CCW, tier 2 CW!
            spin_dir = 1.0 if (ti % 2 == 0) else -1.0
            n_ports = 6.0 if ti == 1 else 4.0
            speed_m = 1.45 if (second or act == 3) else 1.0
            phase = around * np.float32(n_ports) - np.float32(st["rot"] * spin_dir * speed_m * 3.0)
            # Crisp segmented saucer port-lights with clean dark hull gaps between them!
            ports = np.clip((np.sin(TAU * phase) - np.float32(0.05 if fresh_drop else 0.22)) * np.float32(2.6), 0.0, 1.0)
            # Continuous solid rim glow on fresh_drop or kick, crisp segmented ports in groove
            rim_fill = np.float32(0.55 if fresh_drop else 0.18) + np.float32(0.85) * ports

            # Alien seafoam-mint rim + pale lilac top crest + apricot under-glow on bass!
            paint(rgb, c["rim"], in_rim * rim_fill * (0.95 + 0.35 * ear.thump) * d_gain)
            # Upper lip keeps a crisp lilac tint; underside burns apricot on heavy sub-bass!
            if ti == 0 or act == 3:
                paint(rgb, c["lilac"], in_rim * (dy > 0).astype(np.float32) * 0.55 * d_gain)
            if ti == 2 or act == 2:
                paint(rgb, c["apricot"], in_rim * (dy < 0).astype(np.float32) * (0.45 + 0.65 * st["bass"]) * d_gain)
            # Blazing white-mint port cores on snares or fresh drop
            if fresh_drop or st["snare_t"] < 0.45:
                sn_boost = 0.85 if fresh_drop else (1.0 - st["snare_t"] / 0.45) * 0.95
                paint(rgb, c["beam"], in_rim * (ports ** 2.0) * sn_boost * d_gain)

        # Straight-up launch contrails & tractor rings running down the front posts!
        if lift_y > 0.20:
            fp = st["front_posts"]
            exhaust = np.clip((0.95 - np.abs(y[fp] - (lift_y - 0.55))) * 1.4, 0.0, 1.0) * min(1.0, lift_y)
            paint(rgb, c["beam"], exhaust * 0.72 * d_gain, fp)
            paint(rgb, c["apricot"], exhaust * (y[fp] < 0.2).astype(np.float32) * 0.65 * d_gain, fp)

        # Low flyover (act 2) or sub-bass kick: crisp mint tractor ring sweeping down front posts
        if st["kick_t"] < 0.72:
            pi = st["posts"]
            ring_y = 0.90 - 1.95 * (st["kick_t"] / 0.72)
            ring = np.clip(1.0 - np.abs(y[pi] - ring_y) * 5.2, 0.0, 1.0) * (1.0 - st["kick_t"] / 0.72)
            fw = np.where(z[pi] > 0.5, 1.10, 0.45).astype(np.float32)
            paint(rgb, c["rim"] if act != 2 else c["apricot"], ring * fw * 0.90 * d_gain, pi)

        # Second drop: sweeping mint searchlight beam slicing diagonally across the front face
        if second and (fresh_drop or st["bass"] > 0.35):
            fi = st["front"]
            beam_x = np.sin(st["rot"] * 2.8) * 0.85
            cone = np.clip(1.0 - np.abs(x[fi] - beam_x * (0.5 - 0.5 * y[fi])) / 0.16, 0.0, 1.0)
            paint(rgb, c["beam"], cone * (0.35 + 0.50 * st["bass"]) * d_gain, fi)

    # Drop slam ignition ring expanding across all three plates on beat 0
    if st["slam"] > 0.05:
        fi = st["front"]
        rad = np.hypot(x[fi], y[fi] - 0.45)
        wave = np.clip(1.0 - np.abs(rad - (1.0 - st["slam"]) * 1.65) * 4.5, 0.0, 1.0) * st["slam"]
        paint(rgb, c["beam"], wave * 1.25, fi)
        paint(rgb, c["rim"], wave * 0.95, fi)

    # --- 3. County torches on the floor road: blink "hello, hello", sway wildly after lift-off! --
    if k_torch > 0.02:
        fl = st["floor"]
        fx = x[fl]
        t_gain = min(1.5, k_torch) * alive * (1.05 if raging else (0.78 * build_hold))
        for ti, (tx, tz) in enumerate(TORCH_POS):
            blink = float(st["torch_blink"][ti])
            base = 0.22 if not raging else 0.48
            # In the drop (especially during lift-off!), torches sway back & forth excitedly!
            sway_off = 0.24 * np.sin(st["sway_t"] * 2.2 + ti * 1.3) if raging else 0.0
            if sway_off != 0.0:
                d = np.hypot(fx - (tx + sway_off), z[fl] - tz)
            else:
                d = st["torch_d"][ti]
            dot = np.clip(1.0 - d / (0.14 + 0.08 * blink), 0.0, 1.0)
            paint(rgb, c["torch"], dot * (base + 0.95 * blink) * t_gain, fl)

        # Polite upward flashlight glint on lower front posts when torches blink "hello"
        if st["hello"] > 0.08 or (not raging and st["torch_blink"][:4].max() > 0.4):
            fp = st["front_posts"]
            up_glint = np.clip((-0.25 - y[fp]) * 1.6, 0.0, 1.0) * max(st["hello"], float(st["torch_blink"][:4].max()) * 0.55)
            paint(rgb, c["torch"], up_glint * 0.45 * t_gain, fp)

    rgb *= s.light

    # --- 4. HERO: Evan's electro-house lead riff note-for-note across the front rims -------------
    if h.level > 0.12 or st["reply"] > 0.12:
        fi = st["front"]
        ty = PLATE_Y[st["reply_tier"]] + (lift_y * 0.35 if raging else 0.0)
        ty = float(np.clip(ty, -0.75, 0.95))
        rx = st["reply_x"]
        d_sig = np.hypot((x[fi] - rx) * 0.85, (y[fi] - ty) * 1.45)
        sig = np.clip(1.0 - d_sig / (0.28 + 0.14 * h.level), 0.0, 1.0)
        h_gain = (0.78 * h.level + 0.72 * st["reply"]) * alive * s.hero_light * (1.25 if raging else 0.82)
        # Before drop: warm lilac-torch call; in drop: blinding alien beam-mint answer!
        col_h = c["beam"] if raging else c["torch"]
        col_edge = c["rim"] if raging else c["lilac"]
        paint(rgb, col_edge, np.clip(1.0 - d_sig / 0.42, 0.0, 1.0) * h_gain * 0.52, fi)
        paint(rgb, col_h, sig * h_gain, fi)
