"""A six-day indoor velodrome during the Madison hand-sling relay. A banked petrol-teal timber track
tilts round the cube while paired riders in electric cyan and acid lime orbit it: one rests high on
the upper apron while the partner sprints the lower pole-line. In the intro and breakdowns the pack
bunches behind the derny pace bike's amber headlamp. Every synth stab drops the resting rider down
the front banking to lock hands in a bright chartreuse clasp on the front face, slinging their
teammate forward at double speed.

At the drop the lap bell rings in amber across the roof, the derny peels off, and the full peloton
erupts into a high-speed banked sprint: teal boards tilt with the bass, cyan and lime slipstreams
whip round all four faces, and kicks snap lap markers down the front posts. Eight-bar scenes shift
through peloton sprints, crossing twin bankings, steep pursuit angles, and final-lap bell runs; the
second drop opens straight into double-decked counter-banked tracks.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside

API = 1
SONG = {"title": "Feel Busy", "artist": "Rad&Co", "bpm": 128.0, "seconds": 271}
SWATCHES = {
    "timber": "#006478",
    "cyan": "#00ecff",
    "lime": "#b8ff00",
    "clasp": "#f2ffd6",
    "derny": "#ffaa00",
}
KNOBS = {
    "bank": Knob(1.0, 0.25, 1.5),
    "pace": Knob(1.0, 0.35, 1.8),
}
PADS = {
    "sling": Pad("fire", "lime"),
    "bell": Pad("hold", "derny"),
}
TAU = 2 * np.pi


def plane_normal(yaw, pitch, roll):
    """Unit normal of the tilted velodrome plane (equivalent to y-axis of turned())."""
    a, b = np.cos(yaw), np.sin(yaw)
    c, d = np.cos(pitch), np.sin(pitch)
    e, g = np.cos(roll), np.sin(roll)
    return np.array([-g * a + e * d * b, e * c, g * b + e * d * a], np.float32)


def add_mask(rgb, col, amp):
    j = np.flatnonzero(amp > 0.008)
    if j.size:
        rgb[j] += amp[j].astype(np.float32)[:, None] * col


def setup(cube):
    at = Place(cube)
    xyz = cube.xyz.astype(np.float32)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    around = at.around.astype(np.float32)  # 0..1 around cube (z>0 is around 0.25)

    # Front-face emphasis weights (z > 0 is around = 0.25)
    front_w = np.where(z > 0.25, 1.0, np.where(z > -0.4, 0.65, 0.42)).astype(np.float32)
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.0))
    top_rail = np.flatnonzero(y > 0.80)
    bot_rail = np.flatnonzero(y < -0.80)
    front_face = np.flatnonzero(z > 0.72)

    return {
        "hero": Hero("stab", 260, 1300),
        "score": Score(),
        "at": at,
        "xyz": xyz,
        "x": x,
        "y": y,
        "z": z,
        "around": around,
        "front_w": front_w,
        "posts": posts,
        "front_posts": front_posts,
        "top_rail": top_rail,
        "bot_rail": bot_rail,
        "front_face": front_face,
        "grain": at.grain.astype(np.float32),
        # Dynamic state
        "clock": 0.0,
        "lap": 0.0,
        "derny": 0.25,  # starts near front center
        "riders": np.array([0.18, 0.43, 0.68, 0.93], np.float32),
        "boost": np.zeros(4, np.float32),
        "sling_flash": 0.0,
        "sling_x": 0.0,
        "sling_y": 0.0,
        "sling_pair": 0,
        "bell_ring": 0.0,
        "kick_tick": 9.0,
        "lap_mark": 0,
        "bass": 0.0,
        "note_cool": 9.0,
        "bank_yaw": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st["sling_flash"] = 0.0
        st["bell_ring"] = 0.0
        st["boost"][:] = 0.0
        st["kick_tick"] = 9.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy) if f.energy > 0.002 else 0.0
    if alive <= 0.001:
        return

    st["clock"] += beats * way
    st["note_cool"] += beats
    st["kick_tick"] = 0.0 if ear.kick else st["kick_tick"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    storm = s.storm
    drive = s.drive
    # Stay crouched behind the derny in intro/breakdown until the first drop or a sustained loud chorus
    raging = (storm > 0.5 and s.drops > 0) or (storm > 0.72 and s.opened >= 20 and drive > 0.65)
    act = (s.scene + (1 if s.drops >= 2 else 0)) % 4 if raging else -1

    bank_k = f.knob["bank"]
    pace_k = f.knob["pace"]

    pre_drop = s.togo < 8.0 and s.since > 4.0
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.18, 1.0)) if pre_drop else 1.0
    drop_surge = float(np.clip(1.0 - s.since / 12.0, 0.0, 1.0)) if s.drops > 0 else 0.0

    # --- Drop trigger: the lap bell rings and all riders sling into full sprint! ---
    if s.drop:
        st["bell_ring"] = 1.0
        st["sling_flash"] = 1.0
        st["sling_x"] = 0.0
        st["sling_y"] = 0.15
        st["boost"][:] = 1.0

    # --- Controls ---
    if f.pad["sling"].pressed:
        st["sling_flash"] = 1.0
        st["sling_x"] = float(np.sin(st["clock"] * 1.7) * 0.65)
        st["sling_y"] = 0.10
        st["boost"][st["sling_pair"] % 4] = 1.0
        st["sling_pair"] += 1

    # --- Hero stabs & snares trigger Madison hand-slings on the front banking! ---
    if (h.note and st["note_cool"] > 0.42) or (ear.snap and raging and st["note_cool"] > 0.35):
        st["note_cool"] = 0.0
        idx_r = st["sling_pair"] % 4
        st["sling_pair"] += 1
        st["boost"][idx_r] = 1.0
        st["sling_flash"] = 1.0 if raging else 0.78
        # Clasp lands visibly across the front face based on stab pitch
        st["sling_x"] = float((h.pitch * 2.0 - 1.0) * 0.85)
        st["sling_y"] = float(-0.25 + 0.55 * (idx_r % 2))

    st["sling_flash"] *= np.exp(-beats / 0.55)
    st["bell_ring"] *= np.exp(-beats / 2.2)
    st["boost"] *= np.exp(-beats / 1.8)

    # --- Orbital motion of riders & derny pace bike ---
    base_speed = (0.14 if raging else 0.055) * (0.65 + 0.65 * drive) * pace_k
    if pre_drop:
        base_speed *= 0.65
    st["derny"] = (st["derny"] + beats * 0.065 * pace_k * way) % 1.0
    st["bank_yaw"] += beats * (0.28 if raging else 0.08) * pace_k * way

    # Riders advance around the cube; in act 1 alternating riders sprint opposite directions!
    dirs = np.array([1.0, -1.0, 1.0, -1.0], np.float32) if (act == 1 or s.drops >= 2 and act == 3) else np.ones(4, np.float32)
    speeds = base_speed * (1.0 + 0.85 * st["boost"]) * dirs * way
    st["riders"] = (st["riders"] + beats * speeds) % 1.0

    if ear.kick and raging:
        st["lap_mark"] = (st["lap_mark"] + 1) % 4

    xyz, x, y, z = st["xyz"], st["x"], st["y"], st["z"]
    around = st["around"]

    # =========================================================================
    # 1. BANKED VELODROME TRACK (Tilted 3D timber-teal slabs via fast dot product)
    # =========================================================================
    tilt = (0.48 + 0.34 * st["bass"] + (0.28 if act == 2 else 0.0)) * bank_k
    yaw = st["bank_yaw"] if raging else (0.35 * np.sin(st["clock"] * 0.18))
    n1 = plane_normal(yaw, tilt, 0.18 * np.sin(st["clock"] * 0.35))
    half1 = (0.25 if raging else 0.14) * (0.75 + 0.25 * bank_k)
    d1 = np.abs(xyz @ n1) - half1

    # Crisp timber planks & stayer's cyan stripe along the banked track edge
    track1 = inside(d1, edge=0.04)
    planks = (0.55 + 0.45 * (np.sin(around * TAU * 12.0 - st["clock"] * 2.5) > -0.1)).astype(np.float32)
    track_gain = (0.25 + 0.64 * storm + 0.26 * drop_surge) * st["front_w"] * build_hold * alive
    add_mask(rgb, c["timber"], track1 * planks * track_gain)

    # Stayer's crisp cyan racing line on the rim of the banking (strongest on front face)
    border1 = np.clip(1.0 - np.abs(d1) / 0.068, 0.0, 1.0)
    add_mask(rgb, c["cyan"], border1 * (0.22 + 0.68 * storm) * st["front_w"] * build_hold * alive)

    # Second counter-banked track in act == 1 or second drop!
    double_deck = raging and (act == 1 or s.drops >= 2)
    if double_deck:
        n2 = plane_normal(-yaw + 0.7, -tilt * 0.92, -0.22)
        d2 = np.abs(xyz @ n2) - 0.21 * (0.75 + 0.25 * bank_k)
        track2 = inside(d2, edge=0.04)
        cross = track1 * track2
        add_mask(rgb, c["timber"], track2 * (1.0 - track1) * planks * (0.62 + 0.25 * drop_surge) * st["front_w"] * build_hold * alive)
        # Where the two bankings intersect on the frame, crisp chartreuse sprint line glows!
        add_mask(rgb, c["lime"], cross * (0.95 + 0.35 * ear.thump) * build_hold * alive)

    # =========================================================================
    # 2. KICK LAP MARKERS (Crisp teal/amber timing ticks on the front posts!)
    # =========================================================================
    if raging and st["kick_tick"] < 0.75:
        fp = st["front_posts"]
        # Alternating down-stroke / up-stroke timing gates on the front posts
        gate_y = 1.0 - 2.3 * st["kick_tick"] if (st["lap_mark"] % 2 == 0) else -1.0 + 2.3 * st["kick_tick"]
        gate = np.clip(1.0 - np.abs(y[fp] - gate_y) * 5.2, 0.0, 1.0) * (1.0 - st["kick_tick"] / 0.75)
        gate_col = c["derny"] if (act == 3 or drop_surge > 0.35) else c["cyan"]
        rgb[fp] += (gate * (0.95 + 0.3 * drop_surge) * build_hold * alive)[:, None] * gate_col

    # =========================================================================
    # 3. THE RIDERS & SLIPSTREAMS (Paired Cyan & Acid Lime racers orbiting!)
    # =========================================================================
    # In calm/intro: only 2 riders drafting slowly; in drop: all 4 sprinting with long slipstreams!
    n_riders = 4 if raging else 2
    tail_len = (0.14 if raging else 0.075) * (0.7 + 0.45 * pace_k)
    # Track height at each LED's azimuth so riders visibly ride ON the banked track + resting apron
    for r_idx in range(n_riders):
        pos = float(st["riders"][r_idx])
        d_dir = float(dirs[r_idx])
        # Distance behind rider along their travel direction
        lag = ((pos - around) * d_dir) % 1.0
        # Sharp aerodynamic head + fading slipstream tail
        head = np.clip(1.0 - np.minimum(lag, 1.0 - lag) / 0.032, 0.0, 1.0)
        tail = np.clip(1.0 - lag / (tail_len * (1.0 + 0.65 * st["boost"][r_idx])), 0.0, 1.0) * (lag < 0.45)

        # Pair 0 & 2 sprint low/mid on the banking; Pair 1 & 3 rest high on the upper apron (dropping down on slings!)
        if r_idx % 2 == 0:
            # Sprinting partner: hugs the banked track plane (plus lower rail)
            band = np.clip(1.0 - np.abs(d1) / 0.42, 0.0, 1.0)
            if double_deck and r_idx == 2:
                band = np.maximum(band, np.clip(1.0 - np.abs(d2) / 0.42, 0.0, 1.0))
        else:
            # Resting partner high on the upper apron, swooping down on hand-slings!
            apron_y = 0.88 - 0.78 * st["sling_flash"]
            band = np.clip(1.0 - np.abs(y - apron_y) / 0.46, 0.0, 1.0)

        rider_col = c["cyan"] if (r_idx % 2 == 0) else c["lime"]
        amp = (head * 1.15 + tail * 0.62) * band * (0.72 + 0.45 * storm + 0.35 * st["boost"][r_idx]) * build_hold * alive
        add_mask(rgb, rider_col, amp)
        # Bright crisp nose tip on each rider
        add_mask(rgb, c["clasp"], head * band * (0.45 + 0.45 * st["boost"][r_idx]) * build_hold * alive)

    # =========================================================================
    # 4. THE DERNY PACE BIKE (Intro / Breakdown / Pre-drop amber headlamp)
    # =========================================================================
    if not raging or st["bell_ring"] > 0.05 or f.pad["bell"].held:
        # In calm/intro/build, the derny cruises the lower track with an amber headlamp beam
        if not raging:
            lag_d = (st["derny"] - around) % 1.0
            beam = np.clip(1.0 - np.minimum(lag_d, 1.0 - lag_d) / 0.055, 0.0, 1.0)
            wake = np.clip(1.0 - lag_d / 0.14, 0.0, 1.0) * 0.45
            low_band = (y < -0.55).astype(np.float32) + np.clip(1.0 - np.abs(y + 0.45) / 0.40, 0.0, 1.0) * 0.65
            add_mask(rgb, c["derny"], (beam + wake) * low_band * (0.85 + 0.35 * ear.thump) * alive)

        # Lap bell ring: expanding amber ring from the top front rail on drops or Bell pad!
        bell_amt = max(st["bell_ring"], 0.85 if f.pad["bell"].held else 0.0)
        if bell_amt > 0.03:
            if f.pad["bell"].held:
                pulse_y = 1.0 - 2.0 * ((st["clock"] * 0.75) % 1.0)
                ring = np.clip(1.0 - np.abs(y - pulse_y) * 5.0, 0.0, 1.0) * st["front_w"]
                add_mask(rgb, c["derny"], ring * 0.95 * alive)
            else:
                ring_y = 1.0 - 2.2 * (1.0 - st["bell_ring"])
                ring = np.clip(1.0 - np.abs(y - ring_y) * 4.5, 0.0, 1.0)
                add_mask(rgb, c["derny"], ring * st["bell_ring"] * 1.3 * alive)
                # Also rim the top rail golden right as the bell hits
                rgb[st["top_rail"]] += c["derny"] * (st["bell_ring"] * 0.75 * alive)

    # Smooth fade before drops via Score.light
    rgb *= s.light

    # =========================================================================
    # 5. HERO: THE MADISON HAND-SLING CLASP (Front face chartreuse-white burst!)
    # =========================================================================
    if st["sling_flash"] > 0.04:
        ff = st["front_face"]
        sx, sy = st["sling_x"], st["sling_y"]
        dist_f = np.hypot(x[ff] - sx, y[ff] - sy)
        reach = 0.28 + 1.05 * (1.0 - st["sling_flash"] * 0.52)
        clasp_ring = np.clip(1.0 - np.abs(dist_f - reach * 0.58) * 4.2, 0.0, 1.0)
        clasp_core = np.clip((0.48 - dist_f) * 4.2, 0.0, 1.0)
        sf = st["sling_flash"] * s.hero_light * alive
        lime_amp = np.clip(clasp_ring * 1.25 + clasp_core * 0.72, 0.0, 1.0) * sf
        core_amp = clasp_core * sf * 1.0
        rgb[ff] = rgb[ff] * (1.0 - 0.55 * lime_amp[:, None]) + lime_amp[:, None] * c["lime"] + core_amp[:, None] * c["clasp"]

    # Hi-hat spoke glints along the bottom rail during full sprint
    if raging and ear.air > 0.28:
        br = st["bot_rail"]
        glint = (st["grain"][br] + 0.37 * int(st["clock"] * 4)) % 1.0 < (0.24 * ear.air * storm)
        rgb[br] += (glint.astype(np.float32) * 0.85 * build_hold * alive)[:, None] * c["cyan"]

    f.light("sling", c["lime"], 0.25 + 0.75 * st["sling_flash"])
    f.light("bell", c["derny"], 0.25 + 0.75 * max(st["bell_ring"], float(f.pad["bell"].held)))
