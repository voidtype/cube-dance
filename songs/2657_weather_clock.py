"""Four days into the week on a barograph weather clock. A pale cream drum wrapped in squared
millimeter paper turns slowly inside the cube while one fine brass-vermilion arm rests on the
front face, recording air pressure in wet indigo ink. Days one through three trace a calm wavy
line still visible as the drum carries it around the back; by day four the pressure starts to sag.

Before the drop the cream paper dims and the nib trembles on the cliff edge. On the drop the storm
passes through: the pen plunges straight off a cliff from the top edge to the bottom, scratches
madly along the low-pressure floor in cyclone-blue and wet indigo, and climbs back in one long
shaky curve across the glowing squared cream drum."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Day 4: CNK",
    "artist": "Hugh Hardie",
    "bpm": 174.0,
    "seconds": 223,
}
SWATCHES = {
    "cream": "#fff0cc",
    "grid": "#c8b288",
    "indigo": "#3058ff",
    "storm": "#4cd0ff",
    "nib": "#ff6228",
}
KNOBS = {
    "pressure": Knob(0.0, -0.8, 0.8),
    "ink": Knob(1.0, 0.3, 1.8),
}
PADS = {
    "cliff": Pad("fire", "storm"),
    "rewind": Pad("hold", "cream"),
}

RING = 256  # angular cells wrapping 360 deg around the turning paper drum


def _add(rgb, tone, mask, idx=None):
    hit = np.flatnonzero(mask > 0.008)
    if hit.size:
        rgb[hit if idx is None else idx[hit]] += mask[hit, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    # Angle around the drum with 0.0 right at front-center (x=0, z=+1)
    # arctan2(x, z) gives 0 at +z (front), +pi/2 at +x (right), pi at -z (back), -pi/2 at -x (left)
    theta = (np.arctan2(x, z) / (2.0 * np.pi)) % 1.0
    posts = np.flatnonzero(at.post)
    front = np.flatnonzero(z > 0.72)
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    front_top = np.flatnonzero((z > 0.72) & (y > 0.78))
    front_bot = np.flatnonzero((z > 0.72) & (y < -0.78))
    rails = np.flatnonzero(~at.post)
    # Pre-seed the rotating paper drum with 3 calm slightly wavy days (Monday-Wednesday!)
    t_seed = np.linspace(0.0, 1.0, RING, endpoint=False, dtype=np.float32)
    seed_trace = (0.52 + 0.14 * np.sin(t_seed * 6.0 * np.pi) + 0.06 * np.cos(t_seed * 14.0 * np.pi)).astype(np.float32)
    seed_age = np.linspace(0.0, 1.0, RING, endpoint=False, dtype=np.float32)
    return {
        "hero": Hero("voice", 400, 920),
        "score": Score(),
        "at": at,
        "x": x, "y": y, "z": z,
        "theta": theta.astype(np.float32),
        "posts": posts,
        "front": front,
        "front_posts": front_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "rails": rails,
        "depth": np.where(z > 0.65, 1.0, np.where(z > -0.65, 0.62, 0.36)).astype(np.float32),
        "post_z": np.where(z[posts] > 0.5, 1.15, 0.55).astype(np.float32),
        # Rotating barograph drum buffers
        "seed_trace": seed_trace,
        "seed_age": seed_age,
        "trace": seed_trace.copy(),
        "ink_wet": np.full(RING, 0.55, np.float32),
        "drum": 0.0,        # drum rotation angle (0..1)
        "pen_y": 0.56,      # current pen vertical position (-1..+1)
        "prev_y": 0.56,
        "last_cell": 0,
        "cliff_age": 99.0,  # beats since cliff drop started
        "kick_t": 9.0,
        "snare_t": 9.0,
        "note_glow": 0.0,
        "clock": 0.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    p_shift = float(f.knob["pressure"])
    ink_k = float(f.knob["ink"])

    if f.discontinuity:
        st["trace"][:] = st["seed_trace"]
        st["ink_wet"][:] = 0.55
        st.update(drum=0.0, pen_y=0.56, prev_y=0.56, last_cell=0, cliff_age=99.0, kick_t=9.0, snare_t=9.0, note_glow=0.0)

    rev = -1.0 if (f.reverse or f.pad["rewind"].held) else 1.0
    way = 0.0 if f.freeze else rev
    st["clock"] += beats * way
    alive = min(1.0, max(0.30 if f.energy > 0.01 else 0.0, 3.2 * f.energy))
    raging = s.storm > 0.5 and s.drops > 0
    driving = s.drive > 0.45
    act = s.scene % 4

    # Hold the build down cleanly over the last 8 beats before drop (110.4s)
    pre_drop = (s.togo < 9.0) and (s.since > 8.0) and not raging
    cliff_edge = float(np.clip((9.0 - s.togo) / 7.5, 0.0, 1.0)) if pre_drop else 0.0
    build_dim = 1.0 - 0.78 * cliff_edge

    # --- Triggers: drop cliff, cliff pad, kicks, snares, liquid synth notes ---
    if s.drop or f.pad["cliff"].pressed:
        st["cliff_age"] = 0.0

    st["cliff_age"] += beats
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else st["kick_t"] + beats
    st["snare_t"] = 0.0 if ear.snap else st["snare_t"] + beats
    if h.note:
        st["note_glow"] = 1.0
    st["note_glow"] = max(st["note_glow"] * np.exp(-beats / 0.55), 0.45 * h.level * h.on)

    # --- Advance the turning drum & compute barograph pen height ---
    # Drum turns steadily: 1 full week in ~64 beats (faster during intense DnB storm!)
    drum_speed = (1.0 / 48.0) if (raging or driving) else (1.0 / 96.0)
    st["drum"] = (st["drum"] + beats * drum_speed * way) % 1.0

    # Target pen height: calm wavy Days 1-3 -> sagging Day 4 -> CLIFF DROP -> mad bottom scratch -> long shaky climb!
    ca = st["cliff_age"]
    if ca < 1.8:
        # PLUNGES OFF A CLIFF from top edge (+0.88) straight to bottom (-0.90)!
        frac = min(1.0, ca / 1.1)
        target_y = 0.88 - 1.78 * (frac * frac)
    elif ca < 16.0:
        # SCRATCHES MADLY along the low-pressure bottom floor!
        scratch = 0.28 * np.sin(st["clock"] * 4.5) + 0.22 * ear.thump - 0.16 * ear.crack + 0.20 * st["note_glow"]
        target_y = -0.82 + scratch
    elif ca < 48.0:
        # CLIMBS BACK in one long shaky curve over the cream paper!
        climb = (ca - 16.0) / 32.0
        shaky = (0.18 * np.sin(st["clock"] * 3.1) + 0.14 * ear.rumble) * (1.0 - 0.4 * climb)
        target_y = -0.78 + 1.38 * climb + shaky
    elif pre_drop:
        # Day 4 sagging onto the cliff edge, hovering taut near top-mid right before plunging
        target_y = 0.72 - 0.15 * cliff_edge + 0.06 * np.sin(st["clock"] * 5.0)
    elif driving:
        # Full-power liquid DnB verses (before/after the main cliff): active sagging & rolling pressure waves!
        sag = -0.10 - 0.25 * np.sin(st["clock"] * 0.18)
        wave = 0.34 * np.sin(st["clock"] * 0.75) + 0.22 * ear.rumble * (1.0 if ear.beats % 4 < 2 else -1.0)
        target_y = sag + wave + 0.18 * (h.pitch - 0.5)
    else:
        # Calm Monday-Wednesday wavy high-pressure line
        target_y = 0.52 + 0.18 * np.sin(st["clock"] * 0.35) + 0.10 * (h.pitch - 0.5)

    target_y = float(np.clip(target_y + p_shift, -0.94, 0.94))
    pen_tau = 0.08 if ca < 2.0 else 0.18
    st["prev_y"] = st["pen_y"]
    st["pen_y"] += (target_y - st["pen_y"]) * (1.0 - np.exp(-beats / pen_tau))

    # Write current pen height into the rotating drum buffer at head cell = 0 (mapped via drum offset)
    head = int(st["drum"] * RING) % RING
    # Fill any cells stepped over this frame so trace is continuous
    step_cnt = (head - st["last_cell"]) % RING
    if 0 < step_cnt < 16:
        for step in range(1, step_cnt + 1):
            idx_c = (st["last_cell"] + step) % RING
            st["trace"][idx_c] = st["pen_y"]
            st["ink_wet"][idx_c] = 1.0
    else:
        st["trace"][head] = st["pen_y"]
        st["ink_wet"][head] = 1.0
    st["last_cell"] = head
    # Ink gently dries as it rotates around the back, staying clearly visible all week!
    st["ink_wet"] = np.maximum(0.38, st["ink_wet"] * np.exp(-beats / 36.0))

    # --- 1. The Rotating Squared-Paper Cream Drum (crisp graph lines, NOT a solid wash!) ---
    u = (st["theta"] - st["drum"]) % 1.0
    # 7 razor-crisp vertical day-divider rulings rotating around the drum
    day_grid = np.clip(1.0 - np.abs((u * 7.0) % 1.0 - 0.5) * 2.0 / 0.14, 0.0, 1.0)
    # 5 crisp horizontal millibar rulings along the 4 vertical posts
    mb_grid = np.clip(1.0 - np.abs(((y[st["posts"]] + 1.0) * 2.5) % 1.0 - 0.5) * 2.0 / 0.13, 0.0, 1.0)

    cream_boost = 1.45 if (raging or ca < 40.0) else (1.12 if driving else 0.80)
    grid_pow = alive * build_dim * cream_boost
    ri = st["rails"]
    _add(rgb, c["cream"] * 0.80 + c["grid"] * 0.20, day_grid[ri] * (0.58 + 0.42 * ear.thump * s.drive) * grid_pow * st["depth"][ri], ri)
    po = st["posts"]
    _add(rgb, c["grid"] * 0.35 + c["cream"] * 0.65, mb_grid * (0.54 + 0.42 * ear.rumble * s.drive) * grid_pow * st["post_z"], po)

    # Warm cream chart parchment gleams on the squared grid lines around the active storm curve!
    if raging or ca < 40.0:
        fr = st["front"]
        parch = day_grid[fr] * (0.55 + 0.45 * ear.thump) * alive * (1.40 if ca < 24.0 else 0.92)
        near_curve = np.clip(1.0 - np.abs(y[fr] - st["pen_y"]) / 0.48, 0.0, 1.0)
        _add(rgb, c["cream"], parch * near_curve * 0.95, fr)

    # --- 2. The Wet-Indigo Barograph Ink Trace (wrapping 360 deg around the turning drum!) ---
    cell_idx = ((st["drum"] - st["theta"]) % 1.0 * RING).astype(np.int32) % RING
    trace_y = st["trace"][cell_idx]
    wet = st["ink_wet"][cell_idx]
    line_w = (0.24 if (raging or driving) else 0.18) * np.clip(ink_k, 0.5, 1.6)
    ink_posts = np.clip(1.0 - np.abs(y[po] - trace_y[po]) / line_w, 0.0, 1.0)
    low_p = np.clip((-trace_y[po] - 0.15) / 0.72, 0.0, 1.0)
    ink_val = ink_posts * np.maximum(0.58, wet[po]) * (1.15 + 0.45 * ear.rumble * s.drive) * st["post_z"] * alive * (1.0 - 0.52 * cliff_edge)
    _add(rgb, c["indigo"], ink_val * (1.0 - 0.45 * low_p), po)
    _add(rgb, c["storm"], ink_val * (0.72 * low_p + (0.42 if raging else 0.12 * s.drive)), po)

    # Top & bottom rails catch the wet-indigo ink curve when pressure crests high or plunges low
    hi_trace = np.clip((trace_y[ri] - 0.46) / 0.44, 0.0, 1.0) * (y[ri] > 0.5)
    lo_trace = np.clip((-trace_y[ri] - 0.32) / 0.52, 0.0, 1.0) * (y[ri] < -0.5)
    rail_ink = (hi_trace * 0.95 + lo_trace * 1.25) * np.maximum(0.55, wet[ri]) * st["depth"][ri] * alive * build_dim
    _add(rgb, c["indigo"], rail_ink * (1.0 - 0.55 * lo_trace), ri)
    _add(rgb, c["storm"], rail_ink * (0.85 * lo_trace + (0.28 if raging else 0.0)), ri)

    # --- 3. Liquid DnB Rhythm & Cliff-Drop Spectacle (kicks, snares, bass!) ---
    if ca < 4.5:
        fp = st["front_posts"]
        cliff_top = max(st["pen_y"], -0.90)
        in_cliff = (y[fp] >= cliff_top - 0.16).astype(np.float32) if ca < 1.8 else np.ones(fp.size, np.float32)
        fade = float(np.exp(-max(0.0, ca - 1.3) / 1.4))
        _add(rgb, c["storm"] * 0.65 + c["indigo"] * 0.35, in_cliff * fade * 1.50 * alive, fp)
        if ca >= 0.7:
            fb = st["front_bot"]
            sp = np.clip(1.0 - np.abs(np.abs(x[fb]) - (ca - 0.7) * 1.2) / 0.36, 0.0, 1.0)
            _add(rgb, c["storm"] * 0.7 + c["cream"] * 0.3, sp * fade * 1.50 * alive, fb)

    if driving or raging:
        go = s.drive * alive * build_dim
        # Kick: crisp millibar pressure wave sweeping UP or DOWN all 4 posts in indigo/storm-blue
        if st["kick_t"] < 0.85:
            ky = (-1.0 + 2.3 * st["kick_t"]) if (raging and ca >= 16.0) else (1.0 - 2.3 * st["kick_t"])
            ring = np.clip(1.0 - np.abs(y[po] - ky) / (0.26 if raging else 0.20), 0.0, 1.0)
            k_col = c["storm"] if raging else (c["indigo"] * 0.65 + c["storm"] * 0.35)
            _add(rgb, k_col, ring * st["post_z"] * go * (1.35 if raging else 1.10), po)

        # Snare: vivid brass-vermilion & cream pen-arm scratch zipping across the front rails!
        if st["snare_t"] < 0.52:
            sn_fade = float(np.exp(-st["snare_t"] / 0.20))
            target_rail = st["front_bot"] if (st["pen_y"] < 0.0 or ca < 18.0) else st["front_top"]
            sc_x = np.sin(st["clock"] * 7.5) * 0.70
            scratch = np.clip(1.0 - np.abs(x[target_rail] - sc_x) / (0.52 if raging else 0.40), 0.0, 1.0)
            _add(rgb, c["nib"] * 0.55 + c["cream"] * 0.45, scratch * sn_fade * go * (1.45 if raging else 1.18), target_rail)

        # Bass rumble: crisp rolling wet-indigo crest on the active front rail during loud DnB sections
        surge_r = st["front_bot"] if st["pen_y"] < 0.1 else st["front_top"]
        wob = np.clip(np.sin(x[surge_r] * 4.5 + st["clock"] * 2.4 * way) - 0.25, 0.0, 1.0).astype(np.float32)
        _add(rgb, c["indigo"] * 0.55 + c["storm"] * 0.45, wob * (0.55 + 0.55 * ear.rumble) * go * (1.28 if raging else 0.92), surge_r)

    rgb *= s.light

    # --- 4. Hero last: The Fine Brass-Vermilion Pen Arm & Nib on the Front Face ---
    # Pen arm rests horizontally across the front posts at y == pen_y, flaring on every synth/piano note!
    fp = st["front_posts"]
    nib_w = 0.18 + 0.14 * st["note_glow"] + (0.08 if raging else 0.0)
    nib_m = np.clip(1.0 - np.abs(y[fp] - st["pen_y"]) / nib_w, 0.0, 1.0)
    # Right front post carries the glowing brass nib; left front post carries the live ink shadow
    is_right = (x[fp] > 0).astype(np.float32)
    nib_pow = alive * s.hero_light * (0.95 + 0.45 * st["note_glow"]) * (1.0 - 0.25 * cliff_edge)
    _add(rgb, c["nib"], nib_m * (0.45 + 0.75 * is_right) * nib_pow, fp)
    # Crisp bright cream-hot tip right at the exact ink contact point
    tip_m = np.clip(1.0 - np.abs(y[fp] - st["pen_y"]) / 0.065, 0.0, 1.0) * is_right
    _add(rgb, c["cream"], tip_m * (0.85 + 0.55 * st["note_glow"]) * alive * s.hero_light, fp)

    # When a liquid synth note hits, send a crisp horizontal ink-ripple across the front rail closest to pen_y
    if st["note_glow"] > 0.08:
        hr = st["front_top"] if st["pen_y"] >= 0.0 else st["front_bot"]
        span_w = 0.25 + 0.55 * h.level
        bar = np.clip((span_w - np.abs(x[hr] - (h.pitch - 0.5) * 1.1)) * 7.5, 0.0, 1.0)
        _add(rgb, c["storm"] * 0.5 + c["nib"] * 0.5, bar * st["note_glow"] * alive * s.hero_light * (1.10 if raging else 0.80) * (1.0 - 0.35 * cliff_edge), hr)

    f.light("cliff", c["storm"], 0.25 + 0.75 * float(np.exp(-st["cliff_age"] / 2.5)))
    f.light("rewind", c["cream"], 0.30 + 0.70 * float(f.pad["rewind"].held))
