"""Rain that never gets here (virga), until the drop breaks the drought. A heavy plum cloud shelf
hangs along the top rails while bent grey-lilac streaks fall from it and evaporate halfway down
the posts over a dry floor of cracked ochre earth. Each phrase the streaks reach a hand lower
before being pulled back.

Before the drop the cloud tightens dark and a single blue tear hangs on the front post. On the
drop one cold blue drop hits the front-right corner, turning the cracked ochre to glistening wet
black outward from that corner as the whole cloudburst slams down to the floor in slanted storm-
blue rain curtains, splash rings, and driving squalls."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "No More - Culture Shock vs Josh Parkinson",
    "artist": "Culture Shock/Josh Parkinson",
    "bpm": 174.0,
    "seconds": 284,
}
SWATCHES = {
    "plum": "#8c2478",
    "lilac": "#c6aee4",
    "ochre": "#dc8c26",
    "rain": "#0e9cff",
    "glint": "#d4f2ff",
}
KNOBS = {
    "wind": Knob(1.0, -2.0, 2.0),
    "squall": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "drop": Pad("fire", "rain"),
    "drought": Pad("hold", "ochre"),
}


def _add(rgb, tone, mask, idx=None):
    hit = np.flatnonzero(mask > 0.008)
    if hit.size:
        rgb[hit if idx is None else idx[hit]] += mask[hit, None] * tone


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    top = np.flatnonzero(y > 0.78)
    floor = np.flatnonzero(y < -0.78)
    front = np.flatnonzero(z > 0.72)
    front_top = np.flatnonzero((z > 0.72) & (y > 0.78))
    posts = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    # Distance from the front-right bottom corner (+1, -1, +1) where the first cold drop lands!
    hit_c = np.array([1.0, -1.0, 1.0], np.float32)
    d_hit = np.linalg.norm(p - hit_c, axis=1).astype(np.float32)
    # Also front-left bottom corner (-1, -1, +1) for alternating drops
    hit_c2 = np.array([-1.0, -1.0, 1.0], np.float32)
    d_hit2 = np.linalg.norm(p - hit_c2, axis=1).astype(np.float32)
    # Cracked ochre mud pattern on floor rails: distinct dry plates with bold dark cracks between them
    plate = (np.abs(np.sin(x[floor] * 4.8 + z[floor] * 3.5 + 0.8 * at.lane[floor])) > 0.38).astype(np.float32)
    ochre_tex = plate * (0.72 + 0.28 * at.grain[floor])
    # Per-run rain streak offset (smooth continuous long streaks per chord, no noisy LED grain!)
    streak_off = (at.lane * 6.283).astype(np.float32)
    return {
        "hero": Hero("voice", 360, 1080),
        "score": Score(),
        "at": at,
        "x": x, "y": y, "z": z,
        "top": top,
        "floor": floor,
        "front": front,
        "front_top": front_top,
        "posts": posts,
        "front_posts": front_posts,
        "d_hit": d_hit,
        "d_hit2": d_hit2,
        "ochre_tex": ochre_tex,
        "streak_off": streak_off,
        "depth": np.where(z > 0.65, 1.0, np.where(z > -0.65, 0.58, 0.32)).astype(np.float32),
        "post_z": np.where(z[posts] > 0.5, 1.15, 0.52).astype(np.float32),
        "top_z": np.where(z[top] > 0.5, 1.15, 0.38).astype(np.float32),
        "fl_z": np.where(z[floor] > 0.5, 1.15, 0.38).astype(np.float32),
        # Weather state
        "fall": 0.0,
        "wet_age": 99.0,    # beats since cold blue drop hit corner
        "wet_side": 1,      # alternates front-right / front-left across drops
        "wet_level": 0.0,   # 0 = dry cracked ochre, 1 = soaked wet black
        "kick_t": 9.0,
        "snare_t": 9.0,
        "snare_dir": 1.0,
        "voice_glow": 0.0,
        "voice_x": 0.0,
        "splashes": [],
        "clock": 0.0,
        "drops_n": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    x, y, z = st["x"], st["y"], st["z"]
    wind_k = float(f.knob["wind"])
    squall_k = float(f.knob["squall"])
    drought_held = bool(f.pad["drought"].held)

    if f.discontinuity:
        st.update(wet_age=99.0, wet_level=0.0, kick_t=9.0, snare_t=9.0, voice_glow=0.0)
        st["splashes"].clear()

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    st["clock"] += beats * way
    alive = min(1.0, max(0.28 if f.energy > 0.01 else 0.0, 3.4 * f.energy))
    raging = (s.storm > 0.5 and s.drops > 0) and not drought_held
    act = s.scene % 4

    # Hold the build down cleanly over the last 8 beats before drop
    pre_drop = (s.togo < 9.0) and (s.since > 8.0) and not raging
    tension = float(np.clip((9.0 - s.togo) / 7.5, 0.0, 1.0)) if pre_drop else 0.0
    build_dim = 1.0 - 0.68 * tension

    # --- Drop: one cold blue drop hits front corner -> wet-black spreads -> full cloudburst! ---
    if s.drop or f.pad["drop"].pressed:
        st["wet_age"] = 0.0
        if s.drop:
            st["drops_n"] += 1
        st["wet_side"] = 1 if (st["drops_n"] % 2 == 1) else -1
        st["splashes"] = [[0.0, 1.0 if st["wet_side"] > 0 else -1.0]]

    st["wet_age"] += beats
    st["kick_t"] = 0.0 if (ear.kick or s.drop) else st["kick_t"] + beats
    if ear.snap:
        st["snare_t"] = 0.0
        st["snare_dir"] = -st["snare_dir"]
    else:
        st["snare_t"] += beats

    # Track wet vs dry ground (dries back to cracked ochre during long calm breakdowns!)
    want_wet = 1.0 if (raging or st["wet_age"] < 8.0) and not drought_held else 0.0
    wet_tau = 0.6 if want_wet > st["wet_level"] else 4.5
    st["wet_level"] += (want_wet - st["wet_level"]) * (1.0 - np.exp(-beats / wet_tau))

    # Hero ("voice"): pulls virga lower before drop, splashes icy drops across front in downpour
    if h.note:
        st["voice_glow"] = 1.0
        st["voice_x"] = (h.pitch - 0.5) * 1.6
        if raging:
            st["splashes"] = st["splashes"][-2:] + [[0.0, st["voice_x"]]]
    st["voice_glow"] = max(st["voice_glow"] * np.exp(-beats / 0.55), 0.45 * h.level * h.on)

    # Rain fall speed (gentle eerie drift in virga, torrential 174 BPM slam in downpour)
    fall_speed = (1.65 + 0.55 * ear.rumble) if raging else (0.55 + 0.25 * s.drive)
    st["fall"] += beats * fall_speed * way

    # --- 1. Bruised Plum Cloud Shelf along Top Rails ---
    tp = st["top"]
    # Brooding thunderhead banks along the top shelf with dark cloud gaps between them
    billow = np.clip(1.35 * np.sin(x[tp] * 3.0 - z[tp] * 2.0 + st["clock"] * 0.42) + 0.25, 0.0, 1.0).astype(np.float32)
    cloud_pow = billow * (0.52 + 0.45 * ear.rumble * s.drive + 0.25 * ear.thump) * st["top_z"] * alive * build_dim
    if pre_drop:
        cloud_pow *= np.where(z[tp] > 0.5, 0.85, 0.15).astype(np.float32)
    cloud_col = c["plum"] * (0.82 if not raging else 0.72) + c["rain"] * (0.0 if not raging else 0.28 * ear.thump)
    _add(rgb, cloud_col, cloud_pow * (1.10 if raging else 0.82), tp)

    # --- 2. Cracked Ochre Floor -> Turned to Wet Black from the Front Corner Outward! ---
    fl = st["floor"]
    d_corner = st["d_hit"] if st["wet_side"] > 0 else st["d_hit2"]
    # Wetness radius races outward from the front corner at drop!
    wet_r = st["wet_age"] * 1.15 if st["wet_age"] < 6.0 else (9.0 if st["wet_level"] > 0.5 else 0.0)
    fl_d = d_corner[fl]
    # Dry mask: 1 where rain hasn't reached yet, 0 where ochre has gone to wet black!
    dry_mask = np.clip((fl_d - wet_r) * 3.5, 0.0, 1.0) * (1.0 - 0.88 * st["wet_level"])
    ochre_val = st["ochre_tex"] * dry_mask * st["fl_z"] * alive * build_dim * 0.86
    _add(rgb, c["ochre"], ochre_val, fl)

    # Glistening cold-blue wet front where the dark wet spot spreads across the ochre!
    if st["wet_age"] < 5.5:
        rim = np.clip(1.0 - np.abs(fl_d - wet_r) / 0.30, 0.0, 1.0)
        fade = float(np.exp(-st["wet_age"] / 2.2))
        _add(rgb, c["rain"] * 0.65 + c["glint"] * 0.35, rim * fade * 1.55 * alive, fl)
        # First beat: blazing cold-blue splash right on the impact front corner!
        if st["wet_age"] < 2.2:
            impact = np.clip((0.62 - d_corner) * 4.5, 0.0, 1.0) * float(np.exp(-st["wet_age"] / 0.75))
            _add(rgb, c["glint"] * 0.55 + c["rain"] * 0.45, impact * 1.55 * alive)

    # --- 3. Virga Streaks (before drop) vs Hard Downpour (after drop!) ---
    po = st["posts"]
    px, py, pz = x[po], y[po], z[po]
    # Wind bend: long continuous streaks curve smoothly as they fall!
    wind_dir = wind_k * (st["snare_dir"] if (raging and act == 1) else 1.0)
    bend = 0.52 * wind_dir * ((1.0 - py) ** 1.45)
    # Long smooth continuous falling streaks (1.15 cycles per post height, crisp heads & tapering tails)
    phase = (py * 1.15 + st["fall"] * 0.78 + bend * px + st["streak_off"][po]) % 1.0
    streak_w = (0.36 if raging else 0.26) * np.clip(squall_k, 0.4, 1.6)
    streak = np.clip(1.0 - phase / max(0.08, streak_w), 0.0, 1.0) * (phase < streak_w)

    if not raging:
        # VIRGA: Rain that never gets here!
        # Each 16-beat phrase, streaks creep a hand lower, then evaporate and pull back up!
        phrase_step = (ear.beats // 16) % 4
        reach_y = 0.26 - 0.22 * phrase_step - 0.14 * st["voice_glow"]
        retract = 0.20 * np.sin((st["clock"] % 8.0) / 8.0 * np.pi)
        cut_y = float(np.clip(reach_y - retract, -0.55, 0.48))
        evap = np.clip((py - cut_y) / 0.45, 0.0, 1.0)
        if pre_drop:
            single_post = ((px * st["wet_side"] > 0.5) & (pz > 0.5)).astype(np.float32)
            tear_y = 0.75 - 1.55 * tension
            tear = np.clip(1.0 - np.abs(py - tear_y) / 0.22, 0.0, 1.0) * single_post
            _add(rgb, c["rain"] * 0.75 + c["glint"] * 0.25, tear * 1.30 * alive, po)
            evap *= 0.30 * (1.0 - 0.6 * tension)
        virga_val = streak * evap * st["post_z"] * alive * (0.76 + 0.32 * ear.thump * s.drive)
        _add(rgb, c["lilac"], virga_val, po)
    else:
        # THE CLOUDBURST! Streaks slam all the way to the wet-black floor!
        go = s.drive * alive
        # Full-height saturated storm-blue rain curtains hammering all 4 posts
        pour_col = c["rain"] * 0.85 + c["lilac"] * 0.15
        pour_val = streak * (0.72 + 0.52 * ear.rumble + 0.38 * ear.thump) * st["post_z"] * go * 1.25
        _add(rgb, pour_col, pour_val, po)

        # Kick: heavy cold-blue downpour bolt crashing top -> bottom + bouncing floor puddle ripple!
        if st["kick_t"] < 0.95:
            ky = 1.0 - 2.25 * st["kick_t"]
            bolt = np.clip(1.0 - np.abs(py - ky) / 0.32, 0.0, 1.0)
            _add(rgb, c["rain"] * 0.70 + c["glint"] * 0.30, bolt * st["post_z"] * go * 1.35, po)
            if st["kick_t"] > 0.28:
                sp_r = (st["kick_t"] - 0.28) * 2.2
                puddle = np.clip(1.0 - np.abs(np.abs(x[fl]) - sp_r) / 0.26, 0.0, 1.0)
                fade = float(np.clip(1.0 - (st["kick_t"] - 0.28) / 0.67, 0.0, 1.0))
                _add(rgb, c["rain"], puddle * fade * st["fl_z"] * go * 1.25, fl)

        # Snare: horizontal wind-driven squall sheet slashing across the front face & rails!
        if st["snare_t"] < 0.60:
            sn_fade = float(np.exp(-st["snare_t"] / 0.22))
            fr = st["front"]
            diag = x[fr] * st["snare_dir"] * 0.7 + y[fr] * 0.7
            sweep = -1.2 + st["snare_t"] * 4.2
            slash = np.clip(1.0 - np.abs(diag - sweep) / 0.26, 0.0, 1.0)
            _add(rgb, c["glint"] * 0.65 + c["rain"] * 0.35, slash * sn_fade * go * 1.35, fr)

        # Scene variety across the 4 long DnB chorus scenes (every 8 bars)
        if act == 1:
            # Driving diagonal squall cutting across the entire 3D frame!
            diag_all = (x * 0.65 * wind_dir + y * 0.75 + st["fall"] * 0.65) % 1.0
            sheet = (diag_all < 0.16).astype(np.float32)
            _add(rgb, c["rain"], sheet * (0.45 + 0.55 * ear.rumble) * go * 0.80 * st["depth"])
        elif act == 2:
            # Wet-black floor glints with concentric cold-blue raindrop ripples
            rip_fl = np.clip(np.sin(d_corner[fl] * 8.5 - st["clock"] * 4.2) - 0.35, 0.0, 1.0).astype(np.float32)
            _add(rgb, c["rain"] * 0.75 + c["glint"] * 0.25, rip_fl * st["fl_z"] * go * 1.10, fl)
        elif act == 3:
            # Deluge switch-up: tall icy splash fountains shooting UP the front posts from the wet floor!
            fp = st["front_posts"]
            fount_h = -1.0 + 1.45 * (0.35 + 0.65 * ear.thump + 0.35 * ear.rumble)
            fount = np.clip((fount_h - y[fp]) * 4.5, 0.0, 1.0) * (0.55 + 0.45 * np.sin(y[fp] * 10.0 - st["clock"] * 5.0))
            _add(rgb, c["glint"] * 0.45 + c["rain"] * 0.55, fount * go * 0.95, fp)

    rgb *= s.light

    # --- 4. Hero last: Vocal phrases ("No More") as silver-lilac virga pulls / icy front splashes ---
    if st["voice_glow"] > 0.05:
        ft = st["front_top"]
        span_w = 0.28 + 0.52 * h.level
        bar = np.clip((span_w - np.abs(x[ft] - st["voice_x"] * 0.55)) * 7.5, 0.0, 1.0)
        v_col = (c["glint"] * 0.6 + c["rain"] * 0.4) if raging else (c["lilac"] * 0.75 + c["glint"] * 0.25)
        _add(rgb, v_col, bar * st["voice_glow"] * alive * s.hero_light * (1.15 if raging else 0.88) * (1.0 - 0.35 * tension), ft)

    # Expanding icy splash crowns on the front face when vocal hits during the downpour
    keep_sp = []
    fr = st["front"]
    for sp in st["splashes"]:
        sp[0] += beats * 1.45
        if sp[0] < 2.2:
            keep_sp.append(sp)
            d_sp = np.hypot(x[fr] - sp[1] * 0.6, y[fr] + 1.0)
            ring = np.clip(1.0 - np.abs(d_sp - sp[0] * 1.1) / 0.16, 0.0, 1.0)
            fade = float(np.clip(1.0 - sp[0] / 2.2, 0.0, 1.0))
            _add(rgb, c["glint"] * 0.65 + c["rain"] * 0.35, ring * fade * alive * s.hero_light * 1.20, fr)
    st["splashes"] = keep_sp

    f.light("drop", c["rain"], 0.25 + 0.75 * float(np.exp(-st["wet_age"] / 2.0)))
    f.light("drought", c["ochre"], 0.30 + 0.70 * float(1.0 - st["wet_level"]))
