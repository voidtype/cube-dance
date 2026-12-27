"""The shrine at Ise that is pulled down every twenty years and built again next door.

Before the drop, one half of the cube holds a raised shrine of weathered silver-grey timber
with crossed roof-beams at the top corners, while the other half is an empty plot of raked
white pebbles with a single short heart-pillar post. On the drums, white-robed figures march
in file across the front gap carrying fresh pale-gold hinoki beams: as each silver timber
goes out on the old side, a fresh golden beam lights on the new side. Before the drop all
lamps darken for the night crossing while one veiled white shape glides across the gap; at
the drop the new house blazes in cypress gold and ceremonial hearth amber while the old side
lies flat as pebbles. On the next drop, the entire ritual reverses and crosses back.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ritual", "artist": "J Majik, Wickaman", "bpm": 175.0, "seconds": 337}
SWATCHES = {
    "cedar": "#8898ac",
    "pebble": "#dfe8f2",
    "cypress": "#ffc642",
    "hearth": "#ff5e12",
    "veil": "#ffffff",
}
KNOBS = {
    "timber": Knob(1.0, 0.4, 1.5),
    "procession": Knob(1.0, 0.3, 2.0),
}
PADS = {
    "crossing": Pad("fire", "veil"),
    "swap": Pad("toggle", "cypress"),
}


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
    top_rail = (y > 0.78) & (~at.post)
    floor_rail = (y < -0.78) & (~at.post)
    top_front = top_rail & front
    floor_front = floor_rail & front
    # Discrete horizontal timber beam tiers (8 tiers from stilted floor y=-0.62 up to roof y=0.98)
    beam_f = np.clip((y + 0.65) / 1.65 * 8.0, 0.0, 7.999)
    beam_id = beam_f.astype(np.int32)
    beam_local = np.abs((beam_f % 1.0) - 0.5).astype(np.float32)
    pebble_grain = (at.grain > 0.54).astype(np.float32)
    crowd_calm = np.where(z > 0.30, 1.0, np.where(z > -0.30, 0.25, 0.08)).astype(np.float32)
    crowd_drop = np.where(z > 0.30, 1.0, np.where(z > -0.30, 0.62, 0.42)).astype(np.float32)
    return {
        "hero": Hero("stab", 260, 750),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "post": at.post,
        "diag": cube.diagonals,
        "front": front,
        "top_rail": top_rail,
        "floor_rail": floor_rail,
        "top_front": top_front,
        "floor_front": floor_front,
        "beam_id": beam_id,
        "beam_local": beam_local,
        "pebble_grain": pebble_grain,
        "crowd_calm": crowd_calm,
        "crowd_drop": crowd_drop,
        "clock": 0.0,
        "march": 0.0,
        "count": 0,
        "carried": 0.12,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "veil_age": 99.0,
        "stab_age": 9.0,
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
            clock=0.0, march=0.0, count=0, carried=0.12,
            kick_age=9.0, snap_age=9.0, bass=0.0, veil_age=99.0, stab_age=9.0, note_gap=9.0,
        )

    alive = min(1.0, 3.2 * f.energy)
    timb_k = float(f.knob["timber"])
    proc_k = float(f.knob["procession"])

    st["clock"] += beats * way
    st["march"] += beats * way * proc_k * (0.28 + 0.55 * s.drive)
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    st["veil_age"] += beats
    st["stab_age"] += beats
    st["note_gap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))

    if ear.beat:
        st["count"] += 1
        if s.storm < 0.45:
            st["carried"] = min(0.85, st["carried"] + (0.024 if s.drive > 0.35 else 0.012))

    if f.pad["crossing"].pressed:
        st["veil_age"] = 0.0

    if s.drop:
        st["veil_age"] = 0.0
        st["carried"] = 0.12
        st["stab_age"] = 0.0

    if h.note and st["note_gap"] > 0.28:
        st["note_gap"] = 0.0
        st["stab_age"] = 0.0

    raging = s.storm > 0.45 and s.drops > 0
    tighten = float(np.clip((9.5 - s.togo) / 8.0, 0.0, 1.0)) if s.togo < 10.5 else 0.0

    # Which half is OLD (u < 0) vs NEW (u > 0)? Flips every drop!
    base_side = 1.0 if (s.drops == 0 or (s.drops % 2 == 1)) else -1.0
    if not raging and s.drops > 0:
        base_side = 1.0 if (s.drops % 2 == 0) else -1.0
    if f.pad["swap"].active:
        base_side *= -1.0

    x, y, z = st["x"], st["y"], st["z"]
    u = x * base_side
    front, top_rail, floor_rail = st["front"], st["top_rail"], st["floor_rail"]
    cedar, pebble, cypress, hearth, veil = c["cedar"], c["pebble"], c["cypress"], c["hearth"], c["veil"]
    act = (s.scene + max(0, s.drops - 1)) % 4
    bar_flip = 1.0 if (st["count"] // 8) % 2 == 0 else -1.0

    old_half = u < -0.10
    new_half = u > 0.10

    # --- 1. DISMANTLING & REBUILDING (Intro, Bridges, Breakdowns, Pre-Drop Night) --------------
    if not raging:
        # Hold calm/pre-drop sections restrained and twilight-dim so the drop explodes 3x brighter!
        night_dim = 1.0 - 0.85 * tighten
        active = alive * night_dim
        cc = st["crowd_calm"]
        slat_calm = (st["beam_local"] < (0.21 * timb_k)).astype(np.float32)

        # Old raised silver-grey timber house on front-left (stilted above y=-0.58)
        cut_tier = int(st["carried"] * 6.0)
        old_wall = old_half & st["post"] & (y > -0.58) & (st["beam_id"] >= cut_tier)
        old_roof = old_half & ((st["top_front"] & (u < -0.22)) | (st["diag"] & (y > 0.62) & front))
        paint(rgb, cedar, (old_wall * slat_calm * 0.56 + old_roof * 0.58) * cc * active)

        # Empty plot on the new side: quiet raked white pebbles + one short heart-pillar post
        peb = new_half & st["floor_front"]
        paint(rgb, pebble, peb * (0.18 + 0.44 * st["pebble_grain"]) * active)
        heart_post = (u > 0.68) & front & st["post"] & (y < -0.25)
        paint(rgb, pebble, heart_post * (0.48 + 0.25 * ear.thump) * active)

        # Fresh pale-gold hinoki beams raised one by one as old tiers disappear
        if cut_tier > 0:
            new_wall = new_half & st["post"] & (y > -0.58) & (st["beam_id"] < cut_tier)
            paint(rgb, cypress, new_wall * slat_calm * cc * active * (0.50 + 0.25 * s.drive))

        # White-robed figures marching in file across the front floor gap carrying fresh golden beams
        file_p = (u * 1.45 - st["march"] * 0.65) % 1.0
        robes = np.clip(1.0 - np.abs(file_p - 0.5) / 0.10, 0.0, 1.0) * st["floor_front"]
        beams = np.clip(1.0 - np.abs(file_p - 0.65) / 0.08, 0.0, 1.0) * st["floor_front"]
        paint(rgb, pebble, robes * active * (0.55 + 0.30 * s.drive))
        paint(rgb, cypress, beams * active * (0.52 + 0.30 * s.drive))

        # High-drive bridge/build drums (e.g. 53s-87s): rhythmic drum accents without washing out
        if s.drive > 0.35 and st["kick_age"] < 0.80:
            k_fade = float(np.clip(1.0 - st["kick_age"] / 0.80, 0.0, 1.0))
            paint(rgb, cypress, (new_half & st["top_front"]) * k_fade * s.drive * active * 0.62)
        if s.drive > 0.35 and st["snap_age"] < 0.55:
            s_fade = float(np.clip(1.0 - st["snap_age"] / 0.55, 0.0, 1.0))
            paint(rgb, pebble, (st["diag"] & (y > 0.60) & front) * s_fade * s.drive * active * 0.72)

        # Night crossing before drop: lamps go dark and one veiled white shape glides into the gap!
        if tighten > 0.15:
            veil_u = -0.82 + 0.82 * tighten
            shroud = np.clip(1.0 - np.abs(u - veil_u) / 0.18, 0.0, 1.0) * front
            paint(rgb, veil, shroud * tighten * alive * 0.80)

    # --- 2. THE BLAZING NEW SHRINE (Drops & Rolling DnB Chorus) --------------------------------
    else:
        cd = st["crowd_drop"]
        beam_slat = (st["beam_local"] < (0.31 * timb_k)).astype(np.float32)

        # On beat 1 of the drop, the veiled crossing sweeps briskly across the new side (0.0 -> 1.1 in 0.5 beats)
        # so the new shrine blazes IMMEDIATELY on beat 1!
        if st["veil_age"] < 1.2:
            v_pos = -0.10 + 1.35 * min(1.0, st["veil_age"] / 0.55)
            shroud = np.clip(1.0 - np.abs(u - v_pos) / 0.20, 0.0, 1.0) * front
        else:
            shroud = None

        shrine_pwr = (1.02 + 0.38 * ear.thump + 0.28 * st["bass"]) * alive
        peb_old = old_half & floor_rail
        peb_shimmer = (0.42 + 0.58 * st["pebble_grain"]) * (0.72 + 0.35 * ear.thump)

        if act == 0:
            # Act 0: The New House Blazes in Cypress Gold & Hearth Amber while the Old Lies Down as Pebbles
            new_pillars = new_half & st["post"]
            new_roof = new_half & (top_rail | (st["diag"] & (y > 0.52)))
            new_floor = new_half & floor_rail
            # Full blazing hinoki pillars, roof ridge, eaves, and warm ceremonial hearth floor
            paint(rgb, cypress, (new_pillars * (0.50 + 0.55 * beam_slat) + new_roof * 1.22) * cd * shrine_pwr)
            paint(rgb, hearth, (new_floor * 1.05 + (new_half & st["diag"]) * 0.90) * cd * (0.72 + 0.55 * st["bass"]) * alive)
            # Old half lies flat as raked white pebbles along the floor + dim short cedar stump
            paint(rgb, pebble, peb_old * peb_shimmer * cd * alive)
            paint(rgb, cedar, (old_half & st["post"] & (y < -0.52) & front) * 0.45 * alive)

        elif act == 1:
            # Act 1: Torchlight Procession — blazing shrine + ceremonial fire files marching across front rails
            new_struct = new_half & (st["post"] | top_rail)
            paint(rgb, cypress, new_struct * (0.48 + 0.55 * beam_slat) * cd * shrine_pwr * 1.08)
            paint(rgb, hearth, (new_half & floor_rail) * cd * (0.70 + 0.50 * st["bass"]) * alive)
            t_phase = (u * 2.1 - st["clock"] * 0.72) % 1.0
            torches = np.clip(1.0 - np.abs(t_phase - 0.5) / 0.16, 0.0, 1.0) * (st["floor_front"] | st["top_front"])
            paint(rgb, hearth, torches * alive * (0.90 + 0.45 * ear.thump))
            paint(rgb, veil, (torches > 0.72) * alive * 0.90)
            paint(rgb, pebble, peb_old * peb_shimmer * cd * alive * 0.90)

        elif act == 2:
            # Act 2: Crossed Roof Rafters (Chigi & Katsuogi) — architectural crown + bass hearth pillar
            rafter = ((x * 3.5 + 0.25 * st["clock"] * bar_flip) % 1.0) < (0.46 * timb_k)
            paint(rgb, cypress, (top_rail & new_half) * cd * shrine_pwr * 1.22)
            paint(rgb, hearth, (top_rail & old_half & rafter) * cd * (0.70 + 0.55 * st["bass"]) * alive)
            paint(rgb, cypress, (new_half & st["post"]) * (0.48 + 0.55 * beam_slat) * cd * shrine_pwr * 1.08)
            paint(rgb, hearth, (new_half & floor_rail) * cd * (0.65 + 0.45 * st["bass"]) * alive)
            paint(rgb, pebble, peb_old * peb_shimmer * cd * alive * 0.95)
            paint(rgb, hearth, (old_half & st["post"] & (y < -0.15 + 0.72 * st["bass"])) * front * alive * 0.98)

        else:
            # Act 3: The Twenty-Year Turning — golden rafters alternate polarity every 8 beats
            hot_side = (u * bar_flip) > 0.08
            cool_side = (u * bar_flip) < -0.08
            paint(rgb, cypress, (hot_side & (st["post"] | top_rail)) * (0.48 + 0.55 * beam_slat) * cd * shrine_pwr * 1.15)
            paint(rgb, hearth, (hot_side & (floor_rail | st["diag"])) * cd * (0.72 + 0.48 * st["bass"]) * alive)
            paint(rgb, cedar, (cool_side & st["post"] & (y > 0.05)) * beam_slat * cd * alive * 0.68)
            paint(rgb, pebble, (cool_side & floor_rail) * peb_shimmer * cd * alive * 0.95)

        # --- Big kick & snare ceremonial events ---
        if st["kick_age"] < 0.95:
            k_fade = float(np.clip(1.0 - st["kick_age"] / 0.95, 0.0, 1.0))
            rise_y = -0.95 + 2.15 * min(1.0, st["kick_age"] / 0.72)
            k_bolt = np.clip(1.0 - np.abs(y - rise_y) / 0.25, 0.0, 1.0) * (new_half & st["post"])
            paint(rgb, hearth, k_bolt * cd * k_fade * alive * 1.30)
            p_wave = np.clip(1.0 - np.abs((-u) - 1.15 * st["kick_age"]) / 0.22, 0.0, 1.0) * peb_old
            paint(rgb, veil, p_wave * cd * k_fade * alive * 1.05)

        if st["snap_age"] < 0.60:
            s_fade = float(np.clip(1.0 - st["snap_age"] / 0.60, 0.0, 1.0))
            chigi = st["diag"] & (y > 0.55) & front
            paint(rgb, veil, chigi * s_fade * alive * 1.25)
            paint(rgb, cypress, (st["top_front"] & new_half) * s_fade * alive * 0.90)

        if shroud is not None:
            v_fade = float(np.clip(1.0 - st["veil_age"] / 1.2, 0.0, 1.0))
            paint(rgb, veil, shroud * v_fade * alive * 1.45)

    rgb *= (1.0 - 0.20 * h.shine * (0.40 if raging else 0.85)) * s.light

    # --- 3. HERO: RITUAL STABS (Crossed Roof-Beams & Top Ridge Blaze) --------------------------
    stab_lvl = max(float(np.exp(-st["stab_age"] / 0.60)), 0.70 * h.level * h.on) * alive * s.hero_light
    if stab_lvl > 0.05:
        if raging:
            # In the drop: crossed roof-beams at top front corners + blazing ridge beam on the new half
            chigi_top = st["diag"] & (y > 0.58) & front
            ridge = st["top_front"] & new_half
            paint(rgb, veil * 0.55 + cypress * 0.55, (chigi_top * 0.95 + ridge * 0.68) * stab_lvl)
        else:
            # Before the drop: restrained glint ONLY on the old shrine's crossed corner beams (holds build dark!)
            chigi_old = st["diag"] & (y > 0.62) & front & old_half
            paint(rgb, pebble * 0.60 + cypress * 0.45, chigi_old * stab_lvl * 0.72 * (1.0 - 0.70 * tighten))
