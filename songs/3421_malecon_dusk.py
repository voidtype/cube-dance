"""The sea coming over the Malecon at dusk. A low coral-limestone seawall runs along the front floor
edge with three dark notches where courting couples sit, lit by trumpet-gold streetlamps along the
front posts and top front rail. Each jazz piano run sends a rich bottle-blue Atlantic swell rolling
in from behind that climbs the rear and side rails, thumps the seawall, erupts into a tall ragged
fan of white spray from the crest upward, hangs briefly, and patters down onto the road.

Before a drop the sea draws back toward the rear horizon under the quiet seawall and warm lamps. At
the drop the big set arrives: deep bottle-blue surges pound the seawall while ragged white spray
fans leap up the upper posts on the off-beats and vault right across the roof, and the wet road
underneath reflects every streetlamp upside down in rippling gold. Eight-bar scenes shift from
unison breakers to diagonal cross-swells, hanging spray curtains, and surging double sets; the
second drop throws twin fans up all four posts over the roof.
"""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Havana Jazz", "artist": "THEOS", "bpm": 124.0, "seconds": 406}
SWATCHES = {
    "stone": "#9e5c3e",
    "lamp": "#ffbe26",
    "sea": "#0088e8",
    "deep": "#003c80",
    "spray": "#e8fbff",
}
KNOBS = {
    "swell": Knob(1.0, 0.25, 1.5),
    "lamps": Knob(1.0, 0.25, 1.5),
}
PADS = {
    "breaker": Pad("fire", "spray"),
    "lamps": Pad("hold", "lamp"),
}
TAU = 2 * np.pi


def add_idx(rgb, idx, col, amp):
    j = np.flatnonzero(amp > 0.01)
    if j.size:
        rgb[idx[j]] += amp[j].astype(np.float32)[:, None] * col


def setup(cube):
    at = Place(cube)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)

    front_wall = np.flatnonzero((y < -0.78) & (z > 0.72))
    side_floor = np.flatnonzero((y < -0.78) & (z <= 0.72))
    roof_idx = np.flatnonzero(y > 0.78)
    posts_idx = np.flatnonzero(at.post)
    front_posts = np.flatnonzero(at.post & (z > 0.0))
    back_posts = np.flatnonzero(at.post & (z < 0.0))
    top_front = np.flatnonzero((y > 0.78) & (z > 0.72))

    # Three dark notches for courting couples seated along the front Malecon seawall
    fwx = x[front_wall]
    couples = np.ones(front_wall.size, np.float32)
    for cx in (-0.52, 0.04, 0.56):
        couples *= np.clip((np.abs(fwx - cx) - 0.075) * 28.0, 0.0, 1.0)

    lamp_x = np.array([-0.96, -0.34, 0.34, 0.96], np.float32)

    # Pre-sliced coordinates for fast vectorized rendering
    return {
        "hero": Hero("voice", 340, 1280),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "front_wall": front_wall,
        "fwx": fwx,
        "side_floor": side_floor,
        "sfz": z[side_floor],
        "roof_idx": roof_idx,
        "rz": z[roof_idx],
        "rg": at.grain[roof_idx].astype(np.float32),
        "posts_idx": posts_idx,
        "pz": z[posts_idx],
        "py": y[posts_idx],
        "front_posts": front_posts,
        "fpx": x[front_posts],
        "fpy": y[front_posts],
        "fpg": at.grain[front_posts].astype(np.float32),
        "back_posts": back_posts,
        "bpy": y[back_posts],
        "bpg": at.grain[back_posts].astype(np.float32),
        "top_front": top_front,
        "tfx": x[top_front],
        "couples": couples,
        "lamp_x": lamp_x,
        # Dynamic state
        "clock": 0.0,
        "beat_age": 0.0,
        "off_fired": False,
        "swells": [],
        "fans": [],
        "lamp_flare": np.zeros(4, np.float32),
        "wet": 0.15,
        "bass": 0.0,
        "note_cool": 9.0,
        "fan_toggle": 0,
        "drop_flash": 0.0,
    }


def spawn_fan(st, strength, bias=0.0, over_roof=False):
    st["fans"] = st["fans"][-2:] + [[0.0, float(strength), float(bias), bool(over_roof)]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span

    if f.discontinuity:
        st["swells"].clear()
        st["fans"].clear()
        st["lamp_flare"][:] = 0.0
        st["wet"] = 0.15
        st["drop_flash"] = 0.0

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 0.14 + 3.2 * f.energy) if f.energy > 0.002 else 0.0
    if alive <= 0.001:
        return

    st["clock"] += beats * way
    st["note_cool"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    storm = s.storm
    drive = s.drive
    big_set = storm > 0.5 and s.drops > 0
    active_sea = big_set or (storm > 0.68 and s.opened >= 16 and drive > 0.6)
    act = (s.scene + (1 if s.drops >= 2 else 0)) % 4 if active_sea else -1

    swell_k = f.knob["swell"]
    lamp_k = f.knob["lamps"]

    pre_drop = s.togo < 8.0 and s.since > 4.0
    build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.18, 1.0)) if pre_drop else 1.0
    drop_surge = float(np.clip(1.0 - s.since / 14.0, 0.0, 1.0)) if s.drops > 0 else 0.0

    if ear.beat:
        st["beat_age"] = 0.0
        st["off_fired"] = False
    else:
        st["beat_age"] += beats

    # --- Drop trigger: giant Atlantic breaker slams the wall & vaults over the roof ---
    if s.drop:
        st["drop_flash"] = 1.0
        st["wet"] = 1.0
        st["swells"] = [[-0.25, 1.15, 0.0]]
        st["fans"].clear()
        spawn_fan(st, 1.30, bias=0.0, over_roof=True)
        st["lamp_flare"][:] = 1.0

    # --- Controls ---
    if f.pad["breaker"].pressed:
        spawn_fan(st, 1.25, bias=0.0, over_roof=True)
        st["wet"] = min(1.0, st["wet"] + 0.45)

    # --- Hero jazz runs launch incoming bottle-blue swells & flare trumpet-gold lamps ---
    if h.note and st["note_cool"] > 0.38:
        st["note_cool"] = 0.0
        li = int(np.clip(h.pitch * 3.99, 0, 3))
        st["lamp_flare"][li] = 1.0
        if not pre_drop:
            bias = (h.pitch * 2.0 - 1.0) * 0.75
            st["swells"] = st["swells"][-2:] + [[-1.05, 0.95 if active_sea else 0.72, bias]]

    if ear.kick and active_sea and not pre_drop:
        st["fan_toggle"] ^= 1
        bias = (-0.65 if st["fan_toggle"] == 0 else 0.65) if act == 1 else 0.0
        st["swells"] = st["swells"][-2:] + [[-1.05, 1.05 if big_set else 0.80, bias]]

    off_now = active_sea and not pre_drop and (
        (not st["off_fired"] and st["beat_age"] >= 0.48) or ear.snap
    )
    if off_now:
        st["off_fired"] = True
        bias = (-0.6 if (st["fan_toggle"] == 0) else 0.6) if act == 1 else 0.0
        spawn_fan(st, (1.15 if big_set else 0.80) * swell_k, bias=bias, over_roof=big_set or act == 2)
        st["wet"] = min(1.0, st["wet"] + 0.16)

    new_swells = []
    swell_spd = (1.45 if big_set else 1.10) * (0.75 + 0.35 * drive)
    for sw in st["swells"]:
        sw[0] += beats * swell_spd
        if sw[0] >= 1.0:
            spawn_fan(st, sw[1] * swell_k, bias=sw[2], over_roof=big_set)
            st["wet"] = min(1.0, st["wet"] + 0.18)
        else:
            new_swells.append(sw)
    st["swells"] = new_swells

    for fn in st["fans"]:
        fn[0] += beats
    st["fans"] = [fn for fn in st["fans"] if fn[0] < 2.5]

    wet_goal = 0.95 if big_set else (0.52 if active_sea else 0.16)
    st["wet"] += (wet_goal - st["wet"]) * (1.0 - np.exp(-beats / 5.0))
    st["lamp_flare"] *= np.exp(-beats / 0.85)
    st["drop_flash"] *= np.exp(-beats / 1.8)

    # =========================================================================
    # 1. BOTTLE-BLUE ATLANTIC SWELLS (Vivid rolling ocean coming in from behind!)
    # =========================================================================
    sf, sfz = st["side_floor"], st["sfz"]
    ocean_roll = 0.45 + 0.55 * np.sin(sfz * 3.2 - st["clock"] * 1.65)
    add_idx(rgb, sf, c["deep"], ocean_roll * (0.50 + 0.60 * st["bass"] + 0.35 * storm) * build_hold * alive)

    # Tall vivid bottle-blue waves rolling forward along side floor & climbing rear/front posts!
    if st["swells"]:
        p_idx, pz, py = st["posts_idx"], st["pz"], st["py"]
        for sw_z, sw_amp, _bias in st["swells"]:
            w_fl = np.clip(1.0 - np.abs(sfz - sw_z) / 0.52, 0.0, 1.0)
            add_idx(rgb, sf, c["sea"], w_fl * sw_amp * 1.25 * build_hold * alive)
            # Swell lifts visibly up the back & front posts as the wave crest passes!
            h_post = (0.48 + 0.52 * sw_amp) * swell_k
            w_p = np.clip(1.0 - np.abs(pz - sw_z) / 0.52, 0.0, 1.0) * np.clip(((-1.0 + h_post * 1.45) - py) * 5.0, 0.0, 1.0)
            add_idx(rgb, p_idx, c["sea"], w_p * sw_amp * 1.25 * build_hold * alive)

    # Saturated bottle-blue wave body surging up the lower posts during active sets
    fp, fpx, fpy, fpg = st["front_posts"], st["fpx"], st["fpy"], st["fpg"]
    if active_sea and not pre_drop:
        surge_h = -0.08 + 0.52 * st["bass"] + (0.28 if act == 3 else 0.0)
        surge = np.clip((surge_h - fpy) * 4.5, 0.0, 1.0) * (fpy > -0.82)
        add_idx(rgb, fp, c["sea"], surge * (0.85 + 0.35 * drop_surge) * build_hold * alive)
        # Deep blue swell body on the lower back posts too so ocean depth is unmistakable!
        bp, bpy = st["back_posts"], st["bpy"]
        b_surge = np.clip((-0.15 + 0.45 * st["bass"] - bpy) * 4.5, 0.0, 1.0)
        add_idx(rgb, bp, c["deep"], b_surge * 0.90 * build_hold * alive)
        add_idx(rgb, bp, c["sea"], np.clip((0.18 - np.abs(bpy - (-0.25 + 0.45 * st["bass"]))) * 7.0, 0.0, 1.0) * 0.85 * build_hold * alive)

    # =========================================================================
    # 2. THE MALECON SEAWALL & COURTING COUPLES (Front floor rail with notches)
    # =========================================================================
    fw, fwx = st["front_wall"], st["fwx"]
    wall_glow = (0.48 + 0.25 * storm + 0.18 * ear.thump * drive) * st["couples"] * (0.55 + 0.45 * build_hold) * alive
    add_idx(rgb, fw, c["stone"], wall_glow)

    # =========================================================================
    # 3. THE WET ROAD: UPSIDE-DOWN TRUMPET-GOLD LAMP REFLECTIONS
    # =========================================================================
    lamp_pad = 1.0 if f.pad["lamps"].held else 0.0
    wet_amp = max(st["wet"] * (0.32 + 0.68 * storm), lamp_pad) * lamp_k * build_hold * alive
    if wet_amp > 0.04:
        ripple_f = (0.45 + 0.55 * (np.sin(fwx * 22.0 + st["clock"] * 3.8) > -0.25)).astype(np.float32)
        ref_f = np.zeros(fw.size, np.float32)
        for li, lx in enumerate(st["lamp_x"]):
            w = np.clip((0.25 - np.abs(fwx - lx)) * 9.0, 0.0, 1.0) * (0.65 + 0.55 * st["lamp_flare"][li])
            ref_f = np.maximum(ref_f, w)
        add_idx(rgb, fw, c["lamp"], ref_f * ripple_f * st["couples"] * wet_amp * 1.1)

        # Short shimmering upside-down gold ripples near the base of the front posts (leaving mid-post blue!)
        bars = (np.sin(fpy * 21.0 - st["clock"] * 4.5) > 0.05).astype(np.float32)
        post_ref = np.clip((-0.38 - fpy) * 6.0, 0.0, 1.0) * bars
        lr_flare = np.where(fpx < 0, st["lamp_flare"][0], st["lamp_flare"][3])
        add_idx(rgb, fp, c["lamp"], post_ref * (0.60 + 0.55 * lr_flare) * wet_amp * 0.95)

    # =========================================================================
    # 4. RAGGED WHITE SPRAY FANS (Burst from the blue crest up over the roof!)
    # =========================================================================
    if st["fans"]:
        ri, rz, rg = st["roof_idx"], st["rz"], st["rg"]
        bp, bpy, bpg = st["back_posts"], st["bpy"], st["bpg"]
        tick_seed = 0.19 * int(st["clock"] * 6)

        for age, strength, bias, over_roof in st["fans"]:
            if age < 0.55:
                p_up = age / 0.55
                crest_y = -0.35 + 1.50 * (1.0 - (1.0 - p_up) ** 2) * min(1.15, strength)
                # Spray fan rises from the wave crest upward (leaving the bottle-blue wave below visible!)
                band = np.clip((crest_y - fpy) * 8.0, 0.0, 1.0) * np.clip((fpy - (crest_y - 0.72)) * 4.2, 0.0, 1.0)
                ragged = (0.30 + 0.70 * (fpg > 0.32)).astype(np.float32)
                fade = 1.0
            elif age < 1.25:
                hang_p = (age - 0.55) / 0.70
                top_y = 1.05 - 0.18 * hang_p
                bot_y = 0.02 - 0.25 * hang_p
                band = np.clip((top_y - fpy) * 8.0, 0.0, 1.0) * np.clip((fpy - bot_y) * 5.0, 0.0, 1.0)
                ragged = (fpg > 0.38 + 0.18 * hang_p).astype(np.float32) * 0.85 + 0.15
                fade = 1.0 - 0.28 * hang_p
            else:
                fall_p = (age - 1.25) / 1.25
                drop_y = 0.88 - 1.85 * fall_p
                band = np.clip(1.0 - np.abs(fpy - drop_y) / 0.50, 0.0, 1.0)
                ragged = (((fpg + tick_seed) % 1.0) < (0.45 * (1.0 - fall_p))).astype(np.float32)
                fade = (1.0 - fall_p) * 0.90

            side_w = np.clip(1.0 - 0.45 * np.abs(fpx - bias), 0.35, 1.0) if abs(bias) > 0.1 else 1.0
            add_idx(rgb, fp, c["spray"], band * ragged * side_w * strength * fade * build_hold * alive)

            # Over the roof: ragged seafoam arches across top front & side roof rails toward back!
            if over_roof and 0.24 < age < 1.95:
                roof_p = (age - 0.24) / 1.40
                front_z = 1.15 - 2.40 * roof_p
                r_band = np.clip((rz - front_z) * 5.5, 0.0, 1.0) * np.clip((front_z + 0.92 - rz) * 4.0, 0.0, 1.0)
                r_rag = (0.28 + 0.72 * (rg > 0.36)).astype(np.float32)
                r_fade = np.clip(1.0 - max(0.0, roof_p - 0.55) * 1.4, 0.0, 1.0)
                add_idx(rgb, ri, c["spray"], r_band * r_rag * strength * r_fade * (0.95 + 0.25 * drop_surge) * build_hold * alive)

                if (s.drops >= 2 or act == 2) and age > 0.72:
                    bp_p = (age - 0.72) / 1.35
                    bp_y = 1.0 - 1.95 * bp_p
                    bp_band = np.clip(1.0 - np.abs(bpy - bp_y) / 0.46, 0.0, 1.0) * (bpg > 0.42)
                    add_idx(rgb, bp, c["spray"], bp_band * strength * (1.0 - bp_p) * 0.82 * build_hold * alive)

    rgb *= s.light

    # =========================================================================
    # 5. HERO: TRUMPET-GOLD STREET LAMPS ALONG THE MALECON (Always crisp on top!)
    # =========================================================================
    for sign_x, li in ((-1.0, 0), (1.0, 3)):
        fl_l = max(float(st["lamp_flare"][li]), lamp_pad)
        globe = np.clip((0.18 + 0.10 * fl_l - np.abs(fpy - 0.64)) * 16.0, 0.0, 1.0) * (np.sign(fpx) == sign_x)
        amp = globe * (0.85 + 0.55 * fl_l + 0.30 * h.level) * lamp_k * s.hero_light * alive
        j = np.flatnonzero(amp > 0.02)
        if j.size:
            mix = np.clip(globe[j] * 0.9, 0.0, 1.0)[:, None]
            rgb[fp[j]] = rgb[fp[j]] * (1.0 - mix) + amp[j, None] * c["lamp"]

    tf, tfx = st["top_front"], st["tfx"]
    for li in (1, 2):
        lx = float(st["lamp_x"][li])
        fl_l = max(float(st["lamp_flare"][li]), lamp_pad)
        globe = np.clip((0.14 + 0.09 * fl_l - np.abs(tfx - lx)) * 18.0, 0.0, 1.0)
        amp = globe * (0.82 + 0.55 * fl_l + 0.30 * h.level) * lamp_k * s.hero_light * alive
        j = np.flatnonzero(amp > 0.02)
        if j.size:
            mix = np.clip(globe[j] * 0.9, 0.0, 1.0)[:, None]
            rgb[tf[j]] = rgb[tf[j]] * (1.0 - mix) + amp[j, None] * c["lamp"]

    f.light("breaker", c["spray"], 0.25 + 0.75 * max(st["drop_flash"], 0.65 if st["fans"] else 0.0))
    f.light("lamps", c["lamp"], 0.25 + 0.75 * max(lamp_pad, float(st["lamp_flare"].max())))
