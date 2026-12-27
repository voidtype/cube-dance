"""A steelworker hanging off a high girder sixty storeys above the city.

Cold cobalt steel marks the top front girder while four warm fingertips cling to its rail above
distant twinkling sodium street lights along the bottom frame. Each vocal phrase makes the grip
strain whiter, and in the build the fingers slip away one by one until only one holds on in the dark.
At the drop the last finger lets go: sixty storeys of golden city floors tear upward along the posts
and a second hand clamps the wrist dead still across the front face. While the drums pound, kicks
launch skyscraper floors up the posts, snares snap orange-white clamps dead still across the front
truss, and the bass drives hot amber stress along the lower beams. On the second drop twin shafts
rush in opposite directions and twin rescue clamps lock both upper and lower front corners."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Holdin' On - Skrillex & Nero Remix",
    "artist": "I See MONSTAS",
    "bpm": 174.01,
    "seconds": 237,
}
SWATCHES = {
    "cobalt": "#0a3de0",
    "steel": "#4ca0ff",
    "grip": "#ff6e10",
    "white": "#fff2d8",
    "city": "#ffba24",
    "weld": "#ff2808",
}
KNOBS = {
    "wind": Knob(1.0, 0.3, 2.0),
    "grip": Knob(1.0, 0.3, 1.5),
}
PADS = {
    "slip": Pad("fire", "white"),
    "clamp": Pad("hold", "grip"),
}
FINGERS = np.array([-0.62, -0.21, 0.21, 0.62], np.float32)


def add(rgb, col, mask, where=None):
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += col[k] * w


def stamp(rgb, col, mask, where=None, cut=0.85):
    """Carve darkness beneath the shape first so complementary colours never muddy into pink."""
    lit = np.flatnonzero(mask > 0.008)
    if lit.size:
        idx = lit if where is None else where[lit]
        w = mask[lit].astype(np.float32)
        keep = 1.0 - cut * np.minimum(1.0, w)
        rgb[idx] *= keep[:, None]
        for k in range(3):
            rgb[idx, k] += col[k] * w


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    top_front = np.flatnonzero((y > 0.85) & (z > 0.85) & ~at.corner)
    bot_front = np.flatnonzero((y < -0.85) & (z > 0.85) & ~at.corner)
    top_rails = np.flatnonzero((y > 0.86) & ~at.post & ~at.corner)
    bot_rails = np.flatnonzero((y < -0.86) & ~at.post & ~at.corner)
    front_posts = np.flatnonzero(at.post & (z > 0.78))
    back_posts = np.flatnonzero(at.post & (z < -0.78))
    posts = np.flatnonzero(at.post)
    front_all = np.flatnonzero(z > 0.78)
    side_rails = np.flatnonzero(~at.post & (np.abs(z) < 0.82))
    city_idx = np.flatnonzero((y < -0.76) & (~at.post | (y < -0.60)))
    front_top_c = np.flatnonzero(at.corner & (z > 0.5) & (y > 0.5))
    front_bot_c = np.flatnonzero(at.corner & (z > 0.5) & (y < -0.5))
    return {
        "hero": Hero("voice", 320, 1350),
        "score": Score(),
        "at": at,
        "xyz": cube.xyz.astype(np.float32),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "top_front": top_front,
        "bot_front": bot_front,
        "top_rails": top_rails,
        "bot_rails": bot_rails,
        "front_posts": front_posts,
        "back_posts": back_posts,
        "posts": posts,
        "front_all": front_all,
        "side_rails": side_rails,
        "city_idx": city_idx,
        "front_top_c": front_top_c,
        "front_bot_c": front_bot_c,
        "city_phase": at.grain[city_idx] * 6.283,
        "city_pick": (at.grain[city_idx] > 0.44) & (np.abs(x[city_idx]) < 0.96),
        "clock": 0.0,
        "rush": 0.0,
        "plunge": 99.0,
        "slip_pad": 99.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "clamp_y": 0.10,
        "clamp_side": 1,
        "bass": 0.0,
        "strain": 0.0,
        "hold_n": 4,
        "floors": [],
        "bar": 0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0 if f.freeze else (-1 if f.reverse else 1)
    wind = f.knob["wind"]
    grip_k = f.knob["grip"]
    if f.discontinuity:
        st.update(
            plunge=99.0,
            slip_pad=99.0,
            kick_age=9.0,
            snap_age=9.0,
            bass=0.0,
            strain=0.0,
            hold_n=4,
            bar=0,
        )
        st["floors"].clear()

    alive = min(1.0, 0.08 + 3.0 * f.energy)
    st["clock"] += beats * way
    st["plunge"] += beats
    st["slip_pad"] += beats
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    st["snap_age"] = 0.0 if ear.snap else st["snap_age"] + beats
    low_in = max(ear.rumble, f.audio.bass)
    st["bass"] += (low_in - st["bass"]) * (1 - np.exp(-dt / (0.025 if low_in > st["bass"] else 0.11)))

    if ear.beat:
        st["bar"] += 1
    if ear.snap:
        st["clamp_side"] *= -1
        st["clamp_y"] = (-0.30, 0.25, -0.05, 0.45)[st["bar"] % 4]

    if h.note:
        st["strain"] = 1.0
    st["strain"] *= np.exp(-beats / 0.65)

    if s.drop:
        st["plunge"] = 0.0
        st["hold_n"] = 0
        st["floors"] = [[-1.08, 1.15], [-0.52, 1.05], [0.04, 0.95], [0.58, 0.85]]
    if f.pad["slip"].pressed:
        st["slip_pad"] = 0.0
        st["floors"] = st["floors"][-3:] + [[-1.08, 1.0]]

    # Distinguish true raging DnB (drops + loud verses after drop) from intro / bridge / pre-drop build
    pre_drop = s.togo < 16 and s.since > 8
    quiet_intro = s.drops == 0 and (s.togo < 80 or s.opened < 32)
    raging = (not pre_drop) and (
        s.storm > 0.55
        or (not quiet_intro and s.drive > 0.55 and s.calm < 2.0 and f.energy > 0.30)
    )
    hard = max(s.storm, s.drive) if raging else 0.0
    plunge_on = st["plunge"] < 3.6 or st["slip_pad"] < 2.8
    act = (s.scene + (2 if s.drops >= 2 else 0)) % 4
    second = s.drops >= 2

    # Build: fingers slip off one by one (4 -> 3 -> 2 -> 1) and the frame narrows/darkens before drop
    if pre_drop:
        st["hold_n"] = max(1, min(4, int(np.ceil(s.togo / 4.0))))
        build_hold = float(np.clip(s.togo / 10.0, 0.18, 0.78))
    elif not raging and ear.lift > 0.35:
        st["hold_n"] = max(1, 4 - int(ear.lift * 3.0))
        build_hold = 0.68
    else:
        st["hold_n"] = 4
        build_hold = 1.0

    # Vertical skyscraper floor rush speed
    speed = (0.14 + 1.55 * hard + (3.2 if plunge_on else 0.0)) * wind * (1.35 if second and raging else 1.0)
    st["rush"] += beats * way * speed

    # Kick launches crisp skyscraper floor slabs rushing UP posts
    if ear.kick and raging:
        st["floors"] = st["floors"][-3:] + [[-1.10, 0.95 + 0.30 * hard]]
    for fl in st["floors"]:
        fl[0] += beats * (2.0 + 0.8 * int(second)) * wind
    st["floors"] = [fl for fl in st["floors"] if fl[0] < 1.32]

    x, y, z = st["x"], st["y"], st["z"]
    post_i = st["posts"]
    front_post_i = st["front_posts"]

    # --- 1. The cold cobalt girder (top front beam, stark in intro/bridge) ---
    tf = st["top_front"]
    girder_w = 0.72 * build_hold if not raging else (0.58 + 0.35 * ear.thump)
    add(rgb, c["cobalt"], np.full(tf.size, girder_w * alive, np.float32), tf)
    if not raging:
        # Cold silhouette down the front posts + faint top side rails so the girder reads in 3D
        fp_dim = np.clip((y[front_post_i] + 0.45) * 0.42, 0.0, 0.40) * alive * build_hold
        add(rgb, c["cobalt"], fp_dim, front_post_i)
        tr = st["top_rails"]
        add(rgb, c["cobalt"], np.where(z[tr] > 0.5, 0.0, 0.26).astype(np.float32) * alive * build_hold, tr)
        add(rgb, c["cobalt"], np.full(st["front_top_c"].size, 0.36 * alive * build_hold, np.float32), st["front_top_c"])
    else:
        # In heavy sections, top truss holds a crisp cobalt horizon frame (brightest in front)
        tr = st["top_rails"]
        add(rgb, c["cobalt"], np.where(z[tr] > 0.5, 0.55, 0.32).astype(np.float32) * (0.60 + 0.40 * ear.thump) * alive, tr)

    # --- 2. Sixty storeys of tiny sodium city lights below (bottom rails only) ---
    ci = st["city_idx"]
    twinkle = 0.38 + 0.62 * np.square(np.sin(st["clock"] * 1.3 + st["city_phase"]))
    depth_f = np.where(z[ci] > 0.4, 1.0, 0.55).astype(np.float32)
    city_amp = (0.92 if not raging else 0.38) * build_hold * alive
    add(rgb, c["city"], st["city_pick"] * twinkle * depth_f * city_amp, ci)

    # --- 3. The plunge & rushing skyscraper floors (drop + heavy DnB) ---
    if plunge_on or raging:
        yp = y[post_i]
        zp = z[post_i]
        xp = x[post_i]
        if second:
            sign_dir = np.where(zp < 0, -1.0, 1.0).astype(np.float32)
        elif act == 2:
            sign_dir = np.where(xp > 0, -1.0, 1.0).astype(np.float32)
        else:
            sign_dir = np.ones_like(yp)
        storey = (yp * 2.1 - st["rush"] * sign_dir) % 1.0
        # Crisp window bands with clear black gaps between storeys (~33% duty cycle)
        streak = np.clip((0.34 - storey) * 9.5, 0.0, 1.0) * (storey < 0.38)
        front_w = np.where(zp > 0.5, 1.0, 0.65).astype(np.float32)
        plunge_boost = 1.45 if plunge_on else (0.78 + 0.45 * hard)
        if second and not plunge_on:
            add(rgb, c["city"], streak * (zp > 0.5) * plunge_boost * alive, post_i)
            add(rgb, c["steel"], streak * (zp < -0.5) * 0.80 * plunge_boost * alive, post_i)
        else:
            add(rgb, c["city"], streak * front_w * plunge_boost * alive, post_i)
        # Side rails carry rushing floor reflections so the whole truss moves with the plunge
        sr = st["side_rails"]
        s_wave = (z[sr] * 1.35 - st["rush"] * 1.05) % 1.0
        s_bar = np.clip((0.30 - s_wave) * 10.0, 0.0, 1.0) * (s_wave < 0.34) * alive
        add(rgb, c["steel"], s_bar * (1.15 if plunge_on else 0.58 + 0.38 * hard), sr)
        if plunge_on:
            edge = np.clip((0.10 - storey) * 18.0, 0.0, 1.0) * front_w * alive * 1.25
            add(rgb, c["white"], edge, post_i)

    # Kick-driven ascending steel floor slabs up all 4 posts
    if st["floors"] and (raging or plunge_on):
        for fy, famp in st["floors"]:
            gap = fy - y[post_i]
            slab_m = np.clip((0.25 - np.abs(gap - 0.10)) * 11.0, 0.0, 1.0) * (gap > -0.08) * (gap < 0.40)
            fw = np.where(z[post_i] > 0.5, 1.0, 0.65).astype(np.float32)
            add(rgb, c["steel"], slab_m * famp * fw * alive, post_i)
            lead_m = np.clip((0.07 - np.abs(gap)) * 22.0, 0.0, 1.0) * famp * fw * alive
            add(rgb, c["white"], lead_m * 0.92, post_i)

    # --- 4. Scene-specific heavy DnB geometry (acts 0..3 when raging) ---
    if raging:
        if act == 1:
            # Swinging 3D steel I-beam slicing diagonally across the front and sides
            yaw = 0.60 * np.sin(st["clock"] * 0.35 * wind)
            roll = 0.45 * np.cos(st["clock"] * 0.25 * wind)
            d = slab(turned(st["xyz"], yaw, 0.12, roll), 0.14 + 0.08 * st["bass"])
            beam = inside(d, 0.025) * np.where(z > 0.2, 1.0, 0.42).astype(np.float32)
            add(rgb, c["steel"], beam * (0.85 + 0.40 * ear.thump) * alive)
        elif act == 2:
            # Stepped girder deck marching up in 4-beat iron bars across front & sides
            step_y = -0.82 + 0.55 * (st["bar"] % 4)
            band = np.clip((0.16 - np.abs(y - step_y)) * 16.0, 0.0, 1.0)
            fw = np.where(z > 0.4, 1.0, 0.38).astype(np.float32)
            add(rgb, c["steel"], band * fw * (0.75 + 0.45 * ear.thump) * alive)
        elif act == 3:
            # Heavy cobalt crane portal on the front rails pulsing with kick
            tr = st["top_rails"]
            add(rgb, c["cobalt"], np.where(z[tr] > 0.5, 0.95, 0.30).astype(np.float32) * (0.55 + 0.55 * ear.thump) * alive, tr)

        # Bass stress: hot crimson-amber bar expanding from centre of the bottom front girder (stamps out blue -> no pink!)
        if st["bass"] > 0.20:
            bf = st["bot_front"]
            reach = 0.22 + 0.72 * st["bass"]
            shudder = np.clip((reach - np.abs(x[bf])) * 7.0, 0.0, 1.0)
            stamp(rgb, c["weld"], shudder * (0.55 + 0.75 * st["bass"]) * alive, bf, cut=0.95)
            # And bottom front corner anchors pulse amber-red ONLY on heavy bass peaks
            if st["bass"] > 0.45:
                bc = st["front_bot_c"]
                stamp(rgb, c["grip"], np.full(bc.size, (st["bass"] - 0.35) * 1.45 * alive, np.float32), bc, cut=0.95)

    # --- 5. The Rescue Clamp ("a second hand clamps his wrist dead still") ---
    clamp_held = f.pad["clamp"].held
    # Catch happens right at beat 3.2 of the drop and locks dead still across the front!
    caught = (3.0 <= st["plunge"] < 16.0) or clamp_held
    snap_vis = float(np.exp(-st["snap_age"] / 0.55)) if raging else 0.0
    if caught or snap_vis > 0.06:
        cy = 0.10 if caught else st["clamp_y"]
        half_h = (0.34 + 0.12 * snap_vis) * grip_k
        fa = st["front_all"]
        # Bold horizontal clamp band across both front posts
        band = np.clip((half_h - np.abs(y[fa] - cy)) * 18.0, 0.0, 1.0)
        if caught:
            if second:
                band = np.maximum(band, np.clip((0.40 * grip_k - (1.0 - np.abs(y[fa]))) * 14.0, 0.0, 1.0))
            else:
                band = np.maximum(band, np.clip((0.30 * grip_k - np.abs(y[fa] - 0.92)) * 14.0, 0.0, 1.0) * (np.abs(x[fa]) < 0.65))
        strength = max(1.05 if caught else 0.0, 1.18 * snap_vis) * alive
        collar = np.clip((half_h + 0.16 - np.abs(y[fa] - cy)) * 20.0, 0.0, 1.0) * (1.0 - band)
        rgb[fa] *= (1.0 - 0.82 * collar * min(1.0, strength))[:, None]
        stamp(rgb, c["grip"], band * strength, fa, cut=0.95)
        core = np.clip((0.10 * grip_k - np.abs(y[fa] - cy)) * 24.0, 0.0, 1.0)
        catch_hot = 0.95 if (3.0 <= st["plunge"] < 5.5) else 0.0
        add(rgb, c["white"], core * max(snap_vis, catch_hot) * alive * 1.15, fa)
        sr = st["side_rails"]
        near_f = np.clip((z[sr] + 0.20) * 2.2, 0.0, 1.0) * (np.abs(y[sr] - cy) < half_h + 0.45)
        stamp(rgb, c["grip"], near_f * max(snap_vis * 0.90, 0.78 if caught else 0.0) * alive, sr, cut=0.85)

    # Fade world to black before a drop
    rgb *= s.light

    # --- 6. HERO: The Four Warm Fingertips on the Top Front Girder (drawn last, times s.hero_light) ---
    xf = x[tf]
    n_hold = st["hold_n"] if not (st["plunge"] < 4.0) else 0
    if n_hold > 0 and (not raging or st["plunge"] >= 16.0):
        # Outer fingers slip off first in the build, leaving one centre finger straining white-hot!
        order = (1, 2, 0, 3)[:n_hold]
        finger_w = (0.095 + 0.045 * st["strain"] + 0.03 * h.level) * grip_k
        mask = np.zeros(tf.size, np.float32)
        for idx_f in order:
            pos = FINGERS[idx_f]
            mask = np.maximum(mask, np.clip((finger_w - np.abs(xf - pos)) * 26.0, 0.0, 1.0))
        whiten = min(1.0, 0.22 + 0.24 * (4 - n_hold) + 0.55 * st["strain"] + 0.35 * h.level)
        tone = c["grip"] * (1.0 - whiten) + c["white"] * whiten
        bright = (0.85 + 0.50 * max(st["strain"], h.level)) * alive * s.hero_light
        stamp(rgb, tone, mask * bright, tf, cut=0.95)

    # Hero voice/screech lead on the front posts during raging DnB (climbing white-hot knuckles)
    if (h.level > 0.14 or st["strain"] > 0.14) and raging:
        fp = st["front_posts"]
        target_y = -0.68 + 1.36 * h.pitch
        knuckle = np.clip((0.18 * grip_k + 0.11 * st["strain"] - np.abs(y[fp] - target_y)) * 18.0, 0.0, 1.0)
        h_val = max(h.level * 0.90, st["strain"]) * alive * s.hero_light
        stamp(rgb, c["grip"], knuckle * h_val * 1.0, fp, cut=0.85)
        add(rgb, c["white"], np.clip((0.075 * grip_k - np.abs(y[fp] - target_y)) * 28.0, 0.0, 1.0) * h_val * 1.2, fp)
