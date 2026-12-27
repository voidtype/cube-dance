"""A house where someone has just died, so every looking glass is covered: six tall black cloths,
one to a face, thin silver showing round each hem. A single warm golden candle carried along the
front frame makes a cold ghostly shape stir behind the wrong cloth. Before a drop the cloths draw
tight. At the drop all six cloths slide down off the frame together, revealing five bright golden
candle reflections burning tall across five faces while the sixth mirror is blown out into a plume
of cold blue-silver smoke. Later drops multiply the mirrors with slicing silver planes and gusts."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "House Of Mirrors (Extended Mix)", "artist": "Riva Starr", "bpm": 123.0, "seconds": 341}
SWATCHES = {
    "candle": "#ff7b00",
    "ember": "#b82e00",
    "flame": "#fff0a8",
    "silver": "#bcd4f8",
    "mirror": "#3878e6",
    "smoke": "#2a4c8a",
}
KNOBS = {
    "candle": Knob(1.0, 0.3, 1.6),
    "mirrors": Knob(1.0, 0.2, 1.6),
}
PADS = {
    "unveil": Pad("hold", "silver"),
    "gust": Pad("fire", "smoke"),
}
TAU = 2.0 * np.pi


def paint(rgb, idx, tone, much):
    lit = np.flatnonzero(much > 0.014)
    if lit.size:
        rgb[idx[lit]] += tone * much[lit].astype(np.float32)[:, None]


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    ap = np.abs(cube.xyz)
    outer = (ap > 1.24).sum(axis=1) >= 2

    # Six faces of the wireframe cube: front, right, left, top, bottom, back
    raw_faces = [
        np.flatnonzero(z > 0.80),
        np.flatnonzero(x > 0.80),
        np.flatnonzero(x < -0.80),
        np.flatnonzero(y > 0.80),
        np.flatnonzero(y < -0.80),
        np.flatnonzero(z < -0.80),
    ]
    faces = []
    for k, idx in enumerate(raw_faces):
        if k == 0:
            u, v = x[idx], y[idx]
        elif k == 1:
            u, v = -z[idx], y[idx]
        elif k == 2:
            u, v = z[idx], y[idx]
        elif k == 3:
            u, v = x[idx], z[idx]
        elif k == 4:
            u, v = x[idx], z[idx]
        else:
            u, v = -x[idx], y[idx]
        faces.append((idx, u.astype(np.float32), v.astype(np.float32), outer[idx].astype(np.float32)))

    hem_bottom = np.flatnonzero((y < -0.90) & outer)
    front_top = np.flatnonzero((z > 0.82) & (y > 0.82) & outer)
    posts_outer = np.flatnonzero(cube.posts & outer)
    corners_idx = np.flatnonzero(cube.corners)
    front_bias = np.where(z > 0.68, 1.0, np.where(z > -0.68, 0.78, 0.48)).astype(np.float32)

    return {
        "hero": Hero("voice", 260, 1100),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "outer": outer,
        "faces": faces,
        "hem_bottom": hem_bottom,
        "front_top": front_top,
        "posts_outer": posts_outer,
        "corners": corners_idx,
        "front_bias": front_bias,
        "grain": at.grain,
        "clock": 0.0,
        "walk": 0.0,
        "ghost_face": 1,
        "ghost_flash": 0.0,
        "unveiled": 0.0,
        "veil_drop": 99.0,
        "kick": 9.0,
        "snap": 9.0,
        "flare": 0.0,
        "gust": 0.0,
        "bass": 0.0,
        "blown_face": 1,
        "beat_n": 0,
        "flip": 1.0,
    }


def draw_candle(rgb, idx, u, v, cu, cv, tall, heat, c_ember, c_candle, c_flame, weight):
    """Draw a tall golden-amber candle flame hugging a wireframe edge/post."""
    du = np.abs(u - cu)
    dv = v - cv
    taper = np.clip(1.0 - dv / max(tall, 0.25), 0.0, 1.0)
    width = 0.22 + 0.24 * taper
    body = np.clip(1.0 - du / width, 0.0, 1.0) * np.clip(taper * 1.4, 0.0, 1.0) * np.clip((dv + 0.22) * 5.0, 0.0, 1.0)
    body *= (dv > -0.22) & (dv < tall)
    core = np.clip(1.0 - np.hypot(du * 2.4, (dv - 0.14) * 2.0) / (0.34 + 0.16 * heat), 0.0, 1.0)
    paint(rgb, idx, c_ember, np.clip(body * 1.35 - core, 0.0, 1.0) * weight * 0.72)
    paint(rgb, idx, c_candle, body * (0.90 + 0.45 * heat) * weight * 1.15)
    paint(rgb, idx, c_flame, core * (0.85 + 0.50 * heat) * weight)


def draw_blown_smoke(rgb, idx, u, v, cu, cv, clock, gust_dir, gust_amt, c_smoke, c_mirror, weight):
    """Draw the 6th mirror's candle being blown sideways into cold blue-silver smoke."""
    dv = v - cv
    drift = gust_dir * (0.35 + 0.65 * gust_amt) * np.clip(dv + 0.18, 0.0, 2.0)
    su = u - (cu + drift)
    curl = 0.18 * np.sin(4.6 * dv - 3.8 * clock)
    plume = np.exp(-np.square((su - curl) / (0.30 + 0.20 * np.clip(dv + 0.25, 0.0, 1.5))))
    rising = np.clip((dv + 0.24) * 4.0, 0.0, 1.0) * np.clip((1.65 - dv) * 1.4, 0.0, 1.0)
    wisps = 0.35 + 0.65 * np.square(np.sin(4.5 * dv - 4.4 * clock + 2.0 * su))
    m = plume * rising * wisps * weight
    paint(rgb, idx, c_smoke, m * (1.10 + 0.45 * gust_amt))
    paint(rgb, idx, c_mirror, m * (wisps > 0.65) * 0.75)


def perimeter_pos(phase):
    """Trace a smooth path along the bottom rail and two vertical posts of a face (always on LEDs!)."""
    q = phase % 4.0
    if q < 1.0:
        return -0.98 + 1.96 * q, -0.96  # along bottom rail left -> right
    if q < 2.0:
        return 0.98, -0.96 + 1.15 * (q - 1.0)  # rising up right post
    if q < 3.0:
        return 0.98 - 1.96 * (q - 2.0), -0.96  # back along bottom rail right -> left
    return -0.98, -0.96 + 1.15 * (q - 3.0)  # rising up left post


def render(f, rgb):
    st, c, k = f.state, f.colour, f.knob
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)

    if f.discontinuity:
        st.update(
            clock=0.0, walk=0.0, ghost_flash=0.0, unveiled=0.0, veil_drop=99.0,
            kick=9.0, snap=9.0, flare=0.0, gust=0.0, bass=0.0, beat_n=0,
        )

    alive = min(1.0, 0.18 + 3.0 * f.energy) if f.energy > 0.01 else 0.12
    st["clock"] += beats * way
    t = st["clock"]

    if ear.beat:
        st["beat_n"] += 1
        if st["beat_n"] % 16 == 0:
            st["blown_face"] = (1, 2, 3, 4, 0)[(st["beat_n"] // 16 + s.drops) % 5]
            st["ghost_face"] = (1, 2, 3)[(st["beat_n"] // 16) % 3]

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    if ear.snap:
        st["snap"] = 0.0
        st["flip"] *= -1.0
    else:
        st["snap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.04 if ear.rumble > st["bass"] else 0.14)))

    if h.note:
        st["flare"] = 1.0
        st["ghost_flash"] = 1.0
    st["flare"] *= np.exp(-beats / 0.60)
    st["ghost_flash"] *= np.exp(-beats / 0.80)

    if f.pad["gust"].pressed:
        st["gust"] = 1.0
        st["flip"] *= -1.0
    elif ear.snap and s.storm > 0.45:
        st["gust"] = max(st["gust"], 0.72)
    st["gust"] *= np.exp(-beats / 1.4)

    if s.drop:
        st["veil_drop"] = 0.0
        st["unveiled"] = 1.0
        st["gust"] = 0.95
        st["blown_face"] = (1, 2, 3)[(s.drops - 1) % 3]
    st["veil_drop"] += beats

    raging = (s.storm > 0.50 and s.drops > 0) or f.pad["unveil"].held
    target_open = 1.0 if raging else 0.0
    st["unveiled"] += (target_open - st["unveiled"]) * (1.0 - np.exp(-beats / (0.22 if target_open > st["unveiled"] else 2.0)))
    unveiled = st["unveiled"]
    covered = 1.0 - unveiled

    build_hold = 1.0
    if not raging and s.togo < 8.5 and s.since > 4:
        build_hold = float(np.clip((s.togo - 0.5) / 7.5, 0.20, 1.0))

    st["walk"] += beats * (0.14 + 0.14 * s.drive + 0.08 * unveiled) * way
    candle_u, candle_v = perimeter_pos(st["walk"])
    flicker = 0.07 * np.sin(7.3 * t) + 0.04 * np.sin(12.1 * t)
    candle_tall = (0.95 + 0.45 * st["flare"] + 0.32 * h.level + 0.25 * ear.thump * s.drive + flicker) * k["candle"]

    act = (s.scene + max(0, s.drops - 1)) % 4
    block16 = (st["beat_n"] // 16) % 2
    block8 = (st["beat_n"] // 8) % 2
    go = s.drive * alive
    mirror_k = k["mirrors"]
    kick_hit = float(np.exp(-st["kick"] / 0.30))
    snap_hit = float(np.exp(-st["snap"] / 0.28))

    # =========================================================================
    # 1. COVERED MIRRORS: black cloths + crisp thin silver hems
    # =========================================================================
    if covered > 0.02:
        hem_pow = covered * alive * build_hold * mirror_k * (0.50 + 0.55 * kick_hit * go)
        paint(rgb, st["hem_bottom"], c["silver"], st["front_bias"][st["hem_bottom"]] * hem_pow)
        # Subtle thin top silver hem on the front mirror cloth
        paint(rgb, st["front_top"], c["silver"], np.full(st["front_top"].size, 0.28 * hem_pow, np.float32))

        if go > 0.15:
            po = st["posts_outer"]
            py = st["y"][po]
            lift_y = -0.92 + (0.56 * kick_hit + 0.32 * st["bass"]) * build_hold
            skirt = np.clip((lift_y - py) * 10.0, 0.0, 1.0) * (py < lift_y)
            paint(rgb, po, c["silver"], skirt * (0.40 + 0.55 * kick_hit) * covered * go * build_hold * st["front_bias"][po])
            if st["snap"] < 0.70:
                sweep = (st["snap"] * 2.8 - 1.0) * st["flip"]
                ft = st["front_top"]
                fold = np.clip((0.30 - np.abs(st["x"][ft] - sweep)) * 10.0, 0.0, 1.0) * (1.0 - st["snap"] / 0.70)
                paint(rgb, ft, c["silver"], fold * covered * go * build_hold * 0.95)

        # Ghostly blue-silver movement behind the WRONG cloth (snapped onto its side post!)
        gf_idx, gf_u, gf_v, _ = st["faces"][st["ghost_face"]]
        wrong_u = -0.96 if candle_u > 0 else 0.96
        wrong_v = 0.10 + 0.55 * np.cos(0.75 * t)
        g_dist = np.hypot((gf_u - wrong_u) * 1.4, (gf_v - wrong_v) * 0.9)
        ghost = np.clip((0.54 + 0.30 * st["ghost_flash"] + 0.24 * st["bass"] - g_dist) * 5.0, 0.0, 1.0)
        weave = 0.45 + 0.55 * np.sin(13.0 * gf_v - 3.2 * t)
        g_pow = covered * alive * build_hold * mirror_k * (0.48 + 0.72 * max(st["ghost_flash"], st["bass"] * go))
        paint(rgb, gf_idx, c["mirror"], ghost * weave * g_pow)
        paint(rgb, gf_idx, c["silver"], (ghost > 0.68).astype(np.float32) * g_pow * 0.58)

    # =========================================================================
    # 2. UNVEILED MIRRORS: 5 tall golden candle reflections + 1 blown-out smoke mirror
    # =========================================================================
    if unveiled > 0.02:
        heat = max(st["flare"], 0.65 * h.level, 0.60 * kick_hit)
        blown = st["blown_face"]

        # Crisp mirror-silver corner glints alternating on beats
        ci = st["corners"]
        c_diag = (st["x"][ci] * st["y"][ci] * st["z"][ci] > 0) == bool(st["beat_n"] % 2)
        c_pow = unveiled * alive * mirror_k * (0.24 + 0.75 * kick_hit) * st["front_bias"][ci]
        paint(rgb, ci, c["silver"], np.where(c_diag, 1.0, 0.30).astype(np.float32) * c_pow)

        for k_face, (f_idx, fu, fv, f_out) in enumerate(st["faces"]):
            face_w = unveiled * alive * (1.12 if k_face == 0 else (0.95 if k_face in (1, 2, 3, 4) else 0.62))
            if k_face == blown:
                b_u = 0.96 if (k_face + block8) % 2 == 0 else -0.96
                draw_blown_smoke(
                    rgb, f_idx, fu, fv, b_u, -0.65, t, -np.sign(b_u),
                    max(0.50, st["gust"], snap_hit), c["smoke"], c["mirror"],
                    face_w * mirror_k * (1.10 + 0.42 * st["gust"]),
                )
            else:
                # Keep reflections anchored along the actual wireframe posts/edges so all 5 burn tall!
                if act == 0:
                    side = 1.0 if (k_face + block8) % 2 == 0 else -1.0
                    cu = 0.96 * side
                    cv = -0.82 + 0.24 * np.sin(0.9 * t + k_face)
                elif act == 1:
                    cu, cv = perimeter_pos(st["walk"] + k_face * 0.85)
                elif act == 2:
                    side = 1.0 if ((st["beat_n"] // 4 + k_face) % 2 == 0) else -1.0
                    cu = 0.96 * side
                    cv = -0.88 + 0.32 * kick_hit
                else:
                    cu, cv = perimeter_pos(st["walk"] * 1.4 + k_face * 1.1)

                tall = candle_tall * (1.22 if k_face == 0 else 1.08) * (1.0 + 0.26 * kick_hit)
                draw_candle(
                    rgb, f_idx, fu, fv, cu, cv, tall, heat,
                    c["ember"], c["candle"], c["flame"], face_w,
                )

                # Opposite-edge silver mirror bracket pulsing with bass (clear dark between gold and silver!)
                bracket = f_out * np.clip((0.34 - np.abs(fu + cu * 0.98)) * 8.0, 0.0, 1.0)
                if act == 1:
                    stripes = (np.sin(6.5 * (fu * (1 if block8 else -1) + fv) - 3.2 * t) > 0.50).astype(np.float32)
                    paint(rgb, f_idx, c["mirror"], f_out * stripes * face_w * mirror_k * (0.42 + 0.58 * st["bass"]))
                else:
                    paint(rgb, f_idx, c["mirror"], bracket * face_w * mirror_k * (0.45 + 0.65 * st["bass"]))
                    paint(rgb, f_idx, c["silver"], bracket * face_w * mirror_k * 0.45 * kick_hit)

                # Drop 2+: twin mirror reflection burning on the opposite post too
                if s.drops >= 2 and (act in (1, 3) or block16):
                    draw_candle(
                        rgb, f_idx, fu, fv, -cu, cv, tall * 0.72, heat * 0.68,
                        c["ember"], c["candle"], c["flame"], face_w * 0.76,
                    )

        # Snare/clap slices one razor-sharp silver mirror plane across the cube
        if st["snap"] < 0.65 or act == 3:
            ang = 0.65 * t * st["flip"]
            d = np.abs(st["x"] * float(np.cos(ang) * 0.85) + st["y"] * 0.45 + st["z"] * float(np.sin(ang) * 0.85) - 0.55 * np.sin(0.9 * t))
            slice_idx = np.flatnonzero(d < 0.14)
            if slice_idx.size:
                w = np.clip((0.14 - d[slice_idx]) / 0.14, 0.0, 1.0)
                s_pow = unveiled * alive * mirror_k * (0.38 + 0.82 * snap_hit if act == 3 else 0.92 * snap_hit)
                paint(rgb, slice_idx, c["silver"], w * s_pow * st["front_bias"][slice_idx])

        # Off-beat hat silver pinpoint ticks along outer strips
        if ear.air > 0.25 and go > 0.2:
            ticks = np.flatnonzero(st["outer"] & (((st["grain"] + 0.41 * int(t * 4)) % 1.0) < 0.055 * ear.air))
            if ticks.size:
                rgb[ticks] += c["silver"] * (0.72 * unveiled * go)

    # =========================================================================
    # 3. THE FALLING VEIL (drop transition: all six black cloths slide off!)
    # =========================================================================
    if st["veil_drop"] < 2.6:
        prog = st["veil_drop"] / 1.8
        if prog < 1.35:
            veil_y = 1.15 - 2.45 * min(1.15, prog * prog * (2.0 - min(1.0, prog)))
            under = np.clip((veil_y - st["y"]) * 10.0, 0.0, 1.0) * np.clip(1.15 - prog, 0.0, 1.0)
            rgb *= (1.0 - 0.78 * under)[:, None]
            hem_idx = np.flatnonzero(np.abs(st["y"] - veil_y) < 0.16)
            if hem_idx.size:
                flash = np.clip((0.16 - np.abs(st["y"][hem_idx] - veil_y)) / 0.16, 0.0, 1.0) * np.clip(1.25 - prog, 0.0, 1.0)
                paint(rgb, hem_idx, c["silver"], flash * 1.35)

    rgb *= s.light

    # =========================================================================
    # 4. THE HERO CANDLE ON THE FRONT FACE (stays lit last into blackout)
    # =========================================================================
    f0_idx, f0_u, f0_v, _ = st["faces"][0]
    hero_heat = max(st["flare"], 0.75 * h.level, 0.35 * ear.thump * s.drive)
    hero_w = alive * s.hero_light * (1.10 if covered > 0.5 else 1.25)
    if unveiled < 0.75 or st["blown_face"] != 0:
        draw_candle(
            rgb, f0_idx, f0_u, f0_v, candle_u, candle_v,
            candle_tall * (1.15 if covered > 0.5 else 1.30),
            hero_heat, c["ember"], c["candle"], c["flame"], hero_w,
        )
    else:
        draw_blown_smoke(
            rgb, f0_idx, f0_u, f0_v, 0.96, -0.65, t, -1.0,
            max(0.55, st["gust"]), c["smoke"], c["mirror"], hero_w * 1.15,
        )

    f.light("unveil", c["silver"], 0.25 + 0.75 * unveiled)
    f.light("gust", c["smoke"], 0.25 + 0.75 * st["gust"])
