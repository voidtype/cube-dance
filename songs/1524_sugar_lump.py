"""A sugar lump held at the surface of a coffee: rough white crystal facets twinkle across the upper frame
while a warm caramel-brown tide wicks upward from the espresso bottom face, climbing slower as it gets
higher. Vocal phrases glow as melting golden-white crystal clusters on the front face; kicks surge the
capillary tide up the front posts, snares crack crisp white crystal fractures across the front rails,
and deep sub-bass swells the warm coffee pool beneath. Before a drop the soaked block hangs together
tautly one beat longer than it should. At the drop it gives way and slumps downward into the dark,
dissolving into lush swirling golden-honey and caramel eddies sweet all the way down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, slab, turned

API = 1
SONG = {
    "title": "Sugar",
    "artist": "Mutt, Redeyes",
    "bpm": 172.0,
    "seconds": 319,
}
SWATCHES = {
    "crystal": "#f5efe0",
    "glint": "#ffffff",
    "caramel": "#d4640a",
    "espresso": "#6e2404",
    "honey": "#ffaa18",
}
KNOBS = {
    "soak": Knob(1.0, 0.3, 1.8),
    "sparkle": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "slump": Pad("fire", "honey"),
    "stir": Pad("hold", "caramel"),
}


def paint(rgb, tone, much, where=None):
    """Add a single colour where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.015)
    if lit.size:
        m = much[lit].astype(np.float32)[:, None]
        if where is None:
            rgb[lit] += tone * m
        else:
            rgb[where[lit]] += tone * m


def setup(cube):
    at = Place(cube)
    rng = cube.rng
    p = np.stack((at.x, at.y, at.z), axis=1).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    xyz = cube.xyz.astype(np.float32)

    # Quantized 3D sugar crystal facets (~18 cm grains) for rough crystalline texture
    cell = np.floor((p + 1.2) * 5.4).astype(int)
    cell_hash = ((cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791)) & 0xFFFF
    facet = (cell_hash / 65535.0).astype(np.float32)
    wick_bump = (0.14 * np.sin(3.1 * x + 1.7 * z) + 0.09 * np.cos(4.7 * z - 2.3 * x)).astype(np.float32)
    twink_p = (rng.random(cube.n) * 6.28318).astype(np.float32)
    twink_f = (0.9 + 1.7 * rng.random(cube.n)).astype(np.float32)

    front = np.flatnonzero(z > 0.72)
    front_posts = np.flatnonzero(at.post & (z > 0.72))
    all_posts = np.flatnonzero(at.post)
    front_top = np.flatnonzero(cube.rails & (y > 0.75) & (z > 0.75))
    front_bot = np.flatnonzero(cube.rails & (y < -0.75) & (z > 0.75))
    bot_rails = np.flatnonzero(cube.rails & (y < -0.75))
    top_rails = np.flatnonzero(cube.rails & (y > 0.75))
    front_weight = np.where(z > 0.55, 1.0, np.where(z > -0.55, 0.52, 0.25)).astype(np.float32)
    drop_weight = np.where(z > 0.55, 1.0, np.where(z > -0.55, 0.76, 0.52)).astype(np.float32)
    around = (at.around * 6.28318).astype(np.float32)

    return {
        "hero": Hero("voice", 290, 1050),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "xyz": xyz,
        "around": around,
        "grain": at.grain,
        "facet": facet,
        "wick_bump": wick_bump,
        "twink_p": twink_p,
        "twink_f": twink_f,
        "front": front,
        "front_posts": front_posts,
        "all_posts": all_posts,
        "front_top": front_top,
        "front_bot": front_bot,
        "bot_rails": bot_rails,
        "top_rails": top_rails,
        "front_weight": front_weight,
        "drop_weight": drop_weight,
        "clock": 0.0,
        "tide": 0.06,
        "melted": 0.0,
        "slump": 99.0,
        "swirl": 0.0,
        "kick": 9.0,
        "snap": 9.0,
        "bass": 0.0,
        "voice": 0.0,
        "v_pitch": 0.5,
        "v_age": 9.0,
        "v_side": 0,
        "pre_dim": 1.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span

    if f.discontinuity:
        st.update(
            clock=0.0, tide=0.06, melted=0.0, slump=99.0, swirl=0.0,
            kick=9.0, snap=9.0, bass=0.0, voice=0.0, v_age=9.0, pre_dim=1.0,
        )

    way_dir = 0 if f.freeze else (-1 if f.reverse else 1)
    st["clock"] += beats * way_dir
    alive = min(1.0, 3.8 * f.energy)
    soak_k = float(f.knob["soak"])
    spark_k = float(f.knob["sparkle"])
    stir_held = f.pad["stir"].held

    st["kick"] = 0.0 if (ear.kick or s.drop) else st["kick"] + beats
    st["snap"] = 0.0 if ear.snap else st["snap"] + beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.16)))
    st["voice"] += (h.level - st["voice"]) * (1.0 - np.exp(-dt / (0.035 if h.level > st["voice"] else 0.16)))
    st["v_age"] += beats
    if h.note:
        st["v_age"] = 0.0
        st["v_pitch"] = h.pitch
        st["v_side"] = 1 - st["v_side"]

    raging = s.storm > 0.45 and s.drops > 0
    if s.drop or f.pad["slump"].pressed:
        st["slump"] = 0.0
        if s.drop:
            st["melted"] = 1.0
    st["slump"] += beats

    # Pre-drop hang: holds brightness down in the last 10 beats before a drop so the slump opens wide!
    pre_hang = (not raging) and (s.togo < 10.0) and (s.since > 14.0)
    if pre_hang:
        taut = float(np.clip((10.0 - s.togo) / 9.0, 0.0, 1.0))
        want_dim = 0.68 - 0.34 * taut
    else:
        want_dim = 1.0
    st["pre_dim"] += (want_dim - st["pre_dim"]) * (1.0 - np.exp(-beats / (0.25 if want_dim < st["pre_dim"] else 0.12)))

    if raging:
        want_melt = 1.0
    elif s.calm > 5.0:
        want_melt = 0.0
    else:
        want_melt = 0.12 if s.drops > 0 else 0.0
    st["melted"] += (want_melt - st["melted"]) * (1.0 - np.exp(-beats / (0.14 if want_melt > st["melted"] else 3.0)))
    melt = st["melted"]
    solid = 1.0 - melt

    # Capillary climb: clearly climbs up the posts over a section, slowing asymptotically near the top
    if melt > 0.7:
        st["tide"] += (0.14 - st["tide"]) * (1.0 - np.exp(-beats / 5.0))
    else:
        if s.calm > 8.0 and st["tide"] > 0.75:
            st["tide"] = 0.08
        headroom = max(0.03, 0.94 - st["tide"])
        climb = beats * (0.022 + 0.032 * s.drive + 0.018 * st["bass"]) * (headroom ** 1.45) * soak_k
        if pre_hang:
            st["tide"] += (0.84 - st["tide"]) * (1.0 - np.exp(-beats / 2.5))
        else:
            st["tide"] = min(0.92, st["tide"] + climb)

    stir_speed = (0.24 + 0.38 * s.drive + 0.30 * st["bass"] + (0.70 if stir_held else 0.0)) * (1.35 if s.drops >= 2 else 1.0)
    st["swirl"] += beats * stir_speed * way_dir

    x, y, z = st["x"], st["y"], st["z"]
    drive = s.drive
    act = (s.scene + max(0, s.drops - 1)) % 4
    second = s.drops >= 2
    fw = st["front_weight"]
    dw = st["drop_weight"]

    # --- 1. THE SUGAR LUMP & CAPILLARY CARAMEL TIDE (crisp & spare before drop) ------------------
    if solid > 0.03:
        tide_y = -0.92 + 1.78 * st["tide"] * min(1.2, 0.72 + 0.28 * soak_k) + st["wick_bump"]
        above = y > tide_y
        below = ~above

        # Dry rough white crystal facets above the waterline: genuinely sparse (~22% lit) with dark crevices
        twink = 0.5 + 0.5 * np.sin(st["twink_p"] + st["clock"] * st["twink_f"] * (1.6 + 1.4 * drive))
        cut_thresh = np.where(z > 0.55, 0.66, np.where(z > -0.55, 0.80, 0.90))
        is_facet = (st["facet"] > cut_thresh).astype(np.float32)
        dry_body = above * is_facet * (0.36 + 0.52 * twink) * (0.42 + 0.26 * drive) * solid * alive * st["pre_dim"]
        if pre_hang:
            dry_body *= np.where(y > 0.45, 1.30, 0.45)
        paint(rgb, c["crystal"], dry_body * fw)

        # Tiny sharp twinkling crystal pinpricks catching hi-hats
        glint_mask = above * (st["grain"] > (0.945 - 0.035 * min(1.5, spark_k))) * (twink > 0.78)
        paint(rgb, c["glint"], glint_mask * (0.58 + 0.38 * ear.air) * spark_k * solid * alive * st["pre_dim"] * fw)

        # Capillary meniscus: crisp warm golden-caramel soaking line right at y == tide_y
        meniscus = np.clip((0.14 - np.abs(y - tide_y)) * 16.0, 0.0, 1.0)
        paint(rgb, c["honey"], meniscus * (0.55 + 0.35 * st["bass"]) * solid * alive * st["pre_dim"] * fw)

        # Soaked lower sugar: dark rich caramel crystals below the tide (held darker so the drop bursts open!)
        wet_facet = (st["facet"] > np.where(z > 0.55, 0.60, 0.78)).astype(np.float32)
        depth_fade = np.clip(1.0 - (tide_y - y) * 0.62, 0.18, 1.0)
        wet_caramel = below * wet_facet * depth_fade * (0.38 + 0.38 * st["bass"]) * solid * alive * st["pre_dim"]
        paint(rgb, c["caramel"], wet_caramel * fw)

        # Coffee surface rim on front bottom rail (deep espresso shimmer)
        fb = st["front_bot"]
        rip = 0.5 + 0.5 * np.sin(x[fb] * 4.5 + st["clock"] * 1.4)
        paint(rgb, c["espresso"], (0.38 + 0.32 * rip) * solid * alive * st["pre_dim"], fb)

    # --- 2. THE SLUMP: THE LUMP GIVES WAY AND FALLS INTO THE DARK --------------------------------
    if st["slump"] < 4.2:
        fall_y = 1.18 - 0.85 * st["slump"]
        band = y - fall_y
        wave = np.clip((0.40 - np.abs(band)) * 11.0, 0.0, 1.0)
        crumbs = np.clip(band * 8.0, 0.0, 1.0) * np.clip(1.0 - band / 0.78, 0.0, 1.0) * (st["grain"] > 0.45)
        fade_s = float(np.clip((4.2 - st["slump"]) / 1.5, 0.0, 1.0))
        paint(rgb, c["honey"], wave * 1.15 * fade_s * alive * dw)
        paint(rgb, c["crystal"], crumbs * 0.95 * fade_s * alive * fw)
        if st["slump"] > 1.4:
            splash = float(np.exp(-(st["slump"] - 1.4) / 1.4))
            paint(rgb, c["honey"], np.full(st["bot_rails"].size, 0.95 * splash * alive, np.float32), st["bot_rails"])

    # --- 3. DISSOLVED SWEETNESS IN THE DROP (lush golden-honey & caramel eddies, stays wide!) ----
    if melt > 0.03:
        ang = st["swirl"]
        if act == 0:
            # Sweet convection: bold tilted golden-caramel wave slicing the cube + sinking crystal rain
            q1 = turned(st["xyz"], ang * 0.58, 0.68 + 0.25 * np.sin(ang * 0.4), 0.28)
            ribbon = inside(slab(q1, 0.42 * (0.78 + 0.22 * soak_k)), 0.06)
            ribbon_core = inside(slab(q1, 0.19), 0.04)
            paint(rgb, c["caramel"], ribbon * (0.78 + 0.32 * st["bass"]) * melt * alive * dw)
            paint(rgb, c["honey"], ribbon_core * (0.85 + 0.35 * ear.thump) * melt * alive * dw)
            # Dissolved golden-white sugar streams pouring down all 4 posts (strongest on front)
            ap = st["all_posts"]
            sink = (y[ap] * 1.4 + st["clock"] * 0.62 + st["facet"][ap] * 0.4) % 1.0
            stream = np.clip((0.26 - np.abs(sink - 0.5)) * 12.0, 0.0, 1.0)
            pw = np.where(z[ap] > 0.5, 1.0, 0.58).astype(np.float32)
            paint(rgb, c["honey"], stream * (0.68 + 0.32 * st["bass"]) * melt * alive * pw, ap)
            paint(rgb, c["crystal"], stream * (st["grain"][ap] > 0.55) * 0.72 * spark_k * melt * alive * pw, ap)
        elif act == 1:
            # Stirring the coffee: twin thick counter-tilted caramel & honey ribbons orbiting the cube
            q1 = turned(st["xyz"], ang * 0.72, 0.85, 0.15)
            q2 = turned(st["xyz"], -ang * 0.54 + 1.2, 0.72, -0.35)
            r1 = inside(slab(q1, 0.36 * (0.8 + 0.2 * soak_k)), 0.05)
            r2 = inside(slab(q2, 0.32), 0.05)
            cross = r1 * r2
            paint(rgb, c["caramel"], r1 * (1.0 - 0.6 * cross) * (0.82 + 0.28 * st["bass"]) * melt * alive * dw)
            paint(rgb, c["honey"], np.maximum(cross * 1.15, r2 * 0.82) * (0.78 + 0.32 * ear.thump) * melt * alive * dw)
            paint(rgb, c["crystal"], cross * (st["grain"] > 0.55) * 0.85 * spark_k * melt * alive)
        elif act == 2:
            # Caramelized coffee rings bouncing vertically between floor and ceiling + front crystal falls
            ring1_y = -0.78 + 1.56 * (0.5 + 0.5 * np.sin(st["clock"] * 0.39))
            ring2_y = -0.78 + 1.56 * (0.5 - 0.5 * np.sin(st["clock"] * 0.39))
            m1 = np.clip((0.30 + 0.10 * st["bass"] - np.abs(y - ring1_y)) * 12.0, 0.0, 1.0)
            m2 = np.clip((0.24 - np.abs(y - ring2_y)) * 14.0, 0.0, 1.0)
            paint(rgb, c["honey"], m1 * (0.85 + 0.30 * ear.thump) * melt * alive * dw)
            paint(rgb, c["caramel"], m2 * (0.78 + 0.35 * st["bass"]) * melt * alive * dw)
            fp = st["front_posts"]
            fall = (y[fp] * 1.8 + st["clock"] * 0.85) % 1.0
            sp = np.clip((0.18 - np.abs(fall - 0.5)) * 16.0, 0.0, 1.0) * (st["grain"][fp] > 0.42)
            paint(rgb, c["crystal"], sp * 0.85 * spark_k * melt * alive, fp)
        else:
            # Scene 3: Bold double-strand golden-honey & caramel helix spiraling round the frame
            helix = np.sin(2.0 * st["around"] - 2.2 * y - ang * 1.45)
            band = np.clip((helix - 0.28) * 3.8, 0.0, 1.0)
            band2 = np.clip((-helix - 0.36) * 3.8, 0.0, 1.0)
            paint(rgb, c["honey"], band * (0.84 + 0.30 * ear.thump) * melt * alive * dw)
            paint(rgb, c["caramel"], band2 * (0.76 + 0.35 * st["bass"]) * melt * alive * dw)
            crest = (helix > 0.78) * (st["grain"] > 0.42) * (z > 0.1)
            paint(rgb, c["crystal"], crest * 0.92 * spark_k * melt * alive)

        # Sweet all the way down: lush glowing honey-caramel coffee bed along bottom rails & front top corners
        br = st["bot_rails"]
        pool_rip = 0.55 + 0.45 * np.sin(st["around"][br] * 3.0 - ang * 1.2)
        bw = np.where(z[br] > 0.5, 1.0, np.where(z[br] > -0.5, 0.72, 0.45)).astype(np.float32)
        paint(rgb, c["caramel"], pool_rip * (0.58 + 0.45 * st["bass"]) * melt * alive * bw, br)
        paint(rgb, c["honey"], (pool_rip > 0.70) * (0.50 + 0.50 * ear.thump) * melt * alive * bw, br)

        if second:
            # Second+ drops: bright sparkling sugar comet streaks racing across the front top rail
            ft = st["front_top"]
            race = (x[ft] * 1.4 - st["clock"] * 0.75) % 1.0
            comet = np.clip((0.18 - np.abs(race - 0.5)) * 16.0, 0.0, 1.0)
            paint(rgb, c["crystal"], comet * 0.85 * spark_k * melt * alive, ft)

    # --- 4. DRUMS & SUB-BASS (always punchy and visible when s.drive is high!) -------------------
    go = drive * alive * st["pre_dim"]
    if go > 0.08:
        # Kick: capillary surge UP front posts before drop; bright honey wave DOWN all 4 posts in drop!
        if st["kick"] < 0.95:
            p_idx = st["all_posts"] if raging else st["front_posts"]
            py = (1.0 - y[p_idx]) * 0.5 if raging else (y[p_idx] + 1.0) * 0.5
            gap = 2.1 * st["kick"] - py
            bolt = np.clip(gap * 16.0, 0.0, 1.0) * np.clip(1.0 - gap / (0.34 if raging else 0.24), 0.0, 1.0)
            paint(rgb, c["honey"] if raging else c["caramel"], bolt * (0.72 + 0.35 * melt) * go, p_idx)

        # Snare: crisp white sugar-crystal fracture shearing outward across front top & bottom rails
        if st["snap"] < 0.85:
            fade_sn = float(np.clip(1.0 - st["snap"] / 0.85, 0.0, 1.0))
            for r_idx, scale in ((st["front_top"], 0.88 if raging else 0.70), (st["front_bot"], 0.72 if raging else 0.38)):
                spread = np.abs(x[r_idx]) - st["snap"] * 1.45
                crack = np.clip((0.15 - np.abs(spread)) * 22.0, 0.0, 1.0) * fade_sn
                crumb = 0.55 + 0.45 * (st["grain"][r_idx] > 0.35)
                paint(rgb, c["crystal"], crack * crumb * scale * go, r_idx)

        # Sub-bass: warm caramel/honey swell along front bottom rail (outside drop, since drop has full pool)
        if not raging:
            fb = st["front_bot"]
            half_w = 0.18 + 0.46 * st["bass"]
            pool = np.clip((half_w - np.abs(x[fb])) * 14.0, 0.0, 1.0)
            paint(rgb, c["caramel"], pool * (0.38 + 0.52 * st["bass"]) * go, fb)

    # Dim non-hero slightly when the vocal shines, then apply Score pre-drop blackout
    rgb *= (1.0 - 0.25 * h.shine * (1.0 - 0.4 * melt)) * s.light

    # --- 5. HERO: SOULFUL VOCAL / RHODES HOOK (melting golden-white crystal cluster on front face)
    v_env = max(st["voice"] * 0.85, float(np.exp(-st["v_age"] / 0.75)) * 0.90)
    if v_env > 0.14 and alive > 0.05:
        fp = st["front_posts"]
        want_x = 1.0 if st["v_side"] == 0 else -1.0
        on_side = (x[fp] * want_x > 0.0).astype(np.float32)
        vy = -0.62 + 1.38 * st["v_pitch"]
        cluster = np.clip((0.24 + 0.12 * v_env - np.abs(y[fp] - vy)) * 18.0, 0.0, 1.0) * on_side
        core = np.clip((0.10 - np.abs(y[fp] - vy)) * 28.0, 0.0, 1.0) * on_side
        hp = v_env * alive * s.hero_light * (0.78 + 0.24 * melt)
        paint(rgb, c["honey"], cluster * hp * 0.80, fp)
        paint(rgb, c["crystal"], core * hp * 0.92, fp)
        if st["v_age"] < 0.65:
            ft = st["front_top"]
            vx = want_x * (0.32 + 0.35 * st["v_pitch"])
            spark = np.clip((0.20 - np.abs(x[ft] - vx)) * 20.0, 0.0, 1.0) * float(np.exp(-st["v_age"] / 0.38))
            paint(rgb, c["glint"], spark * (0.5 + 0.5 * (st["grain"][ft] > 0.4)) * 0.82 * alive * s.hero_light, ft)
