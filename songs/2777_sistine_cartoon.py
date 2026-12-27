"""How a drawing gets on to a ceiling: Michelangelo's pounced cartoon and the Sistine reach.

Before the drop, a pricked parchment sheet hangs under the roof while a charcoal pounce bag pats
along the top rails on the beat, puff by puff, stamping rows of smoky grey dots and showering fine
dust down the front posts. Below on the front floor rail a tiny lamp-yellow painter lies on his back,
one arm raised up the left front post, trembling as each phrase builds and flaring with the voice.
At the drop the parchment peels diagonally away in one sweep, joining the dots into two vast arms
in fresco terracotta and Sistine lapis reaching across the front and roof from opposite corners,
their fingertips held a spark apart that blazes white-gold on every vocal line.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "The Agony & the Ecstasy", "artist": "High Contrast, Selah Corbin", "bpm": 173.02, "seconds": 374}
SWATCHES = {
    "paper": "#b4b8c4",
    "charcoal": "#545d72",
    "lamp": "#ffd038",
    "terra": "#eb521e",
    "lapis": "#1852ff",
    "spark": "#fff5cc",
}
KNOBS = {
    "reach": Knob(1.0, 0.4, 1.4),
    "dust": Knob(1.0, 0.0, 1.8),
}
PADS = {
    "pounce": Pad("fire", "paper"),
    "spark": Pad("hold", "spark"),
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
    top_front = top_rail & front
    floor_front = (y < -0.78) & (~at.post) & front
    left_fpost = at.post & (x < -0.55) & front
    right_fpost = at.post & (x > 0.55) & front
    # Inner strip of the left front post for the painter's slender outstretched arm
    left_inner = left_fpost & (x > x[left_fpost].min() + 0.07)
    # Pricked-paper dot positions along the top rails (10 crisp spaced dots per rail)
    along_top = np.where(np.abs(z) > np.abs(x), x, z).astype(np.float32)
    dot_cell = ((along_top + 1.0) * 5.0) % 1.0
    prick = (np.abs(dot_cell - 0.5) < 0.16) & (y > 0.78)
    # Arm progress from elbow (mid post) up and across top rail to fingertip (x=0, y=1, z=1)
    left_reach = np.where(at.post & (x < -0.45), (y + 1.0) * 0.5, 1.0 + (x + 1.0)).astype(np.float32)
    right_reach = np.where(at.post & (x > 0.45), (y + 1.0) * 0.5, 1.0 + (1.0 - x)).astype(np.float32)
    # Diagonal peel coordinate from top-left-front (-1, 1, 1) to bottom-right-back (1, -1, -1)
    peel_coord = ((-x + y + z) / 3.0).astype(np.float32)
    # Distance to the fingertip spark point at top-front centre (0, 1, 1)
    spark_d = np.sqrt((x ** 2) + ((y - 1.0) ** 2) + ((z - 1.0) ** 2)).astype(np.float32)
    bot_d = np.sqrt((x ** 2) + ((y + 1.0) ** 2) + ((z - 1.0) ** 2)).astype(np.float32)
    crowd = np.where(z > 0.30, 1.0, np.where(z > -0.30, 0.50, 0.32)).astype(np.float32)
    return {
        "hero": Hero("voice", 280, 1100),
        "score": Score(),
        "x": x,
        "y": y,
        "z": z,
        "post": at.post,
        "front": front,
        "top_rail": top_rail,
        "top_front": top_front,
        "floor_front": floor_front,
        "left_fpost": left_fpost,
        "left_inner": left_inner,
        "right_fpost": right_fpost,
        "prick": prick,
        "left_reach": left_reach,
        "right_reach": right_reach,
        "peel_coord": peel_coord,
        "spark_d": spark_d,
        "bot_d": bot_d,
        "crowd": crowd,
        "grain": at.grain,
        "lane": at.lane.astype(np.float32),
        "clock": 0.0,
        "count": 0,
        "pat_x": -0.8,
        "pat_dir": 1.0,
        "pat_age": 9.0,
        "dots_lit": 0.18,
        "dust_fall": 0.0,
        "dust_burst": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "peel": 99.0,
        "spark_age": 9.0,
        "spark_wave": 9.0,
        "voice_s": 0.0,
        "note_gap": 9.0,
        "snap_flip": 1.0,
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
            clock=0.0, count=0, pat_x=-0.8, pat_dir=1.0, pat_age=9.0, dots_lit=0.18,
            dust_fall=0.0, dust_burst=0.0, kick_age=9.0, snap_age=9.0, bass=0.0,
            peel=99.0, spark_age=9.0, spark_wave=9.0, voice_s=0.0, note_gap=9.0,
        )

    alive = min(1.0, 3.2 * f.energy)
    reach_k = float(f.knob["reach"])
    dust_k = float(f.knob["dust"])
    hold_spark = 1.0 if f.pad["spark"].held else 0.0

    st["clock"] += beats * way
    st["pat_age"] += beats
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    if ear.snap:
        st["snap_age"] = 0.0
        st["snap_flip"] *= -1.0
    else:
        st["snap_age"] += beats
    st["peel"] += beats
    st["spark_age"] += beats
    st["spark_wave"] += beats
    st["note_gap"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["voice_s"] += (h.level - st["voice_s"]) * (1.0 - np.exp(-beats / 0.35))

    if ear.beat:
        st["count"] += 1
        st["pat_x"] += 0.34 * st["pat_dir"]
        if st["pat_x"] > 0.92:
            st["pat_x"], st["pat_dir"] = 0.92, -1.0
        elif st["pat_x"] < -0.92:
            st["pat_x"], st["pat_dir"] = -0.92, 1.0
        st["pat_age"] = 0.0
        st["dots_lit"] = min(1.0, st["dots_lit"] + 0.05)

    if ear.snap or f.pad["pounce"].pressed:
        st["dust_burst"] = 1.0
        if f.pad["pounce"].pressed:
            st["pat_age"] = 0.0
            st["dots_lit"] = min(1.0, st["dots_lit"] + 0.15)
    st["dust_burst"] *= np.exp(-beats / 1.3)
    st["dust_fall"] += beats * way * (0.45 + 0.95 * s.drive + 0.55 * st["dust_burst"])

    if s.drop:
        st["peel"] = 0.0
        st["spark_age"] = 0.0
        st["spark_wave"] = 0.0

    if h.note and st["note_gap"] > 0.25:
        st["note_gap"] = 0.0
        st["spark_age"] = 0.0
        st["spark_wave"] = 0.0

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    tighten = float(np.clip((9.0 - s.togo) / 7.5, 0.0, 1.0)) if s.togo < 10.0 else 0.0
    if not raging and s.calm > 6.0:
        st["dots_lit"] = max(0.18, st["dots_lit"] - beats * 0.03)

    x, y, z = st["x"], st["y"], st["z"]
    front, top_rail, top_front = st["front"], st["top_rail"], st["top_front"]
    crowd = st["crowd"]
    paper, charcoal, lamp, terra, lapis, spark = (
        c["paper"], c["charcoal"], c["lamp"], c["terra"], c["lapis"], c["spark"],
    )
    act = (s.scene + (2 if second else 0)) % 4
    bar_flip = 1.0 if (st["count"] // 8) % 2 == 0 else -1.0

    # --- 1. THE PRICKED CARTOON & THE PAINTER (Intro, Verses, Bridges, Breakdowns) -------------
    if not raging or st["peel"] < 1.65:
        if not raging:
            paper_mask = np.ones(len(x), np.float32)
        else:
            front_peel = 0.80 - 1.55 * st["peel"]
            paper_mask = inside(st["peel_coord"] - front_peel, 0.07)

        build_dim = 1.0 - 0.62 * tighten
        active = alive * build_dim

        # Translucent parchment sheet hanging under the roof + spaced smoky charcoal pounce dots
        sheet = ((y > 0.85) & (z > -0.25)).astype(np.float32) * (0.14 + 0.14 * s.drive)
        paint(rgb, charcoal, sheet * crowd * paper_mask * active)

        dot_on = st["prick"] & ((x + 1.0) * 0.5 <= st["dots_lit"] + 0.12)
        dot_pwr = (0.55 + 0.42 * s.drive + 0.25 * ear.thump) * active
        paint(rgb, paper, dot_on * (z > -0.35) * crowd * paper_mask * dot_pwr)

        # The charcoal bag patting along the ceiling rail: puff, puff!
        if st["pat_age"] < 0.85:
            puff_r = 0.18 + 0.36 * st["pat_age"]
            puff = np.clip(1.0 - np.abs(x - st["pat_x"]) / puff_r, 0.0, 1.0) * top_rail
            p_fade = float(np.clip(1.0 - st["pat_age"] / 0.85, 0.0, 1.0))
            paint(rgb, paper, puff * crowd * paper_mask * p_fade * active * (0.85 + 0.45 * s.drive))

        # Falling charcoal dust streaming down the posts into the painter's eyes
        if dust_k > 0.02:
            trail = (y * 1.9 + st["dust_fall"] + st["lane"] * 1.7) % 1.0
            grains = np.exp(-trail / 0.12) * (st["grain"] > (0.62 - 0.28 * s.drive))
            dust_w = st["post"] * (0.24 + 0.62 * s.drive + 0.60 * st["dust_burst"]) * dust_k
            paint(rgb, paper, grains * dust_w * crowd * paper_mask * active * 0.90)

        # High-drive liquid DnB verses/bridges (e.g. 88s-155s before Drop 1):
        # Underdrawing pigment pulses in terracotta & lapis flash through the pricked cartoon + front posts!
        if s.drive > 0.30 and st["kick_age"] < 0.90:
            k_fade = float(np.clip(1.0 - st["kick_age"] / 0.90, 0.0, 1.0))
            k_wave = np.clip(1.0 - np.abs(np.abs(x) - 1.10 * st["kick_age"]) / 0.22, 0.0, 1.0) * (y < -0.78)
            paint(rgb, lamp, k_wave * crowd * paper_mask * k_fade * s.drive * active * 0.95)
            # Underdrawing colour peeking through both halves of the ceiling and right post
            paint(rgb, terra, (dot_on & (x < -0.08) & front) * paper_mask * k_fade * s.drive * active * 0.95)
            paint(rgb, lapis, ((dot_on & (x > 0.08) & front) | (st["right_fpost"] & (y > 0.15))) * paper_mask * k_fade * s.drive * active * 0.88)

        if s.drive > 0.30 and st["snap_age"] < 0.65:
            s_fade = float(np.clip(1.0 - st["snap_age"] / 0.65, 0.0, 1.0))
            side_p = st["right_fpost"] if st["snap_flip"] > 0 else st["left_fpost"]
            paint(rgb, paper, (side_p & (y > -0.35)) * paper_mask * s_fade * s.drive * active * 1.05)

        # The tiny lamp-yellow painter lying on his back on the front floor rail, slender arm up & trembling
        phrase_tremble = (st["count"] % 16) / 16.0
        shake = 0.10 * phrase_tremble * np.sin(st["clock"] * 20.0)
        body = st["floor_front"] & (x > -0.68) & (x < 0.02)
        arm_h = -0.52 + 0.58 * max(st["voice_s"], 0.28 * s.drive) + 0.22 * phrase_tremble + shake
        arm = st["left_inner"] & (y < arm_h) & (y > -0.95)
        painter_pwr = (0.62 + 0.45 * st["voice_s"] + 0.25 * st["bass"]) * active
        paint(rgb, lamp, body * paper_mask * painter_pwr)
        paint(rgb, lamp, arm * paper_mask * painter_pwr * 1.15)
        tip = st["left_fpost"] & (np.abs(y - arm_h) < 0.09)
        paint(rgb, spark, tip * paper_mask * (0.65 + 0.55 * st["voice_s"]) * active)

    # --- 2. THE FRESCO REVEALED (Drop & Raging Chorus: Terracotta & Lapis Arms) ----------------
    if raging:
        if st["peel"] < 1.65:
            front_peel = 0.80 - 1.55 * st["peel"]
            revealed = inside(front_peel - st["peel_coord"], 0.07)
            peel_curl = skin(st["peel_coord"] - front_peel, 0.13)
        else:
            revealed = np.ones(len(x), np.float32)
            peel_curl = None

        fresco_pwr = (0.88 + 0.36 * ear.thump + 0.24 * st["bass"]) * alive
        # Crisp dark gap between the two outstretched fingertips (tightens on kicks & vocals, never muddies)
        gap = max(0.12, (0.28 - 0.09 * ear.thump - 0.05 * st["voice_s"]) / reach_k)
        surge_p = min(2.0, st["kick_age"] * 2.4) if st["kick_age"] < 1.0 else -1.0

        if act == 0:
            # Classic Sistine Reach: Terracotta up left post + across left roof; Lapis up right post + across right roof
            l_arm = ((st["left_fpost"] & (y > -0.72)) | ((y > 0.78) & (x < -gap) & (z > -0.35))).astype(np.float32)
            r_arm = ((st["right_fpost"] & (y > -0.72)) | ((y > 0.78) & (x > gap) & (z > -0.35))).astype(np.float32)
            floor_g = (st["floor_front"] & (np.abs(x) > 0.50)).astype(np.float32) * (0.28 + 0.45 * st["bass"])
            paint(rgb, terra, l_arm * crowd * revealed * fresco_pwr * 1.15)
            paint(rgb, lapis, r_arm * crowd * revealed * fresco_pwr * 1.15)
            paint(rgb, lamp, floor_g * revealed * alive * 0.72)

            if surge_p >= 0.0:
                ls = np.clip(1.0 - np.abs(st["left_reach"] - surge_p) / 0.26, 0.0, 1.0) * l_arm
                rs = np.clip(1.0 - np.abs(st["right_reach"] - surge_p) / 0.26, 0.0, 1.0) * r_arm
                paint(rgb, lamp, ls * crowd * revealed * alive * 0.85)
                paint(rgb, spark, rs * crowd * revealed * alive * 0.72)

        elif act == 1:
            # Diagonal Creation Arch: Terracotta rising from bottom-left, Lapis descending from top-right
            diag_c = x + 0.65 * y
            band_w = (0.56 + 0.18 * st["bass"]) * reach_k
            l_diag = inside(diag_c + gap * 1.25, 0.05) * inside(-(diag_c + gap * 1.25 + band_w), 0.05)
            r_diag = inside(-diag_c + gap * 1.25, 0.05) * inside(diag_c - (gap * 1.25 + band_w), 0.05)
            paint(rgb, terra, l_diag * crowd * revealed * fresco_pwr * 1.15)
            paint(rgb, lapis, r_diag * crowd * revealed * fresco_pwr * 1.15)
            halo = top_front * (np.abs(x) < 0.36) * (0.28 + 0.50 * ear.thump)
            paint(rgb, lamp, halo * revealed * alive)

        elif act == 2:
            # Plaster & Gold Leaf (Drop 2 entry): full architectural vault with front+back reaching arms & sweeping gold leaf
            side_l = (x < -gap) & ((y > 0.65) | (st["post"] & (y > -0.45)))
            side_r = (x > gap) & ((y > 0.65) | (st["post"] & (y > -0.45)))
            paint(rgb, terra, side_l * crowd * revealed * fresco_pwr * 1.12)
            paint(rgb, lapis, side_r * crowd * revealed * fresco_pwr * 1.12)
            leaf = (y < -0.78) & (np.abs(x - 0.65 * np.sin(st["clock"] * 0.65)) < (0.40 + 0.22 * st["bass"]))
            paint(rgb, lamp, leaf * crowd * revealed * alive * (0.68 + 0.45 * ear.thump))

        else:
            # Ecstasy Vault: arms swap polarity every 8 beats with counter-reaching floor arms
            l_side = (x * bar_flip < -gap) & (y > 0.72)
            r_side = (x * bar_flip > gap) & (y > 0.72)
            l_low = (x * bar_flip > gap) & (y < -0.72)
            r_low = (x * bar_flip < -gap) & (y < -0.72)
            post_l = st["post"] & (x * bar_flip < -0.55) & (y > -0.25)
            post_r = st["post"] & (x * bar_flip > 0.55) & (y < 0.25)
            paint(rgb, terra, (l_side | l_low | post_l) * crowd * revealed * fresco_pwr * 1.10)
            paint(rgb, lapis, (r_side | r_low | post_r) * crowd * revealed * fresco_pwr * 1.10)
            if ear.thump > 0.25:
                paint(rgb, lamp, (st["bot_d"] < 0.52) * front * revealed * ear.thump * alive * 0.90)

        # Snare ignites a sharp central fingertip spark + gilded corner braces (keeps dark gap intact!)
        if st["snap_age"] < 0.55:
            s_fade = float(np.clip(1.0 - st["snap_age"] / 0.55, 0.0, 1.0))
            pinpoint = top_front & (np.abs(x) < 0.16)
            paint(rgb, spark, pinpoint * revealed * s_fade * alive * 1.25)
            corners = (np.abs(x) > 0.80) & (np.abs(y) > 0.80) & front
            paint(rgb, lamp, corners * revealed * s_fade * alive * 0.85)

        if peel_curl is not None:
            p_fade = float(np.clip(1.0 - st["peel"] / 1.65, 0.0, 1.0))
            paint(rgb, paper, peel_curl * p_fade * alive * 1.15)
            paint(rgb, spark, (peel_curl ** 2) * p_fade * alive * 0.70)

    rgb *= (1.0 - 0.24 * h.shine * (0.45 if raging else 1.0)) * s.light

    # --- 3. HERO: THE VOICE & THE DIVINE FINGERTIP SPARK ---------------------------------------
    if raging or hold_spark > 0.5:
        sp_burst = float(np.exp(-st["spark_age"] / 0.55))
        sp_lvl = max(sp_burst, 0.65 * h.level * h.on, hold_spark) * alive * s.hero_light
        if sp_lvl > 0.04:
            # Pinpoint blazing spark right in the gap between the two fingertips
            core = np.clip(1.0 - st["spark_d"] / (0.18 + 0.12 * sp_lvl), 0.0, 1.0) * front
            k = np.flatnonzero(core > 0.05)
            if k.size:
                w = (core[k] * sp_lvl).astype(np.float32)[:, None]
                rgb[k] = rgb[k] * (1.0 - 0.80 * np.minimum(1.0, w)) + spark * w * 1.40
        if st["spark_wave"] < 1.20:
            w_rad = 0.14 + 1.45 * st["spark_wave"]
            w_ring = skin(st["spark_d"] - w_rad, 0.10) * (front & (y > 0.10))
            w_fade = float(np.clip(1.0 - st["spark_wave"] / 1.20, 0.0, 1.0))
            paint(rgb, spark, w_ring * w_fade * alive * s.hero_light * 0.95)
    else:
        v_burst = float(np.exp(-st["spark_age"] / 0.65))
        v_lvl = max(v_burst * 0.85, 0.75 * h.level * h.on) * alive * s.hero_light
        if v_lvl > 0.05:
            vx = -0.75 + 1.50 * float(h.pitch)
            trace = np.clip(1.0 - np.abs(x - vx) / 0.24, 0.0, 1.0) * top_front
            paint(rgb, lamp, trace * v_lvl * 0.90)
            paint(rgb, spark, (trace > 0.68) * v_lvl * 0.85)
