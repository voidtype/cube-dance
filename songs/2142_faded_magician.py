"""Switch-glass remixed for The Magician's sunlit house magic: the front of the cube is still the
frosted glass pane with a hard-edged silhouette of a woman behind it (from the original Faded show),
now cast in electric emerald-jade against warm champagne frost and velvet coral refraction.

Through the driving house intro vertical frost blinds breathe on the kick while her emerald form
glides smoothly across the front pane on each vocal syllable, leaving sea-teal smears behind her.
In the breakdowns breath mist rises from the floor and a clap wipes it clean; in the build a fast
squeegee pulls the glass dark down to her razor-thin mint outline. Each drop swings the glass wide
into gliding champagne louvers, mirrored twin silhouettes, slanted revolving prism doors, and an
inverted coral-frosted silhouette doorway across the front and sides."""

import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Faded - The Magician Remix", "artist": "ZHU, The Magician", "bpm": 125.0, "seconds": 335}
SWATCHES = {
    "her": "#00e6a0",
    "edge": "#b2ffea",
    "smear": "#087874",
    "mist": "#f0dbb8",
    "coral": "#ff385c",
}
KNOBS = {
    "frost": Knob(1.0, 0.2, 1.6),
    "louvers": Knob(1.0, 0.4, 2.0),
}
PADS = {
    "wipe": Pad("fire", "coral"),
    "frost": Pad("hold", "mist"),
}
SPOTS = (-0.92, -0.32, 0.36, 0.92, 0.14, -0.58)
GLIDE = (-0.85, 0.85, -0.15, 0.55, -0.60, 0.25, 0.90, -0.40)


def _paint(rgb, idx, tone, amount):
    on = np.flatnonzero(amount > 0.005)
    if on.size:
        sel = idx[on]
        a = amount[on]
        rgb[sel, 0] += tone[0] * a
        rgb[sel, 1] += tone[1] * a
        rgb[sel, 2] += tone[2] * a


def setup(cube):
    at = Place(cube)
    x = at.x.astype(np.float32)
    y = at.up.astype(np.float32)
    z = at.z.astype(np.float32)

    front_idx = np.flatnonzero(z > 0.62)
    side_idx = np.flatnonzero((z <= 0.62) & (z > -0.62))
    pane_idx = np.flatnonzero(z > -0.62)  # front + sides
    back_idx = np.flatnonzero(z <= -0.62)
    fpost_idx = np.flatnonzero(at.post & (z > 0.55))

    wave = (0.045 * np.sin(4.3 * x + 1.0) + 0.03 * np.sin(9.1 * x + 2.2 * z)).astype(np.float32)
    return {
        "hero": Hero("voice", 280, 1250),
        "bass": Hero("bass", 45, 235),
        "score": Score(fade=True),
        "front_idx": front_idx,
        "fx": x[front_idx],
        "fy": y[front_idx],
        "fwave": wave[front_idx],
        "fgrain": at.grain[front_idx],
        "pane_idx": pane_idx,
        "px": x[pane_idx],
        "py": y[pane_idx],
        "pz": z[pane_idx],
        "p_is_front": (z[pane_idx] > 0.62).astype(np.float32),
        "pwave": wave[pane_idx],
        "side_idx": side_idx,
        "back_idx": back_idx,
        "bx": x[back_idx],
        "fpost_idx": fpost_idx,
        "fpost_y": y[fpost_idx],
        # Dynamic state
        "clock": 0.0,
        "spot": 0,
        "pos": 0.0,
        "ghosts": [],
        "fog": 0.0,
        "wipe_t": 9.0,
        "wipe_cd": 0.0,
        "wipe_dir": 1.0,
        "gap": 9.0,
        "flick": 0,
        "age": 9.0,
        "kick": 9.0,
        "snare": 9.0,
        "drop_boost": 99.0,
    }


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    bass = st["bass"].hear(f.audio, ear, dt, s.span)

    if f.discontinuity:
        st["ghosts"].clear()
        st.update(clock=0.0, fog=0.0, wipe_t=9.0, gap=9.0, flick=0, age=9.0,
                  kick=9.0, snare=9.0, drop_boost=99.0)

    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    alive = min(1.0, 3.2 * f.energy)
    st["clock"] += beats * way
    st["age"] += beats
    st["gap"] += beats
    st["wipe_t"] += beats
    st["wipe_cd"] = max(0.0, st["wipe_cd"] - dt)
    st["kick"] += beats
    st["snare"] += beats
    st["drop_boost"] += beats

    frost_k = float(f.knob["frost"])
    louv_k = float(f.knob["louvers"])
    frost_held = f.pad["frost"].held

    if ear.kick:
        st["kick"] = 0.0
    if ear.snap:
        st["snare"] = 0.0
        st["wipe_t"] = 0.0
        st["wipe_dir"] = -st["wipe_dir"]
    if f.pad["wipe"].pressed and st["wipe_cd"] <= 0.0:
        st["wipe_t"] = 0.0
        st["wipe_cd"] = 0.40  # max < 3/s
        st["wipe_dir"] = -st["wipe_dir"]

    if s.drop:
        st["flick"], st["age"], st["drop_boost"] = 0, 0.0, 0.0
    elif s.storm > 0.5 and ear.beat:
        st["flick"] += 1
        st["age"] = 0.0

    # Active drop / chorus groove vs quiet glass (intro / breakdowns / builds)
    in_drop = s.storm > 0.50 and s.drops > 0
    drop_mix = float(np.clip((s.storm - 0.35) / 0.30, 0.0, 1.0)) if s.drops > 0 else 0.0
    quiet_mix = 1.0 - drop_mix

    # Pre-drop squeegee hold-down: thin the glass in the last 10 beats before a drop
    pre_hold = float(np.clip((s.togo - 0.8) / 9.0, 0.18, 1.0)) if (s.togo < 10.0 and not in_drop) else 1.0

    # Vocal syllables glide her silhouette smoothly to a new spot along the front glass
    if h.note and not in_drop and st["gap"] > 0.85:
        st["ghosts"] = st["ghosts"][-3:] + [[0.0, st["pos"]]]
        st["spot"] = (st["spot"] + 1) % len(SPOTS)
        st["gap"] = 0.0

    target_pos = GLIDE[(st["flick"] // 2) % len(GLIDE)] if in_drop else SPOTS[st["spot"]]
    st["pos"] += (target_pos - st["pos"]) * (1.0 - np.exp(-beats / (0.35 if in_drop else 0.55)))

    # --- 1. INTRO / BREAKDOWN / BUILD GLASS (front pane, warm champagne mist & emerald figure) ---
    if quiet_mix > 0.02:
        q = quiet_mix * alive * pre_hold
        fx, fy = st["fx"], st["fy"]

        want_fog = 0.08 + 0.48 * h.level * h.shine + 0.22 * ear.rumble * s.drive
        if frost_held:
            want_fog = 0.95
        st["fog"] += (want_fog - st["fog"]) * (1.0 - np.exp(-beats / (0.8 if want_fog > st["fog"] else 1.6)))

        # Clap / pad squeegee sweeps across the front pane wiping mist away
        wipe_clear = 1.0
        if st["wipe_t"] < 2.2:
            w_pos = st["wipe_dir"] * (-1.15 + 2.30 * min(1.0, st["wipe_t"] / 0.75))
            squeegee = np.clip(1.0 - np.abs(fx - w_pos) * 7.5, 0.0, 1.0) * np.float32(np.exp(-st["wipe_t"] / 0.75))
            _paint(rgb, st["front_idx"], c["coral"], squeegee * np.float32(0.85 * q))
            wipe_clear = 0.35 + 0.65 * float(np.clip(st["wipe_t"] / 2.2, 0.0, 1.0))

        # Breath mist rising from floor + subtle vertical house blinds when intro kick drives
        breath = np.clip((np.float32(st["fog"] * wipe_clear) - fy + st["fwave"] * np.float32(1.0 + 0.5 * np.sin(0.9 * st["clock"]))) * 4.5, 0.0, 1.0)
        if s.drive > 0.45 and not frost_held:
            # Magician's house intro: crisp vertical frost ribs breathing with the 4-on-the-floor kick
            rib = (np.sin(fx * np.float32(5.0 * louv_k) + np.float32(st["clock"] * 0.6)) > np.float32(0.15 - 0.35 * ear.thump)).astype(np.float32)
            mist_m = np.maximum(breath * 0.65, rib * np.float32(0.42 + 0.38 * ear.thump))
        else:
            mist_m = breath
        _paint(rgb, st["front_idx"], c["mist"], mist_m * np.float32((0.32 + 0.16 * ear.thump * s.drive) * q * frost_k))

        # Fading sea-teal thumbprint smears where she stood before
        for ghost in st["ghosts"]:
            ghost[0] += beats
            old = ghost[0]
            if old < 3.4:
                wide = 0.18 + 0.08 * old
                smear = np.clip(1.2 - np.abs(fx - np.float32(ghost[1])) / np.float32(wide), 0.0, 1.0) ** 1.5
                _paint(rgb, st["front_idx"], c["smear"], smear * np.float32(0.82 * (1.0 - old / 3.4) ** 1.3 * q))
        st["ghosts"] = [g for g in st["ghosts"] if g[0] < 3.4]

        # Her silhouette behind the glass: crisp hard-edged emerald block + mint rim
        half = np.float32(0.18 + 0.14 * h.level)
        gap = np.abs(fx - np.float32(st["pos"]))
        body = (gap < half).astype(np.float32)
        rim = (body > 0.5) & (gap > half - 0.055)
        if frost_held:
            # Pad hold turns glass milky and cuts her as a dark mint-rimmed silhouette
            rgb[st["front_idx"]] *= (1.0 - 0.85 * body)[:, None]
            _paint(rgb, st["front_idx"], c["edge"], rim.astype(np.float32) * np.float32(1.05 * alive * s.hero_light))
        else:
            rgb[st["front_idx"]] *= (1.0 - 0.85 * body * np.float32(quiet_mix))[:, None]
            shown = np.float32((0.48 + 0.72 * h.level) * alive * quiet_mix * s.hero_light * (0.45 + 0.55 * pre_hold))
            _paint(rgb, st["front_idx"], c["her"], body * shown)
            _paint(rgb, st["front_idx"], c["edge"], rim.astype(np.float32) * shown * 0.85)

        # In the build (s.togo < 16), coral horizontal refraction line ticks faster up the front posts
        if s.togo < 16.0:
            b_prog = (16.0 - s.togo) / 16.0
            tick_y = np.float32((st["clock"] * (0.8 + 1.4 * b_prog)) % 1.0)
            bar = np.clip(1.0 - np.abs(st["fpost_y"] - tick_y) * 9.0, 0.0, 1.0)
            _paint(rgb, st["fpost_idx"], c["coral"], bar * np.float32((0.45 + 0.55 * ear.thump) * q))

    # --- 2. REMIXED DROPS: gliding champagne louvers, twin mirror, prism doors, inverted frost ---
    if drop_mix > 0.02:
        burst = float(np.clip(1.0 - st["drop_boost"] / 10.0, 0.0, 1.0))
        on = drop_mix * alive
        n, age = st["flick"], st["age"]
        # Rotate starting scene across the 3 drops so Drop 1, Drop 2, Drop 3 each open differently!
        scene = (s.scene + max(0, s.drops - 1)) % 4
        if frost_held:
            scene = 3
        hit = float(np.exp(-age / 0.36))
        growl = float(0.40 + 0.60 * max(bass.level, ear.rumble))

        px, py, pz = st["px"], st["py"], st["pz"]
        p_front = st["p_is_front"]
        pane_w = p_front + np.float32(0.52 + 0.30 * burst) * (1.0 - p_front)
        spot = np.float32(st["pos"])

        if scene == 0:
            # Venetian louver glide: frosted champagne slats tilt/sweep smoothly on every kick;
            # her bold emerald silhouette glides behind the open clear gaps
            slat_f = np.float32(3.0 * louv_k)
            slat = (py * slat_f - np.float32(st["clock"] * 0.38 * louv_k)) % 1.0
            open_w = np.float32(0.46 - 0.14 * hit)
            fogged = (slat < open_w).astype(np.float32) * pane_w
            gap = np.abs(px - spot)
            body = ((slat >= open_w) & (gap < 0.78)).astype(np.float32) * p_front
            rim = ((slat >= open_w) & (gap >= 0.66) & (gap < 0.78)).astype(np.float32) * p_front
        elif scene == 1:
            # Magician's split-mirror twin: two emerald silhouettes glide symmetrically inward/outward
            mir = np.float32(0.28 + 0.58 * (0.5 + 0.5 * np.sin(st["clock"] * np.pi / 4.0)))
            gap = np.abs(np.abs(px) - mir)
            body = (gap < 0.34).astype(np.float32) * p_front
            rim = ((gap >= 0.25) & (gap < 0.34)).astype(np.float32) * p_front
            swap = ((px < 0.0) == (n % 2 == 0)).astype(np.float32)
            fogged = swap * (1.0 - body) * pane_w
        elif scene == 2:
            # Revolving diagonal prism glass doors sweeping continuously across the front & sides
            diag = (px * 0.65 + py * 1.15 - np.float32(st["clock"] * 0.45 * louv_k)) % 1.0
            fogged = (diag < 0.44).astype(np.float32) * pane_w
            gap = np.abs(px - spot)
            body = ((diag >= 0.46) & (gap < 0.74)).astype(np.float32) * p_front
            rim = (np.abs(diag - 0.45) < 0.06).astype(np.float32) * pane_w
        else:
            # Inverted coral-frosted glass: champagne frost fills the pane, her silhouette cuts
            # a crisp dark doorway edged in blazing mint-emerald!
            gap = np.abs(px - spot)
            hole = (gap < 0.42).astype(np.float32) * p_front
            fogged = (1.0 - hole) * np.clip(np.float32(0.75 + 0.28 * hit) + 5.0 * st["pwave"], 0.0, 1.0) * pane_w
            body = np.zeros_like(px)
            rim = ((gap < 0.44) & (gap > 0.33)).astype(np.float32) * p_front

        # Paint frosted champagne pane + warm coral kick refraction
        mist_lvl = np.float32(on * (0.36 + 0.30 * hit + 0.20 * growl + 0.26 * burst) * frost_k)
        _paint(rgb, st["pane_idx"], c["mist"], fogged * mist_lvl)
        _paint(rgb, st["pane_idx"], c["coral"], fogged * np.float32(on * (0.38 * hit + 0.42 * burst)) * (1.0 - py * 0.55))

        # Paint her emerald silhouette + mint prism rim
        _paint(rgb, st["pane_idx"], c["her"], body * np.float32(on * (0.85 + 0.50 * growl + 0.35 * burst)))
        _paint(rgb, st["pane_idx"], c["edge"], rim * np.float32(on * (0.70 + 0.45 * hit + 0.35 * h.level)))

        # Drop impact sweep: crisp coral-mint louver flash opening across the front on beat 0-2
        if st["drop_boost"] < 2.2:
            d_wave = np.clip(1.0 - np.abs(np.abs(px) - np.float32(min(1.1, st["drop_boost"] * 0.75))) * 3.5, 0.0, 1.0)
            _paint(rgb, st["pane_idx"], c["edge"], d_wave * pane_w * np.float32(np.exp(-st["drop_boost"] / 0.85) * alive * 0.95))

        # Snare / clap: coral refraction bar + thumbprint on front posts & back depth accent
        if st["snare"] < 0.50:
            s_fade = np.float32(np.exp(-st["snare"] / 0.16) * on)
            thumb = np.clip(1.3 - np.abs(st["fpost_y"] - 0.50) * 6.5, 0.0, 1.0)
            _paint(rgb, st["fpost_idx"], c["coral"], thumb * s_fade * 1.05)
            # Back depth click opposite her position
            back_c = (np.abs(st["bx"] + spot) < 0.34).astype(np.float32)
            _paint(rgb, st["back_idx"], c["her"], back_c * s_fade * 0.65)

        # Offbeat hats: subtle mint sparkle along frosted front edges
        if ear.air > 0.25:
            spark = ((st["fgrain"] + 0.37 * int(st["clock"] * 4)) % 1.0 < 0.045 * ear.air).astype(np.float32)
            _paint(rgb, st["front_idx"], c["edge"], spark * np.float32(on * 0.80))

    # Pre-drop fade from Score
    rgb *= np.float32(s.light)

    # Voice hero gleam on top so ZHU's falsetto always cuts through
    if h.shine > 0.08:
        gap = np.abs(st["fx"] - np.float32(st["pos"]))
        gleam = np.clip(1.0 - np.abs(gap - 0.22) * 10.0, 0.0, 1.0)
        _paint(rgb, st["front_idx"], c["edge"], gleam * np.float32(h.shine * h.level * alive * s.hero_light * 0.75))

    f.light("wipe", c["coral"], 0.25 + 0.75 * float(np.clip(1.0 - st["wipe_t"] / 1.5, 0.0, 1.0)))
    f.light("frost", c["mist"], 0.25 + 0.75 * (1.0 if frost_held else drop_mix))
