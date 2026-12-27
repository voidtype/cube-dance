"""One person singing inside an empty wartime oil tank in the Highlands, where a note takes nearly
two minutes to die: one dove-pearl light stands in the middle of the front floor edge against dark
iron. Each vocal phrase leaves her as a thin luminous hoop in pewter, lilac, or faint rose that
glides up the walls and lingers until nine voices stack together. At the drop the hoops snap into
one rising chord, lifting around the wireframe as a full choir; on the second drop rising and falling
echo hoops intersect in pearl-white harmony."""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lonesong", "artist": "Feint", "bpm": 175.01, "seconds": 252}
SWATCHES = {
    "iron": "#36506e",
    "dove": "#e6eef8",
    "pewter": "#8ab0cf",
    "lilac": "#be82ff",
    "rose": "#ff7ab2",
    "choir": "#fff0f8",
}
KNOBS = {
    "echo": Knob(1.0, 0.3, 1.8),
    "choir": Knob(1.0, 0.2, 1.8),
}
PADS = {
    "sing": Pad("fire", "rose"),
    "chord": Pad("hold", "lilac"),
}
MAX_HOOPS = 9
BINS = 256


def add(rgb, col, mask, idx=None):
    lit = np.flatnonzero(mask > 0.008)
    if not lit.size:
        return
    m = mask[lit].astype(np.float32)[:, None]
    if idx is None:
        rgb[lit] += col * m
    else:
        rgb[idx[lit]] += col * m


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    depth = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.56, 0.34)).astype(np.float32)
    front_w = np.where(z > 0.25, 1.0, np.where(z > -0.35, 0.65, 0.42)).astype(np.float32)
    posts = np.flatnonzero(cube.posts)
    front_posts = np.flatnonzero(cube.posts & (z > 0.35))
    top_front = np.flatnonzero((y > 0.85) & (z > 0.35))
    low_front = np.flatnonzero((y < -0.85) & (z > 0.35))
    # 1D height lookup table bins so any number of horizontal hoops paint in a single fast gather!
    y_grid = np.linspace(-1.10, 1.10, BINS, dtype=np.float32)
    y_bin = np.clip(((y + 1.10) * (BINS - 1) / 2.20).astype(np.int32), 0, BINS - 1)
    # Singer stands center-front on the bottom floor rail so the crowd faces her directly
    singer_d = np.sqrt(np.square(x) + np.square(y + 1.0) + np.square(z - 1.0)).astype(np.float32)
    singer_near = np.flatnonzero(singer_d < 0.75)
    hoops = [
        [-0.55, 0.055, 0, 0.0, 0.85],
        [-0.05, 0.048, 1, 2.0, 0.72],
        [0.45, 0.044, 2, 4.0, 0.62],
    ]
    return {
        "hero": Hero("lead", 300, 1050),
        "score": Score(),
        "grain": at.grain,
        "x": x,
        "y": y,
        "z": z,
        "depth": depth,
        "front_w": front_w,
        "y_grid": y_grid,
        "y_bin": y_bin,
        "lut": np.zeros((BINS, 3), np.float32),
        "posts": posts,
        "front_posts": front_posts,
        "top_front": top_front,
        "low_front": low_front,
        "singer_near": singer_near,
        "singer_d": singer_d[singer_near],
        "hoops": hoops,
        "next_col": 0,
        "spawn_wait": 0.0,
        "sing_cd": 0.0,
        "clock": 0.0,
        "bass": 0.0,
        "kick": 9.0,
        "snare": 9.0,
        "snare_flip": 1.0,
        "swell": 9.0,
        "choir_amt": 0.0,
        "drop_num": 0,
        "melody_flare": 0.0,
        "melody_y": 0.0,
        "beat_n": 0,
    }


def spawn_hoop(st, col=None, speed=0.055, strength=1.0):
    c_idx = st["next_col"] % 3 if col is None else col
    st["next_col"] += 1
    st["hoops"] = st["hoops"][-(MAX_HOOPS - 1):] + [[-0.96, speed, c_idx, 0.0, strength]]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear = s.ear
    beats = f.dt / s.span
    way = 0.0 if f.freeze else (-1.0 if f.reverse else 1.0)
    if f.discontinuity:
        st["hoops"] = [
            [-0.60, 0.055, 0, 0.0, 0.85],
            [-0.08, 0.048, 1, 2.0, 0.72],
            [0.42, 0.044, 2, 4.0, 0.60],
        ]
        st.update(
            clock=0.0, bass=0.0, kick=9.0, snare=9.0, swell=9.0, choir_amt=0.0,
            drop_num=0, melody_flare=0.0, spawn_wait=0.0, sing_cd=0.0, beat_n=0,
        )

    alive = min(1.0, 0.22 + 2.6 * f.energy)
    echo_k = f.knob["echo"]
    choir_k = f.knob["choir"]
    hoop_cols = (c["pewter"], c["lilac"], c["rose"])

    st["clock"] += beats * way
    st["spawn_wait"] += beats
    st["sing_cd"] = max(0.0, st["sing_cd"] - f.dt)

    if f.pad["sing"].pressed and st["sing_cd"] <= 0.0:
        spawn_hoop(st, col=2, speed=0.085, strength=1.2)
        st["melody_flare"] = 1.0
        st["sing_cd"] = 0.45

    if s.drop:
        st["swell"] = 0.0
        st["choir_amt"] = 1.0
        st["beat_n"] = 0
        dn = s.drops
        if f.track and f.track.phrase and getattr(f.track, "phrases", None):
            el = f.track.elapsed or 0.0
            dn = max(dn, sum(
                ph.kind == "chorus" and (not i or f.track.phrases[i - 1].kind != "chorus")
                for i, ph in enumerate(f.track.phrases) if ph.time <= el + 0.5
            ))
        st["drop_num"] = dn
        st["hoops"] = [[-0.92 + 0.23 * k, 0.075, k % 3, 0.0, 1.0] for k in range(MAX_HOOPS)]

    if ear.beat:
        st["beat_n"] += 1
    st["kick"] = 0.0 if (ear.kick or s.drop) else min(9.0, st["kick"] + beats)
    if ear.snap:
        st["snare"] = 0.0
        st["snare_flip"] = -st["snare_flip"]
    else:
        st["snare"] = min(9.0, st["snare"] + beats)
    st["swell"] = min(9.0, st["swell"] + beats)

    if h.note:
        st["melody_flare"] = 1.0
        st["melody_y"] = -0.65 + 1.35 * h.pitch
        if st["spawn_wait"] > 2.2:
            spawn_hoop(st, speed=0.052 + 0.025 * h.pitch, strength=1.0)
            st["spawn_wait"] = 0.0
    elif st["spawn_wait"] > (5.0 if s.drive > 0.35 else 8.5) and alive > 0.25:
        spawn_hoop(st, speed=0.050, strength=0.88)
        st["spawn_wait"] = 0.0
    st["melody_flare"] *= np.exp(-beats / 0.85)

    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-f.dt / (0.06 if ear.rumble > st["bass"] else 0.18)))
    bass = st["bass"]
    raging = (s.storm > 0.45 and s.drops > 0) or f.pad["chord"].held
    want_choir = 1.0 if raging else 0.0
    st["choir_amt"] += (want_choir - st["choir_amt"]) * (1.0 - np.exp(-beats / (0.30 if want_choir > st["choir_amt"] else 2.5)))
    choir = st["choir_amt"]
    solo = 1.0 - choir

    pre_drop = (s.togo < 8.0) and (not raging) and (s.since > 4.0)
    squeeze = float(np.clip((s.togo - 0.5) / 7.5, 0.20, 1.0)) if pre_drop else 1.0

    x, y, z = st["x"], st["y"], st["z"]
    depth = st["depth"]
    yg = st["y_grid"]
    lut = st["lut"]
    lut.fill(0.0)

    second = st["drop_num"] >= 2
    act = (s.scene + (2 if second else 0)) % 4
    # Smooth kick & snare envelopes so liquid DnB grooves gracefully without >3/s flashing
    kick_env = float(np.exp(-st["kick"] / 0.72)) if st["kick"] < 2.6 else 0.0
    snare_env = float(np.exp(-st["snare"] / 0.62)) if st["snare"] < 2.2 else 0.0

    # --- 1. THE WARTIME IRON TANK: deep cold iron ribs vibrating on sub-bass ---
    if bass > 0.12 or (s.drive > 0.3 and kick_env > 0.1):
        ps = st["posts"]
        rib = np.clip(0.5 + 0.5 * np.cos(8.5 * y[ps]), 0.0, 1.0)
        iron_pwr = (0.16 + 0.30 * bass + 0.15 * kick_env * s.drive) * (0.45 + 0.55 * choir) * alive * depth[ps] * (squeeze if solo > 0.5 else 1.0)
        add(rgb, c["iron"], rib * iron_pwr, ps)

    # --- 2. SOLO / PRE-DROP: LINGERING HORIZONTAL ECHO HOOPS (computed in 256-bin LUT!) ---
    max_age = 36.0 * echo_k
    for hp in st["hoops"]:
        hp[3] += beats
        climb = hp[1] * (0.65 + 0.75 * s.drive) * (1.0 - 0.32 * max(0.0, hp[0]))
        hp[0] += way * beats * climb
        if hp[0] > 1.06:
            hp[0] = -0.96
            hp[4] *= 0.85
        elif hp[0] < -1.06:
            hp[0] = 0.96
    st["hoops"] = [hp for hp in st["hoops"] if hp[3] < max_age and hp[4] > 0.15]
    if not st["hoops"]:
        spawn_hoop(st, col=0, speed=0.052, strength=0.85)

    if solo > 0.02:
        ring_w = (0.048 + 0.014 * bass) * (0.75 + 0.25 * echo_k) * (0.65 + 0.35 * squeeze)
        solo_scale = solo * alive * (0.55 + 0.45 * squeeze) * (0.76 + 0.26 * bass)
        for hy, _spd, c_idx, age, strength in st["hoops"]:
            eff_y = hy * (0.55 + 0.45 * squeeze) if pre_drop else hy
            fade = float(np.clip((max_age - age) / 6.0, 0.0, 1.0)) * strength * solo_scale
            band = np.clip(1.0 - np.abs(yg - eff_y) / ring_w, 0.0, 1.0) * fade
            lut += band[:, None] * hoop_cols[c_idx]

        # Active pre-drop builds: drums ripple front floor & top rails cleanly
        if s.drive > 0.42 and not pre_drop:
            if kick_env > 0.08:
                lf = st["low_front"]
                wave = np.clip(1.0 - np.abs(np.abs(x[lf]) - (1.0 - kick_env) * 0.95) / 0.28, 0.0, 1.0)
                add(rgb, c["pewter"], wave * kick_env * s.drive * solo * alive * 0.78, lf)
            if snare_env > 0.06:
                tf = st["top_front"]
                sh = np.clip(1.0 - np.abs(x[tf] - st["snare_flip"] * 0.35) / 0.55, 0.0, 1.0)
                add(rgb, c["lilac"], sh * snare_env * s.drive * solo * alive * 0.78, tf)

    # --- 3. THE CHOIR (Drop / Storm): HARMONIC STACKED HOOPS RISING TOGETHER ---
    if choir > 0.02:
        phase = st["clock"] * (0.34 if second else 0.24)
        thick = (0.072 + 0.028 * bass + 0.012 * kick_env) * (0.75 + 0.25 * echo_k)
        c_scale = choir * alive * (0.78 + 0.22 * choir_k)

        if act == 0:
            # Rising Choir (Drop 1 signature): 6 crisp harmonic bands (pewter, lilac, rose) lifting cleanly up all walls!
            for k in range(6):
                hy = ((k / 6.0 + phase) % 1.0) * 2.16 - 1.08
                band = np.clip(1.0 - np.abs(yg - hy) / thick, 0.0, 1.0) * c_scale * (0.88 + 0.18 * kick_env)
                lut += band[:, None] * hoop_cols[k % 3]
                if k % 3 == 2:
                    core = np.clip(1.0 - np.abs(yg - hy) / (thick * 0.35), 0.0, 1.0) * (0.42 * c_scale)
                    lut += core[:, None] * c["choir"]
        elif act == 1:
            # Standing Waves: tilted harmonic choir planes rocking smoothly in antiphase (1-pass vectorized!)
            tilt = 0.36 * float(np.sin(st["clock"] * np.pi / 4.0))
            u1 = ((y - tilt * x + 1.08) * 2.315 - phase * 4.2) % 1.0
            u2 = ((y + tilt * x + 1.08) * 2.315 - phase * 4.2 + 0.5) % 1.0
            b1 = np.clip(1.0 - np.abs(u1 - 0.5) / 0.22, 0.0, 1.0) * c_scale * (0.86 + 0.22 * bass) * st["front_w"]
            b2 = np.clip(1.0 - np.abs(u2 - 0.5) / 0.22, 0.0, 1.0) * c_scale * (0.86 + 0.22 * bass) * st["front_w"]
            add(rgb, c["lilac"], b1)
            add(rgb, c["pewter"] * 0.45 + c["rose"] * 0.65, b2)
        elif act == 2:
            # Cathedral Echo (Drop 2 signature!): rising lilac hoops intersect falling rose hoops -> pearl-white harmony!
            up_m = np.zeros(BINS, np.float32)
            dn_m = np.zeros(BINS, np.float32)
            for k in range(4):
                hy_up = ((k * 0.25 + phase) % 1.0) * 2.16 - 1.08
                hy_dn = 1.08 - ((k * 0.25 + phase * 0.85) % 1.0) * 2.16
                up_m = np.maximum(up_m, np.clip(1.0 - np.abs(yg - hy_up) / (thick * 1.05), 0.0, 1.0))
                dn_m = np.maximum(dn_m, np.clip(1.0 - np.abs(yg - hy_dn) / (thick * 1.05), 0.0, 1.0))
            cross = up_m * dn_m
            lut += (up_m * (1.0 - 0.5 * cross) * c_scale * (0.85 + 0.22 * bass))[:, None] * c["lilac"]
            lut += (dn_m * (1.0 - 0.5 * cross) * c_scale * (0.92 + 0.22 * kick_env))[:, None] * c["rose"]
            lut += (cross * 1.25 * c_scale)[:, None] * c["choir"]
        else:
            # Harmonic Overtones: symmetric chord bands expanding outward from mid-height toward roof & floor
            for k in range(3):
                off = ((k / 3.0 + phase * 1.1) % 1.0) * 1.08
                band = np.clip(1.0 - np.abs(np.abs(yg) - off) / (thick * 1.05), 0.0, 1.0) * c_scale * (0.88 + 0.20 * kick_env)
                lut += band[:, None] * hoop_cols[k % 3]

        # Snare roof echo: pearl-white acoustic shimmer rippling across top-front rail & upper front posts
        if snare_env > 0.06:
            tf = st["top_front"]
            ripple = np.clip(1.0 - np.abs(np.abs(x[tf]) - (1.0 - snare_env) * 1.05) / 0.42, 0.0, 1.0)
            add(rgb, c["choir"], ripple * snare_env * 0.92 * choir * alive, tf)
            fp = st["front_posts"]
            echo_dn = np.clip(1.0 - np.abs(y[fp] - (1.0 - (1.0 - snare_env) * 0.95)) / 0.26, 0.0, 1.0)
            add(rgb, c["pewter"], echo_dn * snare_env * 0.70 * choir * alive, fp)

        # Kick floor pulse: expands outward from the singer along the front floor rail
        if kick_env > 0.08:
            lf = st["low_front"]
            k_ring = np.clip(1.0 - np.abs(np.abs(x[lf]) - (1.0 - kick_env) * 1.05) / 0.34, 0.0, 1.0)
            add(rgb, c["dove"], k_ring * kick_env * 0.85 * choir * alive, lf)

    # --- 4. DROP CHORD SWELL WAVE (drawn right into the 256-bin LUT!) ---
    if st["swell"] < 2.2:
        front_y = -1.05 + 1.15 * st["swell"]
        fade = float(np.clip(1.0 - st["swell"] / 2.2, 0.0, 1.0)) * alive
        lut += (np.clip(1.0 - np.abs(yg - front_y) / 0.24, 0.0, 1.0) * (0.95 * fade))[:, None] * c["choir"]
        lut += (np.clip(1.0 - np.abs(yg - (front_y - 0.24)) / 0.24, 0.0, 1.0) * (0.80 * fade))[:, None] * c["rose"]

    # Paint all horizontal hoops & drop swell in ONE vectorized gather!
    w_wall = st["front_w"] if choir > 0.5 else depth
    rgb += lut[st["y_bin"]] * w_wall[:, None]

    # Fade background before a drop (lone singer & melodic crest stay visible last)
    rgb *= s.light * (1.0 - 0.24 * h.shine * (0.25 if raging else 0.55))

    # --- 5. THE HERO: THE LONE SINGER ON THE FRONT FLOOR EDGE + MELODIC CREST ---
    s_rad = (0.24 + 0.16 * st["melody_flare"] + 0.12 * h.level) * f.size
    sn, sd = st["singer_near"], st["singer_d"]
    singer = np.clip(1.0 - sd / s_rad, 0.0, 1.0)
    core = np.clip(1.0 - sd / (s_rad * 0.45), 0.0, 1.0)
    s_pwr = (0.72 + 0.42 * st["melody_flare"] + 0.28 * h.level) * alive * s.hero_light
    add(rgb, c["dove"], singer * s_pwr, sn)
    add(rgb, c["choir"], core * (0.35 + 0.55 * st["melody_flare"]) * s_pwr, sn)

    # Every clear lead/vocal note illuminates a crisp rose-pearl pitch hoop across the front posts!
    if st["melody_flare"] > 0.08 or h.level > 0.38:
        fp = st["front_posts"]
        m_band = np.clip(1.0 - np.abs(y[fp] - st["melody_y"]) / (0.14 + 0.08 * st["melody_flare"]), 0.0, 1.0)
        m_pwr = max(st["melody_flare"], h.level * 0.65) * alive * s.hero_light
        add(rgb, c["rose"], m_band * m_pwr * 0.90, fp)
        add(rgb, c["choir"], np.clip(1.0 - np.abs(y[fp] - st["melody_y"]) / 0.06, 0.0, 1.0) * st["melody_flare"] * alive * s.hero_light, fp)

    f.light("sing", c["rose"], 0.25 + 0.75 * st["melody_flare"])
    f.light("chord", c["lilac"], 0.25 + 0.75 * choir)
