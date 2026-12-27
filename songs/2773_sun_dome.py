"""An orbital colony's louvered sun-dome opening for the first dawn on a new planet.

In the intro, ribbed cobalt titanium shutters seal the front face while warm solar amber presses
behind the slats on every bass swell and a crisp white-gold horizon beacon slices across the
front arch on each lead note. In the breakdown and build, the louvers pull tight toward a single
bright zenith seam on the top front arch. At the drop the dome iris cranks wide open from the
front centre, unleashing rotating solar-gold and electric-cyan meridian shells, kick-driven
atmospheric rings and snare-cracked skylight shafts. On the second drop twin counter-rotating
orbital biosphere rings unfurl across the cube, blazing white-gold where they intersect.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin

API = 1
SONG = {"title": "Brave New World", "artist": "Futurebound vs. Metrik", "bpm": 174.0, "seconds": 288}
SWATCHES = {
    "hull": "#1644cc",
    "cyan": "#00e5ff",
    "solar": "#ff9e14",
    "zenith": "#fff4d2",
}
KNOBS = {
    "aperture": Knob(1.0, 0.35, 1.5),
    "orbit": Knob(1.0, 0.25, 2.0),
}
PADS = {
    "unlatch": Pad("fire", "solar"),
    "eclipse": Pad("hold", "hull"),
}


def paint(rgb, tone, much, where=None):
    """Add weighted colour only where brightness is non-trivial."""
    lit = np.flatnonzero(much > 0.01)
    if lit.size:
        idx = lit if where is None else where[lit]
        a = much[lit].astype(np.float32)
        for k in range(3):
            rgb[idx, k] += a * tone[k]


def normal_y(yaw, pitch, roll):
    """Unit y-axis of turned(yaw, pitch, roll) so p @ n equals turned(p)[:, 1] at 4x speed."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([
        -sr * cy + cr * sp * sy,
        cr * cp,
        sr * sy + cr * sp * cy,
    ], dtype=np.float32)


def setup(cube):
    at = Place(cube)
    p = cube.xyz.astype(np.float32)
    x, y, z = at.x.astype(np.float32), at.y.astype(np.float32), at.z.astype(np.float32)
    # Distance from front-face centre for the dome iris opening
    iris_r = np.sqrt((p[:, 0] ** 2) + ((p[:, 1] - 0.15) ** 2) + ((p[:, 2] - 1.30) ** 2)).astype(np.float32)
    # Twin iris origins at top-front and bottom-front centres for Drop 2+
    iris_twin = np.minimum(
        np.sqrt((p[:, 0] ** 2) + ((p[:, 1] - 1.15) ** 2) + ((p[:, 2] - 1.30) ** 2)),
        np.sqrt((p[:, 0] ** 2) + ((p[:, 1] + 1.15) ** 2) + ((p[:, 2] - 1.30) ** 2)),
    ).astype(np.float32)
    crowd = np.where(z > 0.35, 1.0, np.where(z > -0.35, 0.56, 0.34)).astype(np.float32)
    return {
        "hero": Hero("lead", 300, 1100),
        "score": Score(),
        "p": p,
        "x": x,
        "y": y,
        "z": z,
        "front": z > 0.30,
        "top_front": (y > 0.82) & (z > 0.30),
        "side_frame": (z > -0.30),
        "crowd": crowd,
        "iris_r": iris_r,
        "iris_twin": iris_twin,
        "clock": 0.0,
        "orbit": 0.0,
        "kick_age": 9.0,
        "snap_age": 9.0,
        "bass": 0.0,
        "iris": 99.0,
        "skylight": 0.0,
        "skylight_side": 1.0,
        "beacons": [],  # [age, pitch]
        "note_gap": 9.0,
        "snap_flip": 1.0,
        "count": 0,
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
            clock=0.0, orbit=0.0, kick_age=9.0, snap_age=9.0, bass=0.0,
            iris=99.0, skylight=0.0, note_gap=9.0, count=0,
        )
        st["beacons"].clear()

    alive = min(1.0, 3.2 * f.energy)
    ap = float(f.knob["aperture"])
    orb_k = float(f.knob["orbit"])
    ecl = 1.0 if f.pad["eclipse"].held else 0.0

    st["clock"] += beats * way
    if ear.beat:
        st["count"] += 1
    st["kick_age"] = 0.0 if (ear.kick or s.drop) else st["kick_age"] + beats
    if ear.snap:
        st["snap_age"] = 0.0
        st["snap_flip"] *= -1.0
    else:
        st["snap_age"] += beats
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - np.exp(-dt / (0.03 if ear.rumble > st["bass"] else 0.14)))
    st["note_gap"] += beats

    if f.pad["unlatch"].pressed:
        st["skylight"] = 1.0
        st["skylight_side"] *= -1.0
    st["skylight"] *= np.exp(-beats / 1.8)

    if s.drop:
        st["iris"] = 0.0
    st["iris"] += beats

    raging = s.storm > 0.45 and s.drops > 0
    second = s.drops >= 2
    building = (not raging) and (s.togo < 16 or (s.calm > 4 and s.drops > 0))
    tighten = float(np.clip((10.0 - s.togo) / 8.0, 0.0, 1.0)) if s.togo < 12 else 0.0
    st["orbit"] += beats * way * orb_k * (0.22 + 0.52 * s.drive + 0.44 * float(raging) + 0.35 * st["bass"])

    p, x, y, z = st["p"], st["x"], st["y"], st["z"]
    crowd, front, top_front = st["crowd"], st["front"], st["top_front"]
    hull, cyan, solar, zenith = c["hull"], c["cyan"], c["solar"], c["zenith"]
    act = (s.scene + max(0, s.drops - 1)) % 4
    bar_flip = 1.0 if (st["count"] // 8) % 2 == 0 else -1.0

    # --- 1. SEALED / LOUVERED DOME (Intro, Verses, Breakdowns, Builds) -------------------------
    if not raging or st["iris"] < 2.2:
        sealed_w = 1.0 if not raging else float(np.clip(1.0 - st["iris"] / 1.9, 0.0, 1.0))
        slat_freq = 3.4
        slat_phase = (y * slat_freq + 0.14 * st["clock"] * (1.0 - 0.65 * tighten)) % 1.0
        slat_width = (0.25 - 0.13 * tighten) * ap * (1.0 - 0.3 * ecl)
        louvers = ((slat_phase < slat_width) & st["side_frame"]).astype(np.float32)
        build_dim = 1.0 - 0.58 * tighten
        base_pwr = (0.42 + 0.42 * s.drive) * alive * sealed_w * build_dim
        paint(rgb, hull, louvers * crowd * base_pwr)

        # Warm solar dawn pressing from behind the front slats as bass rumbles
        if s.drive > 0.12 and not building:
            gap_glow = ((slat_phase >= slat_width) & (slat_phase < slat_width + 0.14) & front).astype(np.float32)
            paint(rgb, solar, gap_glow * (0.25 + 0.78 * st["bass"]) * s.drive * alive * sealed_w)

        # Breakdown / build arch: two luminous jaws on the top front rail closing to a tight zenith seam
        if building or s.calm > 3.0 or tighten > 0.05:
            span_x = (0.85 - 0.65 * tighten) * ap
            scan = 0.42 * np.sin(st["clock"] * 0.45) * (1.0 - tighten)
            jaw = np.clip(1.0 - np.abs(x - scan) / max(0.10, span_x), 0.0, 1.0) * top_front
            # Also a crisp thin horizon mark on both front posts converging toward the top arch
            post_y = 0.10 + 0.72 * tighten
            post_mark = np.clip(1.0 - np.abs(y - post_y) / (0.14 - 0.07 * tighten), 0.0, 1.0) * front
            seam_p = (0.58 + 0.35 * ear.thump) * alive * sealed_w * (0.72 - 0.35 * tighten)
            paint(rgb, cyan, jaw * seam_p * 0.85)
            paint(rgb, zenith, (jaw * (jaw > 0.65) + post_mark * 0.85) * seam_p)

        # High-drive pre-drop action: kick shoots a bold cyan ring up the front posts,
        # snare snaps twin solar corner clamps on alternating sides
        if s.drive > 0.25 and st["kick_age"] < 0.95:
            ring_y = -1.05 + 2.25 * min(1.0, st["kick_age"] / 0.80)
            ring = np.clip(1.0 - np.abs(y - ring_y) / (0.15 * ap), 0.0, 1.0) * st["side_frame"]
            k_fade = np.clip(1.0 - st["kick_age"] / 0.95, 0.0, 1.0)
            paint(rgb, cyan, ring * crowd * k_fade * s.drive * alive * sealed_w * build_dim * 1.15)
        if s.drive > 0.25 and st["snap_age"] < 0.65:
            side_m = (x * st["snap_flip"] > 0.35) & front & (np.abs(y) > 0.55)
            s_fade = np.clip(1.0 - st["snap_age"] / 0.65, 0.0, 1.0)
            paint(rgb, solar, side_m * s_fade * s.drive * alive * sealed_w * build_dim * 1.10)

    # --- 2. THE OPEN SUN-DOME (Drop & Raging Chorus) -------------------------------------------
    if raging:
        orb = st["orbit"]
        if st["iris"] < 2.4:
            reach = 0.08 + 1.65 * st["iris"]
            d_iris = st["iris_twin"] if second else st["iris_r"]
            revealed = inside(d_iris - reach, 0.07)
            rim = skin(d_iris - reach, 0.13)
        else:
            revealed = np.ones(len(p), np.float32)
            rim = None

        dome_pwr = (0.82 + 0.36 * ear.thump + 0.22 * st["bass"]) * alive * (1.0 - 0.38 * ecl)

        if act == 0:
            # First Dawn Meridians: two sharp rotating meridian shells with crisp dark space between
            d1 = p @ normal_y(orb * 0.68, 0.55 + 0.25 * np.sin(orb * 0.4), 0.25)
            d2 = p @ normal_y(-orb * 0.52 + 1.2, 1.05, -0.35)
            m1 = inside(np.abs(d1) - (0.20 + 0.11 * st["bass"]) * ap, 0.035)
            m2 = inside(np.abs(d2) - (0.16 + 0.08 * ear.thump) * ap, 0.035)
            cross = m1 * m2
            paint(rgb, solar, m1 * (1.0 - cross) * crowd * revealed * dome_pwr * 1.15)
            paint(rgb, cyan, m2 * (1.0 - cross) * crowd * revealed * dome_pwr * 0.98)
            paint(rgb, zenith, cross * revealed * alive * 1.30)
            paint(rgb, hull, top_front * (np.abs(x) > 0.55) * revealed * 0.45 * alive)

        elif act == 1:
            # Biosphere Rings: two perpendicular orbital bands slicing the wireframe + bright crossings
            tilt = 0.72 + 0.35 * np.sin(orb * 0.55)
            d1 = p @ normal_y(orb * 0.78 * bar_flip, tilt, 0.2)
            d2 = p @ normal_y(-orb * 0.78 * bar_flip + np.pi / 2, tilt + 0.6, -0.2)
            r1 = skin(np.abs(d1) - 0.62, (0.13 + 0.07 * st["bass"]) * ap)
            r2 = skin(np.abs(d2) - 0.56, (0.11 + 0.06 * ear.thump) * ap)
            cross = np.minimum(r1, r2)
            paint(rgb, cyan, r1 * (1.0 - 0.65 * cross) * crowd * revealed * dome_pwr * 1.08)
            paint(rgb, solar, r2 * (1.0 - 0.65 * cross) * crowd * revealed * dome_pwr * 1.10)
            paint(rgb, zenith, cross * revealed * alive * 1.30)

        elif act == 2:
            # Terraforming Louvers: crisp diagonal skylight vanes opening in rhythmic waves
            diag = (x * bar_flip + 0.78 * y) * 1.75 - orb * 0.98
            vane = np.clip((0.27 * ap - np.abs(diag - np.rint(diag))) * 16.0, 0.0, 1.0)
            alt = (np.floor(diag + 0.5).astype(int) % 2) == 0
            paint(rgb, solar, vane * alt * crowd * revealed * dome_pwr * 1.12)
            paint(rgb, cyan, vane * (~alt) * crowd * revealed * dome_pwr * 1.00)
            paint(rgb, hull, (np.abs(x) > 0.90) * (np.abs(y) < 0.42) * front * revealed * 0.48 * alive)

        else:
            # Twin Orbital Horizons: rocking solar sky & cyan sea separated by a wide black equator
            d_eq = p @ normal_y(0.25 * np.sin(orb * 0.3), 0.40 * np.sin(orb * 0.65), 0.34 * np.cos(orb * 0.48))
            band = 0.36 + 0.14 * (1.0 - st["bass"])
            upper = inside(band - d_eq, 0.04) * inside(d_eq - (0.92 + 0.18 * ap), 0.04)
            lower = inside(band + d_eq, 0.04) * inside(-d_eq - (0.92 + 0.18 * ap), 0.04)
            paint(rgb, solar, upper * crowd * revealed * dome_pwr * 1.12)
            paint(rgb, cyan, lower * crowd * revealed * dome_pwr * 1.05)
            d_sp = p @ normal_y(orb * 1.1 * bar_flip, 0.2, np.pi / 2)
            spoke = skin(d_sp, 0.11 * ap)
            paint(rgb, zenith, spoke * front * revealed * dome_pwr * 0.95)

        # --- Big kick & snare events in the raging drop (skip kick ring during drop iris beat) ---
        if st["iris"] > 1.2 and st["kick_age"] < 1.0:
            k_rad = 0.25 + 2.35 * st["kick_age"]
            k_ring = skin(st["iris_r"] - k_rad, 0.13 * ap)
            k_fade = np.clip(1.0 - st["kick_age"] / 1.0, 0.0, 1.0)
            paint(rgb, zenith, k_ring * front * k_fade * revealed * alive * 0.88)
            paint(rgb, solar, k_ring * (~front) * k_fade * revealed * alive * 0.42)

        if st["snap_age"] < 0.62:
            s_fade = np.clip(1.0 - st["snap_age"] / 0.62, 0.0, 1.0)
            post_side = (x * st["snap_flip"] > 0.70) & front
            paint(rgb, cyan, post_side * s_fade * revealed * alive * 1.15)
            paint(rgb, zenith, post_side * (np.abs(y) > 0.62) * s_fade * revealed * alive * 0.80)

        if rim is not None:
            iris_fade = float(np.clip(1.0 - st["iris"] / 2.2, 0.0, 1.0))
            paint(rgb, solar, rim * iris_fade * alive * 1.15)
            paint(rgb, zenith, (rim ** 2) * iris_fade * alive * 0.95)

    # --- Unlatch pad: hydraulic skylight rib cracking open across the front --------------------
    if st["skylight"] > 0.03:
        sk = st["skylight"]
        beam = skin((x * st["skylight_side"] - 0.55 * y) - (0.8 - 1.6 * (1.0 - sk)), 0.16) * front
        paint(rgb, solar, beam * sk * alive * 1.25)
        paint(rgb, zenith, beam * (sk ** 2) * alive * 0.90)

    rgb *= (1.0 - 0.30 * h.shine * (0.5 if raging else 1.0)) * s.light

    # --- 3. HERO: THE HORIZON BEACON (every lead note carves a crisp front latitude arc) --------
    if h.note and st["note_gap"] > 0.22:
        st["note_gap"] = 0.0
        st["beacons"] = st["beacons"][-3:] + [[0.0, float(h.pitch)]]
    for b in st["beacons"]:
        b[0] += beats
        age, pitch = b
        fade = float(np.exp(-age / (0.80 if raging else 0.62)))
        if fade < 0.05:
            continue
        lat_y = -0.68 + 1.38 * pitch
        sweep = min(1.0, age * 3.8)
        in_y = np.clip(1.0 - np.abs(y - lat_y) / (0.12 * ap), 0.0, 1.0)
        in_x = np.clip(1.0 - np.abs(np.abs(x) - 0.15 - 0.85 * sweep) / 0.38, 0.0, 1.0)
        arc = in_y * front * (0.40 + 0.60 * in_x)
        lvl = fade * max(0.55, h.level) * alive * s.hero_light
        k = np.flatnonzero(arc > 0.06)
        if k.size:
            w = (arc[k] * lvl).astype(np.float32)[:, None]
            rgb[k] = rgb[k] * (1.0 - 0.65 * np.minimum(1.0, w)) + (zenith * 0.85 + cyan * 0.25) * w * 1.15
    st["beacons"] = [b for b in st["beacons"] if b[0] < 2.0]

    if h.on and h.level > 0.40:
        lat_y = -0.68 + 1.38 * float(h.pitch)
        hold_band = np.clip(1.0 - np.abs(y - lat_y) / 0.08, 0.0, 1.0) * front
        paint(rgb, zenith, hold_band * h.level * 0.48 * alive * s.hero_light)
