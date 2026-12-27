"""A bombardier beetle with a short temper: a glossy navy lozenge with an orange waist strolls the
edges, swivels its back end at whatever the snare did, and fizzes. The drop is its gun, boiling
yellow spurts in a stutter of dozens a second, aimed corner to corner on each shout, with rusty
smoke hanging wherever it has fired."""
import math
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {
    "title": "Ragga Bomb (with Ragga Twins) - Teddykillerz Remix",
    "artist": "Skrillex, Ragga Twins, Teddy Killerz",
    "bpm": 174.0,
    "seconds": 237,
}
SWATCHES = {
    "navy": "#1c4ec4",
    "waist": "#ff7a18",
    "acid": "#ffe826",
    "rust": "#a83e1c",
}


def paint(rgb, tone, much, where=None):
    if np.ndim(much) == 0:
        if much > 0.004:
            idx = slice(None) if where is None else where
            for k in range(3):
                rgb[idx, k] += tone[k] * float(much)
        return
    lit = np.flatnonzero(much > 0.004)
    if lit.size:
        m = much[lit].astype(np.float32)
        idx = lit if where is None else where[lit]
        for k in range(3):
            rgb[idx, k] += tone[k] * m


def _sq_pos(u):
    u = u % 1.0
    s = u * 4.0
    if s < 1.0:
        return (-0.90 + 1.80 * s, 0.90)
    if s < 2.0:
        return (0.90, 0.90 - 1.80 * (s - 1.0))
    if s < 3.0:
        return (0.90 - 1.80 * (s - 2.0), -0.90)
    return (-0.90, -0.90 + 1.80 * (s - 3.0))


def setup(cube):
    at = Place(cube)
    p = (cube.xyz / 1.3).astype(np.float32)
    px = np.ascontiguousarray(p[:, 0])
    py = np.ascontiguousarray(p[:, 1])
    pz = np.ascontiguousarray(p[:, 2])

    front = pz > 0.62
    roof = py > 0.84
    floor = py < -0.84

    front_all = np.flatnonzero(front)
    front_corners = np.flatnonzero(at.corner & front)
    # 4 front edges (0: top, 1: right, 2: bottom, 3: left) for corner-to-corner gun spurts + hanging rust smoke!
    edges = (
        np.flatnonzero(front & roof),
        np.flatnonzero(at.post & front & (px > 0)),
        np.flatnonzero(front & floor),
        np.flatnonzero(at.post & front & (px < 0)),
    )
    edge_coords = (
        np.ascontiguousarray(((px[edges[0]] + 1.0) * 0.5).astype(np.float32)),
        np.ascontiguousarray(((1.0 - py[edges[1]]) * 0.5).astype(np.float32)),
        np.ascontiguousarray(((1.0 - px[edges[2]]) * 0.5).astype(np.float32)),
        np.ascontiguousarray(((py[edges[3]] + 1.0) * 0.5).astype(np.float32)),
    )
    edge_grain = tuple(np.ascontiguousarray(at.grain[e].astype(np.float32)) for e in edges)
    side_smoke = np.flatnonzero(at.post & (pz <= 0.62) & (pz > -0.30))

    fx = np.ascontiguousarray(px[front_all])
    fy = np.ascontiguousarray(py[front_all])
    f_grain = np.ascontiguousarray(at.grain[front_all].astype(np.float32))

    return {
        "hero": Hero("lead", 398, 936),
        "score": Score(),
        "front_all": front_all,
        "front_corners": front_corners,
        "edges": edges,
        "edge_coords": edge_coords,
        "edge_grain": edge_grain,
        "side_smoke": side_smoke,
        "fx": fx,
        "fy": fy,
        "f_grain": f_grain,
        "orbit": 0.0,
        "phase": 0.0,
        "aim": 0,
        "smoke": [0.0, 0.0, 0.0, 0.0],
        "fizz_t": 9.0,
        "kick_t": 9.0,
        "snare_t": 9.0,
        "bass": 0.0,
    }


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span

    if f.discontinuity:
        st["orbit"] = st["phase"] = st["bass"] = 0.0
        st["fizz_t"] = st["kick_t"] = st["snare_t"] = 9.0
        st["smoke"] = [0.0, 0.0, 0.0, 0.0]

    alive = min(1.0, 3.0 * f.energy)
    vis = max(alive, 0.22)
    storm = s.storm
    drive = s.drive

    st["phase"] += beats
    st["orbit"] = (st["orbit"] + beats * (0.048 + 0.025 * drive)) % 1.0
    st["bass"] += (ear.rumble - st["bass"]) * (1.0 - math.exp(-dt / (0.035 if ear.rumble > st["bass"] else 0.13)))
    bass = st["bass"]

    gun = float(np.clip((storm - 0.45) / 0.28, 0.0, 1.0))
    calm = 1.0 - gun
    pre_drop = s.togo < 8.0 and s.since > 8.0
    narrow = float(np.clip((s.togo - 1.0) / 7.0, 0.26, 1.0)) if pre_drop else 1.0

    st["kick_t"] = 0.0 if ear.kick else st["kick_t"] + beats
    if ear.snap:
        st["snare_t"] = 0.0
        st["fizz_t"] = 0.0
        st["aim"] = (st["aim"] + 1) % 4
        if gun > 0.3:
            st["smoke"][st["aim"]] = 1.0
    else:
        st["snare_t"] += beats
        st["fizz_t"] += dt

    # Also swivel aim on strong Ragga Twins shouts (every 2 beats in the drop)
    if gun > 0.35 and ear.beat and int(st["phase"]) % 2 == 0:
        st["aim"] = (st["aim"] + 1) % 4
        st["smoke"][st["aim"]] = max(st["smoke"][st["aim"]], 0.90)

    # Decay hanging rusty smoke slowly on each edge
    decay = math.exp(-dt / 1.9)
    for k in range(4):
        st["smoke"][k] *= decay

    fx = st["fx"]
    fy = st["fy"]

    # --- 1. QUIET / VERSES: GLOSSY NAVY LOZENGE WITH ORANGE WAIST STROLLING & FIZZING ----------
    if calm > 0.03:
        u_b = st["orbit"]
        bx, by = _sq_pos(u_b)
        tx, ty = _sq_pos((u_b - 0.07) % 1.0)
        d_body = np.sqrt((fx - np.float32(bx)) ** 2 + (fy - np.float32(by)) ** 2)
        d_tail = np.sqrt((fx - np.float32(tx)) ** 2 + (fy - np.float32(ty)) ** 2)

        # Glossy navy carapace lozenge + crisp bright orange waist right through its middle!
        lozenge = np.clip(1.0 - d_body / np.float32(0.46), 0.0, 1.0)
        waist = np.clip(1.0 - d_body / np.float32(0.18), 0.0, 1.0)
        sc = vis * calm * narrow

        # Subtle glossy navy ambient edge shimmer so the beetle patrols a visible dark frame (~22% lit)
        paint(rgb, c["navy"], (0.20 + 0.14 * bass) * sc, st["edges"][2])
        paint(rgb, c["navy"], (0.16 + 0.12 * drive) * sc, st["edges"][0])
        paint(rgb, c["navy"], lozenge * np.float32(1.12 * sc), st["front_all"])
        paint(rgb, c["waist"], waist * np.float32(1.20 * sc), st["front_all"])

        # Snare fizz off the beetle's back end!
        if st["fizz_t"] < 0.45:
            f_env = math.exp(-st["fizz_t"] / 0.18)
            fizz = np.clip(1.0 - d_tail / np.float32(0.38), 0.0, 1.0) * (st["f_grain"] > 0.35).astype(np.float32)
            paint(rgb, c["acid"], fizz * np.float32(1.18 * f_env * sc), st["front_all"])
            paint(rgb, c["rust"], np.clip(1.0 - d_tail / np.float32(0.55), 0.0, 1.0) * np.float32(0.65 * f_env * sc), st["front_all"])

    # --- 2. THE DROP: BOILING YELLOW SPURTS CORNER-TO-CORNER + HANGING RUSTY SMOKE! ------------
    if gun > 0.03:
        aim = st["aim"]
        # Boiling yellow chemical spurt streaming rapidly along the aimed edge (stuttering granular droplets!)
        ec = st["edge_coords"][aim]
        eg = st["edge_grain"][aim]
        boil = np.clip(
            np.sin(ec * np.float32(28.0) - np.float32(st["phase"] * 18.0)) * np.float32(0.75) + np.float32(0.45),
            0.0, 1.0,
        ) * (np.float32(0.45) + np.float32(0.55) * (eg > 0.35).astype(np.float32))
        g_pow = (0.95 + 0.35 * drive + 0.25 * h.level) * gun * vis
        paint(rgb, c["acid"], boil * np.float32(1.15 * g_pow), st["edges"][aim])
        paint(rgb, c["waist"], (np.float32(1.0) - ec) * np.float32(0.85 * gun * vis), st["edges"][aim])

        # Hanging rusty smoke lingering on every edge where the beetle has recently fired!
        for k in range(4):
            sm = st["smoke"][k]
            if sm > 0.04:
                sm_wave = np.float32(0.50) + np.float32(0.50) * np.sin(st["edge_coords"][k] * np.float32(7.0) + np.float32(st["phase"] * 1.4 + k))
                paint(rgb, c["rust"], sm_wave * np.float32((0.68 + 0.35 * bass) * sm * gun * vis), st["edges"][k])

        # Glossy navy-and-orange beetle anchored on the opposite edge, recoiling as it fires!
        opp = (aim + 2) % 4
        paint(rgb, c["navy"], (0.58 + 0.30 * bass) * gun * vis, st["edges"][opp])
        paint(rgb, c["waist"], np.clip(1.0 - np.abs(st["edge_coords"][opp] - np.float32(0.5)) / np.float32(0.24), 0.0, 1.0) * np.float32(1.05 * gun * vis), st["edges"][opp])

        # Rusty smoke drift onto side posts on heavy bass
        if bass > 0.25:
            paint(rgb, c["rust"], 0.38 * bass * gun * vis, st["side_smoke"])

    # --- 3. 174 BPM TEDDYKILLERZ DRUMS & SUB ---------------------------------------------------
    go = drive * alive * (0.20 + 0.90 * gun) * narrow
    if st["kick_t"] < 0.85 and go > 0.08:
        k_env = math.exp(-st["kick_t"] / 0.26)
        paint(rgb, c["waist"] if gun > 0.35 else c["navy"], 0.82 * go * k_env, st["edges"][2])
    if st["snare_t"] < 0.65 and go > 0.10:
        s_env = math.exp(-st["snare_t"] / 0.18)
        paint(rgb, c["acid"], 0.98 * go * s_env, st["front_corners"])

    rgb *= s.light

    # --- 4. HERO LEAD (Ragga Twins shouts & neuro bass): rides on top via s.hero_light ---------
    if h.level > 0.22 and (gun > 0.25 or h.on):
        h_pow = (h.level - 0.14) * s.hero_light * vis * (0.40 + 0.78 * gun)
        paint(rgb, c["acid"], 0.72 * h_pow, st["edges"][st["aim"]])
        paint(rgb, c["waist"], 0.56 * h_pow, st["front_corners"])

    np.clip(rgb, 0.0, 1.0, out=rgb)
