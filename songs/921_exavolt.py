"""A Jacob's ladder on every face. A blue-white arc strikes across the floor between two posts, climbs them,
bows upward as it stretches, licks along the roof from the middle out, snaps off, and strikes again.

Intro: one thin arc, alone, on the front. Each growl of the bass fattens the arc, each kick strikes the floor
rail from the middle out and kicks the arcs higher, and each snare cracks sulphur yellow through the corner lacing.
When the weight lands the main breaker closes: every post flashes over from the floor up, and then all four
faces climb out of step in a mauve haze of ozone. Every eight bars the ladder is wired differently: climbing,
two arcs that cross, tipped on its side so arcs run left to right, or stuttering up and leaving hot rungs.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Exavolt", "artist": "Noisia", "bpm": 171.72, "seconds": 179}
SWATCHES = {"core": "#dff4ff", "arc": "#1e78ff", "ozone": "#8a1fd0", "sulphur": "#e8ff1a", "copper": "#ff5a14"}
OFFSET = (0.0, 0.37, 0.62, 0.81)  # how far out of step each face is


class Face:
    def __init__(self, g, where, u):
        self.i = np.flatnonzero(where)
        self.u, self.v = np.asarray(u[self.i], np.float32), np.asarray(g.y[self.i], np.float32)
        self.gone, self.snap = 0.0, 9.0


def setup(cube):
    g = Place(cube)
    faces = [Face(g, g.z > 0.8, g.x), Face(g, g.x > 0.8, -g.z), Face(g, g.z < -0.8, -g.x), Face(g, g.x < -0.8, g.z)]
    lace = np.flatnonzero(cube.diagonals if cube.diagonals.any() else g.corner)
    floor = np.flatnonzero((g.y < -0.8) & (np.maximum(np.abs(g.x), np.abs(g.z)) > 0.8))
    return {"hero": Hero("bass", 50, 500), "score": Score(), "faces": faces,
            "lace": lace, "lace_at": g.near[lace], "lace_hit": np.zeros(8),
            "floor": floor, "floor_out": np.minimum(np.abs(g.x), np.abs(g.z))[floor], "floor_front": g.z[floor] > 0.8,
            "posts": np.flatnonzero(g.post), "post_y": g.up[g.post],
            "quick": 0.0, "slow": 0.0, "full": 1e-3, "since": 999.0, "kick": 9.0, "heard": 0.0, "buzz": 0.0,
            "rungs": np.zeros(9)}


def arc_on(face, h, bow, thick, buzz, sideways, down):
    """Distance above and below one arc for every light on a face, in thicknesses."""
    u, v = (face.v, face.u) if sideways else (face.u, face.v)
    if down:
        v = -v
    curve = h + bow * (1 - u * u) + 0.045 * np.sin(9 * u + buzz) * np.sin(4 * u - 1.7 * buzz)
    return v - curve


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, dt = s.ear, f.dt
    beats = dt / s.span
    if f.discontinuity:
        st.update(quick=0.0, slow=0.0, full=1e-3, since=999.0, kick=9.0, heard=0.0)
        st["rungs"][:] = 0
    st["kick"] = 0.0 if ear.kick else st["kick"] + beats
    wave = f.audio.wave
    loud = float(np.sqrt(np.mean(np.square(wave)))) if wave is not None and len(wave) else 0.3 * f.energy
    st["quick"] += (loud - st["quick"]) * (1 - np.exp(-beats / 0.3))
    st["heard"] = st["heard"] + beats if f.energy > 0.05 else 0.0
    # The weight lands when the last beat is much louder than the last few bars were
    st["since"] += beats
    lands = (st["heard"] > 32 and st["since"] > 32 and st["quick"] > 1.6 * st["slow"]
             and st["quick"] > 0.6 * st["full"] and st["kick"] < 0.75)
    if lands or s.drop:
        st["since"] = 0.0
    st["slow"] += (loud - st["slow"]) * (1 - np.exp(-beats / 10))
    st["full"] = max(st["slow"], st["full"] * np.exp(-dt / 200))
    alive = min(1.0, 3 * f.energy)
    power = min(1.0, st["quick"] / st["full"])
    # A song that has only just begun is a lone arc. It warms up as the drums play, or at once on a landing.
    warm = max(0.4 + 0.6 * min(1.0, s.opened / 48), 1.0 * (st["since"] < 900))
    fresh = float(np.clip((12 - st["since"]) / 4, 0, 1))  # a landing is at full power straight away
    go = alive * max(s.drive, s.storm) * (0.45 + 0.55 * power) * warm
    go = float(max(go, fresh * alive))
    flash = max(0.0, 1 - st["since"] / 4)
    busy = go > 0.5
    mode = s.scene % 4 if busy else 0
    st["buzz"] += dt * (14 + 16 * h.level)

    if ear.snap and s.drive > 0.4:
        st["lace_hit"][[0, 1, 4, 5]] = 0.2  # the kick has the floor, the snare has the roof
        st["lace_hit"][[2, 3, 6, 7]] = 1.0
    st["lace_hit"] *= np.exp(-beats / 0.45)

    # --- the arcs
    pace = 1 / (2.0 if go > 0.75 else 4.0 if busy else 8.0)
    fat = (0.07 + 0.17 * h.level * go + 0.10 * flash) * (0.7 + 0.5 * h.on)
    fat = float(fat)
    for k, face in enumerate(st["faces"]):
        share = 1.0 if k == 0 else np.clip((go - 0.35) * 2.5, 0, 1)
        jump = 0.10 if ear.kick and busy else 0.0
        face.gone += beats * pace * (1.0 + 0.12 * k) + jump
        if lands or s.drop:
            face.gone = OFFSET[k]
        face.snap += beats
        if face.gone >= 1.15:
            face.gone, face.snap = 0.0, 0.0
        if share < 0.02:
            continue
        climb = float(min(1.0, face.gone))
        if mode == 3:
            climb = float(np.floor(climb * 8) / 8)
            if k == 0:
                st["rungs"][int(climb * 8)] = 1.0
        height = -0.95 + 1.95 * climb**1.25
        bow = 0.06 + 0.62 * climb
        light = np.zeros((len(face.i), 3), np.float32)
        glow = 1.0 if face.gone < 1 else max(0.0, 1 - (face.gone - 1) / 0.15)
        for down in (False, True) if mode == 1 else (False,):
            off = arc_on(face, height, bow, fat, st["buzz"] + 2 * k + 5 * down, mode == 2, down)
            near = np.abs(off)
            core = np.clip(1.6 - 1.6 * near / fat, 0, 1)
            halo = np.clip(1 - near / (2.0 * fat + 0.05), 0, 1)
            # Ozone hangs where the arc has just been, and thins out below it
            haze = np.clip(1 + off / (0.65 + 0.35 * go), 0, 1) * (off < 0)
            haze = haze * (0.65 + 0.35 * np.sin(7 * face.v - 0.25 * st["buzz"] + 3 * face.u))
            light += np.outer(halo * glow * (0.55 + 0.3 * go), c["arc"])
            light += np.outer(haze * (0.27 + 0.23 * go), c["ozone"])
            light *= (1 - 0.8 * core * glow)[:, None]
            light += np.outer(core * glow * 1.15, c["core"])
        if face.snap < 0.7:  # the last of it burns out along the far edge
            edge = (face.u if mode == 2 else face.v) > 0.88
            light += np.outer(edge * (1 - face.snap / 0.7) * 0.8, c["arc"])
        rgb[face.i] += light * (share * alive * s.hero_light)

    # Hot rungs left behind on the posts
    st["rungs"] *= np.exp(-beats / 1.6)
    if st["rungs"].max() > 0.05:
        face = st["faces"][0]
        step = np.clip((np.clip((face.v + 0.95) / 1.95, 0, 1)) ** 0.8 * 8, 0, 8)
        which = np.rint(step).astype(int)
        rung = (np.abs(step - which) < 0.22) * st["rungs"][which]
        rgb[face.i] += np.outer(rung * 0.8 * go, c["copper"])

    # --- the kick strikes the floor from the middle of each side out to the posts
    if st["kick"] < 1.0 and s.drive > 0.3:
        gone = st["kick"]
        lit = np.clip((3.2 * gone + 0.25 - st["floor_out"]) * 9, 0, 1) * (1 - gone) ** 1.3
        lit = lit * np.where(st["floor_front"], 1.0, 0.7 * busy)
        rgb[st["floor"]] += np.outer(lit * go * 1.1, 0.55 * c["core"] + 0.45 * c["arc"])
    # --- the snare cracks through the lacing
    hit = st["lace_hit"][st["lace_at"]]
    if st["lace_hit"].max() > 0.04:
        rgb[st["lace"]] *= (1 - 0.85 * np.minimum(1, hit * go))[:, None]
        rgb[st["lace"]] += np.outer(hit * go * 1.15, c["sulphur"])
    # --- the breaker closes: all the posts flash over from the floor up, then cool to violet
    if flash > 0:
        up = np.clip((st["since"] * 2.2 + 0.1 - st["post_y"]) * 8, 0, 1)
        cool = min(1.0, st["since"] / 1.8)
        rgb[st["posts"]] += np.outer(up * flash**1.5, c["core"] * (1 - cool) + c["ozone"] * cool)
    rgb *= 0.25 * s.hero_light + 0.75 * s.light if s.light < 0.99 else 1.0
