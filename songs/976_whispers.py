"""A whispering gallery cut into rock: one chalk mouth murmurs in a corner of the front, a dimmer one answers from
the corner furthest away, and nothing is lit between them. Every sound leaves its corner as a hollow shell that
only shows where it cuts the frame. Behind it the layers of the rock light up for a moment, and then the echo
comes back from the far corner, weaker and greyer. Where two echoes cross they burn white.
When the drums play, kicks call from the floor corners and snares from the top ones. A drop lets all eight corners
answer at once, out of step. The second one runs backwards: the shells close in on the mouths that spoke them."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Whispers (Part I)", "artist": "Culprate", "bpm": 186.66, "seconds": 364}
SWATCHES = {"bone": "#ffeccd", "slate": "#3a72b0", "deep": "#1b2c44", "ochre": "#c4713a"}
MOUTHS = (3, 5, 7, 1)  # the front corners: top left, bottom right, top right, bottom left


def setup(cube):
    xyz = np.asarray(cube.xyz, np.float32)
    gap = np.linalg.norm(xyz[:, None] - np.asarray(cube.corner_xyz, np.float32)[None], axis=2).astype(np.float32).T.copy()
    # Layers in the rock, tilted, each with its own shade
    bed = xyz[:, 1] + 0.34 * xyz[:, 0] - 0.22 * xyz[:, 2] + 0.05 * np.sin(5 * xyz[:, 0] + 3 * xyz[:, 2])
    layer = np.floor((bed + 3) * 5.5).astype(int)
    shade = cube.rng.permutation(np.tile([0.0, 0.25, 0.62, 1.0], 12))[layer]
    seam = cube.rng.random(48)[layer] > 0.80
    return {"hero": Hero("lead", 380, 1000), "score": Score(), "at": Place(cube), "gap": gap, "close": [np.flatnonzero(d < 0.95) for d in gap],
            "shade": shade.astype(np.float32), "seam": seam.astype(np.float32), "grit": 0.72 + 0.28 * cube.rng.random(cube.n).astype(np.float32),
            "shells": [], "due": [], "mouth": 0, "talk": np.zeros(8), "wait": 0.0, "kicks": 0, "snaps": 0, "quiet": 0.0, "burst": 0.0}


def render(f, rgb):
    st, c, h = f.state, f.colour, f.state["hero"]
    s = st["score"].follow(f, h)
    ear, step = s.ear, f.dt / s.span
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        st["shells"].clear(), st["due"].clear()
        st["talk"][:] = 0
    # The gallery wakes up slowly: the first hundred beats are barely more than talk
    woken = 1.0 if s.drops or f.track and (f.track.progress or 0) > 0.2 else min(1.0, 0.1 + (s.opened / 105) ** 2)
    busy = float(np.clip(s.drive * 1.5 - 0.25, 0, 1)) * alive * woken
    hold = float(np.clip((s.togo - 1) / 13, 0, 1))
    back = s.drops % 2 == 0 and s.drops > 0 and s.storm > 0.4  # the echoes come home
    gap, talk = st["gap"], st["talk"]

    def call(corner, power, echoes, after=0.0, wide=0.30):
        """A sound now, and its echoes from the far corner and back, each one weaker."""
        for k in range(echoes + 1):
            st["due"].append([after + 2.5 * k, corner ^ (7 * (k % 2)), power * 0.66**k, wide])

    # --- who speaks -----------------------------------------------------------------------
    st["wait"] -= step
    if h.note and st["wait"] <= 0:
        st["mouth"] = (st["mouth"] + 1) % 4
        st["wait"] = 1.0
        call(MOUTHS[st["mouth"]], 0.85, 1 if busy > 0.4 else 2, wide=0.11 + 0.08 * busy)
    who = MOUTHS[st["mouth"]]
    # Mutter now and then even when nothing clear is heard
    st["quiet"] = 0.0 if h.note or busy > 0.5 else st["quiet"] + step
    if st["quiet"] > 8 and alive > 0.1:
        st["quiet"], st["mouth"] = 0.0, (st["mouth"] + 1) % 4
        call(who, 0.6 * alive, 2, wide=0.10)
    if ear.kick and busy > 0.2 and hold > 0.15:
        st["kicks"] += 1
        side = (1, 5)[st["kicks"] % 2]
        call(side, 0.95 * (0.4 + 0.6 * hold), 1, wide=0.24)
        if s.storm > 0.5:
            call(side ^ 5, 0.7, 0, 0.75, 0.20)
    if ear.snap and busy > 0.2 and hold > 0.35:
        st["snaps"] += 1
        side = (7, 3)[st["snaps"] % 2]
        call(side, 0.95 * hold, 1, wide=0.15)
        if s.storm > 0.5:
            call(side ^ 4, 0.8, 0, 0.5, 0.15)
    if s.drop:
        st["shells"].clear(), st["due"].clear()
        st["burst"] = 1.0
        for k, corner in enumerate((3, 5, 1, 7, 2, 4, 0, 6)):
            call(corner, 1.0, 0, 0.22 * k, 0.46)
            call(corner, 0.8, 0, 4 + 0.8 * k, 0.34)
    st["burst"] *= np.exp(-step / 8)

    waiting = []
    for one in st["due"]:
        one[0] -= step
        if one[0] <= 0:
            st["shells"].append([0.0, one[1], one[2], one[3]])
            talk[one[1]] = max(talk[one[1]], one[2])
        else:
            waiting.append(one)
    st["due"], st["shells"] = waiting[-24:], st["shells"][-(9 if st['burst'] > 0.4 else 7):]
    talk *= np.exp(-step / 1.4)
    level = h.level if h.on else 0.25 * ear.voice
    talk[who] = max(talk[who], min(1.0, level))
    talk[who ^ 6] = max(talk[who ^ 6], 0.45 * min(1.0, level))  # its twin across the front

    # --- the shells -------------------------------------------------------------------------
    skin, rock = np.zeros(f.cube.n, np.float32), np.zeros(f.cube.n, np.float32)
    reach = 4.7
    for shell in st["shells"]:
        shell[0] += step
        age, corner, power, wide = shell
        wide *= 1 + 0.35 * s.storm * busy
        far = 1.18 * age
        if back:
            far = 3.6 - far
        off = gap[corner] - far
        fade = power * min(1.0, 1.25 - age * 1.18 / reach * 0.7)
        skin += np.clip(2.0 - np.abs(off) * (2.0 / wide), 0, 1) * fade
        tail = off * ((1 if back else -1) / (0.45 + 0.45 * busy))
        tail = (1 - tail) * (tail > 0) * fade
        np.maximum(rock, tail, out=rock)
    st["shells"] = [v for v in st["shells"] if (v[0] < 3.0 if back else v[0] * 1.18 < reach)]

    st_rock = rock * st["shade"]
    rgb += c["slate"] * (st_rock * (0.35 + 0.75 * busy + 0.30 * st["burst"]))[:, None]
    rgb += c["ochre"] * (rock * st["seam"] * (0.25 + 0.65 * busy) * (0.4 + 0.6 * (s.drops >= 2)))[:, None]
    # One shell is grey chalk. Two that cross burn white.
    cross = np.clip(skin - 0.75, 0, 1)
    alone = np.minimum(skin, 0.75) / 0.75
    chalk = c["slate"] * 0.85 + c["bone"] * 0.12
    rgb += (chalk * (alone * (1 - cross))[:, None] + c["bone"] * (cross * 1.15)[:, None]) * st["grit"][:, None]
    # A breath of light on the rock wall, only while the drums play
    rgb += c["deep"] * (st["shade"] * (0.22 * busy * (0.5 + 0.5 * ear.rumble) * (0.3 + 0.7 * hold)))[:, None]
    rgb *= (s.light if s.togo > 2 or s.storm > 0.5 else max(s.light, 0.1)) * (0.45 + 0.55 * hold)

    # --- the mouths: chalk strokes out of the corner, as long as the word -----------------------
    for corner in range(8):
        front = 1.0 if corner & 1 else 0.5
        word = float(talk[corner])
        if word < 0.06:
            continue
        i = st["close"][corner]
        near = gap[corner][i]
        flap = 0.55 + 0.45 * np.sin(5.0 * f.t / s.span + corner)
        length = 0.16 + (0.62 * h.shine if corner == who else 0.22) * word * flap
        lip = np.clip((length - near) / 0.05, 0, 1)
        tooth = 0.45 + 0.55 * (np.sin(near * 34 - 9 * f.t) > -0.2)
        rgb[i] += c["bone"] * (lip * tooth * st["grit"][i] * (min(1.0, 0.15 + word) * front * alive * max(0.25, s.hero_light)))[:, None]
