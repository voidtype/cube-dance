"""Gravity assist. A heavy maroon planet fills one front corner of the cube, swelling with the bass, and faint
copper rings of its pull sink into it. A hard white probe falls towards it, whips past the corner on the
snare and is slapped out twice as fast on a new line, with a shock ring running away from the hit. The drop is
the closest skim of all: the slap shoves the planet itself sideways across the front, and from then on every
fourth slap rolls it to another front corner, with a second probe flying the other way round. In the second
drop a twin planet sits across from it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Whip Slap (Original Mix) ", "artist": "", "bpm": 174.0, "seconds": 231}
SWATCHES = {"maroon": "#a0061e", "core": "#4a0018", "copper": "#ff6a1c", "probe": "#f6fbff", "wake": "#7fa8ff"}


def setup(cube):
    g = Place(cube)
    st = {"hero": Hero("stab", 300, 2000), "score": Score(), "at": g, "p": cube.xyz.T.astype(np.float32).copy(),
          "home": np.asarray(cube.corner_xyz, np.float32), "paths": {}, "front": np.where(g.z > 0.75, 1.0, 0.55),
          "corner": 5, "way": (4, 2), "stops": (5, 1, 3, 7, 5), "u": 0.0, "slaps": 0, "since": 9.0,
          "planet": np.array([0.95, -0.95, 1.2], np.float32), "speed": np.zeros(3, np.float32),
          "shocks": [], "kick": 0.0, "hit": 0.0, "pull": 0.0, "swell": 0.0, "twin": 0.0, "loud": 0.0, "peak": 0.45, "lull": 0.0, "acts": 0}
    for c in (1, 3, 5, 7):   # every way out and back, made ready here so that no frame has to wait
        for a, b in ((4, 2), (2, 4), (4, 1), (2, 1)):
            for stops in ((c, c ^ a, c ^ a ^ b, c ^ b, c), (c, c ^ b, c ^ a ^ b, c ^ a, c),
                          (c, c ^ a, c ^ a ^ b, c ^ b), (c, c ^ b)):
                way(cube, st, stops)
    return st


def way(cube, st, stops):
    """The lights along a path of corners, and how far along it each one is, from 0 to 1."""
    if stops not in st["paths"]:
        legs = [cube.route(a, b) for a, b in zip(stops, stops[1:])]
        st["paths"][stops] = (np.concatenate([i for i, _ in legs]),
                              np.concatenate([k + d for k, (_, d) in enumerate(legs)]).astype(np.float32) / len(legs))
    return st["paths"][stops]


def where(u):
    """Thrown out fast, slowing as it climbs away, then falling back in faster and faster."""
    return 0.8 * (1 - (1 - u / 0.7) ** 2) if u < 0.7 else 0.8 + 0.2 * ((u - 0.7) / 0.3) ** 2


def slap(st, storm, shove):
    """The skim. The probe leaves on a new line, and a strong one sends the planet the other way."""
    c = st["stops"][-1]
    st["slaps"] += 1
    n = st["slaps"]
    if shove:
        b = 4 if n % 8 < 4 or storm < 0.4 else 2
        a = 6 - b
        st["stops"] = (c, c ^ a, c ^ a ^ b, c ^ b)
        st["corner"] = c ^ b
    else:
        a, b = ((4, 2), (2, 4), (4, 2), (2, 1), (2, 4), (4, 2), (2, 4), (4, 1))[n % 8]
        st["stops"] = (c, c ^ a, c ^ a ^ b, c ^ b, c)
    st["shocks"] = st["shocks"][-2:] + [[st["home"][c], 0.0, 1.0 if shove else 0.7]]
    st["u"], st["since"], st["hit"] = 0.0, 0.0, 1.0


def power(f, st, s, beats):
    """0-1, how close to its loudest the song is, and True as it comes back to that after a lull.

    This song climbs back without a real break, so the usual drop isn't heard. The peak starts near
    this song's own full level, so that its intro isn't taken for the drop."""
    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else 0.3 * f.audio.level
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-f.dt / 0.2))
    st["peak"] = max(st["peak"] * np.exp(-f.dt / 300), st["loud"], 1e-3)
    full = float(np.clip((st["loud"] / st["peak"] - 0.68) / 0.17, 0, 1))
    st["lull"] = st["lull"] + beats if full < 0.5 else st["lull"]
    back = st["lull"] > 24 and full > 0.75
    if back:
        st["acts"] += 1
    if full > 0.75:
        st["lull"] = 0.0
    return full, back


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, (x, y, z) = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive, drive = min(1.0, 3 * f.energy), s.drive
    if f.discontinuity:
        st["shocks"], st["hit"], st["twin"] = [], 0.0, 0.0
        st["lull"], st["acts"] = 0.0, 0
    full, landed = power(f, st, s, beats)
    drive = max(drive, 0.9 * full)
    storm = full * drive
    st["kick"] = 1.0 if ear.kick else st["kick"] * np.exp(-beats / 0.45)
    st["hit"] *= np.exp(-beats / 0.6)
    st["since"] += beats
    st["swell"] += (ear.rumble - st["swell"]) * (1 - np.exp(-beats / 0.25))
    st["twin"] += ((st["acts"] > 1) * (storm > 0.4) - st["twin"]) * (1 - np.exp(-beats / 2))

    # --- the probe falls, and the snare is the slap. With no snare it goes round by itself, slower
    st["u"] += beats / (2.1 if drive > 0.5 else 7.0)
    ready = st["u"] > 0.6
    if landed or ready and ear.snap and drive > 0.5 or st["u"] >= 1.0:
        slap(st, storm, landed or storm > 0.4 and st["slaps"] % 4 == 3)

    # --- the planet: heavy, so it starts late, rolls over and settles
    goal = st["home"][st["corner"]] * np.array([0.74, 0.74, 0.92], np.float32)
    dt = min(beats, 0.2)
    st["speed"] += ((goal - st["planet"]) * 5.0 - st["speed"] * 3.4) * dt
    st["planet"] = st["planet"] + st["speed"] * dt
    st["planet"] = np.clip(st["planet"], -1.6, 1.6)
    a, b, d = st["planet"]
    far = np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - d) ** 2)
    size = 0.76 + 0.36 * storm + 0.13 * st["swell"] + 0.17 * st["kick"] * drive
    if st["twin"] > 0.02:   # its twin is straight across the front, a little smaller
        other = np.sqrt((x + a) ** 2 + (y + b) ** 2 + (z - d) ** 2) + 0.25 + 1.2 * (1 - st["twin"])
        far = np.minimum(far, other)
    deep = np.clip((size - far) / 0.04, 0, 1)
    limb = np.clip(1 - np.abs(far - size + 0.05) / 0.07, 0, 1)
    turn = 0.72 + 0.28 * np.sign(np.sin(9 * y + 2.2 * x + 1.5 * st["pull"]))   # cloud bands, slowly turning
    glow = (0.34 + 0.46 * storm + (0.15 + 0.35 * storm) * st["kick"] * drive) * alive
    rgb += c["maroon"] * (deep * turn * glow)[:, None]
    rgb += c["copper"] * (limb * (0.35 + 0.35 * storm + 0.6 * st["hit"]) * alive)[:, None]

    # --- its pull: hard rings sinking into it, closer and faster when the drums play
    st["pull"] += beats * (0.12 + 0.38 * drive)
    out = far - size
    ring = ((out / 0.62 + st["pull"]) % 1.0) < 0.26 + 0.12 * st["swell"]
    pull = ring * (out > 0.08) * np.clip(1.15 - out / (2.0 + 1.2 * storm), 0, 1)
    rgb += (c["core"] * 0.5 + c["maroon"] * 0.5 + c["copper"] * (0.35 * storm)) * (
        pull * (0.20 + 0.95 * storm * (0.5 + 0.5 * st["swell"])) * st["front"] * alive)[:, None]

    # --- the slap: a shock ring that leaves the hit and crosses the whole frame in a beat
    for one in st["shocks"]:
        one[1] += beats
        (i, j, k), age, force = one
        away = np.sqrt((x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2)
        wave = np.clip(1 - np.abs(away - 3.6 * age) / (0.14 + 0.26 * storm), 0, 1) * max(0.0, 1 - age / 1.1)
        rgb += c["copper"] * (wave * force * (0.3 + 0.9 * drive) * st["front"] * alive)[:, None]
    st["shocks"] = [o for o in st["shocks"] if o[1] < 1.1]
    togo = s.togo
    if 0 < togo < 8:   # before a drop only the planet's core is left, and the probe
        rgb *= 0.15 + 0.5 * togo / 8
    rgb *= max(s.light, storm)

    # --- the probe, last and brightest: a hard white head and a wake as long as it is fast
    u = min(st["u"], 0.995)
    at = where(u)
    fast = 2.3 * (1 - u / 0.7) if u < 0.7 else 1.33 * (u - 0.7) / 0.3
    tail = 0.05 + 0.05 * storm + (0.045 + 0.07 * drive) * fast + 0.03 * h.level * drive
    mirrored = st["stops"][::-1] if len(st["stops"]) == 5 else (st["stops"][0], st["stops"][3])
    paths = [(st["stops"], 1.0)] + ([(mirrored, storm)] if storm > 0.05 else [])
    for stops, much in paths:
        idx, along = way(f.cube, st, stops)
        behind = at - along
        head = (behind > -0.012) & (behind < 0.030)
        wake = np.clip(1 - behind / tail, 0, 1) * (behind >= 0.0)
        amount = much * max(alive, 0.0) * s.hero_light * (0.75 + 0.25 * drive)
        now = c["wake"] * (0.85 * wake)[:, None]
        now[head] = c["probe"] * 1.3
        rgb[idx] = np.maximum(rgb[idx], now * amount)
    # and the corner it skims goes white for a moment
    skim = np.clip(1 - g.gaps[:, st["stops"][0]] / 0.17, 0, 1) > 0
    rgb += c["probe"] * (skim * np.exp(-st["since"] / 0.35) * (0.35 + 0.75 * drive) * alive * s.hero_light)[:, None]
