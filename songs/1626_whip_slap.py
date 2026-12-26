"""Gravity assist. A huge hot crimson planet with copper bands fills one front corner of the cube, swelling with the
bass, and copper rings of its pull sink into it. A hard white probe falls towards it, whips past the corner on the
snare and is slapped out twice as fast on a new line, with a shock ring running away from the hit. Before
the drop it all goes black. The drop is the closest skim of all: one slap shoves the planet itself right across the
front with a copper shock ring filling the frame, and from then on every
fourth slap rolls it to another front corner, with a second probe flying the other way round. In the second
drop a twin planet sits across from it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01 - Whip Slap (Original Mix) ", "artist": "", "bpm": 174.0, "seconds": 231}
SWATCHES = {"maroon": "#ff0a24", "core": "#7a0014", "copper": "#ff6a1c", "probe": "#f6fbff", "wake": "#7fa8ff"}


def setup(cube):
    g = Place(cube)
    st = {"hero": Hero("stab", 300, 2000), "score": Score(fade=False), "at": g, "p": cube.xyz.T.astype(np.float32).copy(),
          "home": np.asarray(cube.corner_xyz, np.float32), "paths": {}, "front": np.where(g.z > 0.75, 1.0, 0.55),
          "corner": 5, "way": (4, 2), "stops": (5, 1, 3, 7, 5), "u": 0.0, "slaps": 0, "since": 9.0,
          "planet": np.array([0.95, -0.95, 1.2], np.float32), "speed": np.zeros(3, np.float32),
          "shocks": [], "kick": 0.0, "hit": 0.0, "pull": 0.0, "swell": 0.0, "twin": 0.0, "loud": 0.0, "acts": 0, "quick": 0.0, "soft": 0.0, "slow": 0.0,
          "heard": 0.0, "landed": 99.0, "slot": 0, "tops": np.zeros(24), "big": False, "full": 0.0, "storm": 0.0, "hush": 0.0}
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


def power(f, st, beats):
    """0-1, how much of the song's full weight is there. Then True as that weight lands, and True while it holds its
    breath just before. It lands when a hit stands clear above everything in the last 48 beats."""
    wave, dt = f.audio.wave, f.dt
    if wave is None or len(wave) < 32 or dt <= 0:
        return st["storm"], st["score"].drop, False
    now = float(np.sqrt(np.square(np.asarray(wave).mean(axis=1)).mean()))
    st["quick"] += (now - st["quick"]) * (1 - np.exp(-dt / 0.03))
    st["soft"] += (now - st["soft"]) * (1 - np.exp(-dt / 0.08))
    st["loud"] += (now - st["loud"]) * (1 - np.exp(-dt / 0.8))
    st["slow"] += (now - st["slow"]) * (1 - np.exp(-dt / 3))
    st["heard"] += beats
    st["landed"] += beats
    slot = int(st["heard"] / 2) % 24
    if slot != st["slot"]:
        st["slot"], st["tops"][slot] = slot, 0.0
    old = np.delete(st["tops"], [slot, (slot - 1) % 24]).max()
    lands = st["quick"] > max(1.2 * old, 0.05) and st["heard"] > 40 and st["landed"] > 32
    st["tops"][slot] = max(st["tops"][slot], st["quick"])
    if lands:
        st["landed"], st["full"] = 0.0, 0.0
        st["acts"] += 1
        st["big"] = True
    if st["loud"] > 0.55:  # joined in the middle of the loud part
        st["big"] = True
    st["full"] = max(st["full"], st["loud"])
    if st["landed"] > 8 and st["loud"] < 0.66 * st["full"]:
        st["big"] = False
    st["storm"] += (st["big"] - st["storm"]) * (1 - np.exp(-beats / (0.15 if st["big"] else 2.0)))
    hush = st["soft"] < 0.62 * st["slow"] and st["heard"] > 16 and st["landed"] > 8 and now > 0.01
    return st["storm"], lands, hush


def render(f, rgb):
    st, c = f.state, f.colour
    h, g, (x, y, z) = st["hero"], st["at"], st["p"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    alive, drive = min(1.0, 3 * f.energy), s.drive
    if f.discontinuity:
        st["shocks"], st["hit"], st["twin"] = [], 0.0, 0.0
        st.update(acts=0, quick=0.0, loud=0.0, slow=0.0, heard=0.0, landed=99.0, big=False, full=0.0, storm=0.0, hush=0.0)
        st["tops"][:] = 0
    storm, landed, hush = power(f, st, beats)
    drive = max(drive, 0.9 * storm)
    # The breath held before the weight lands. Once it's held it stays black until something hits
    st["hush"] += ((1.0 if hush else 0.0) - st["hush"]) * (1 - np.exp(-beats / (0.12 if hush else 0.05 if landed else 0.5)))
    if landed:
        st["hush"], st["speed"] = 0.0, st["speed"] * 0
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
    hard = 16.0 if st["landed"] < 4 else 5.0  # the big slap moves it in one go
    st["speed"] += ((goal - st["planet"]) * hard - st["speed"] * 1.55 * np.sqrt(hard)) * dt
    st["planet"] = st["planet"] + st["speed"] * dt
    st["planet"] = np.clip(st["planet"], -1.6, 1.6)
    a, b, d = st["planet"]
    far = np.sqrt((x - a) ** 2 + (y - b) ** 2 + (z - d) ** 2)
    size = 1.10 + 0.26 * storm + 0.12 * st["swell"] + 0.14 * st["kick"] * drive
    if st["twin"] > 0.02:   # its twin is straight across the front, a little smaller
        other = np.sqrt((x + a) ** 2 + (y + b) ** 2 + (z - d) ** 2) + 0.45 + 1.2 * (1 - st["twin"])
        far = np.minimum(far, other)
    deep = np.clip((size - far) / 0.04, 0, 1)
    limb = np.clip(1 - np.abs(far - size + 0.05) / 0.07, 0, 1)
    band = np.sin(7 * y + 2.2 * x + 1.5 * st["pull"]) > 0.62   # copper cloud bands, slowly turning
    glow = (0.56 + 0.26 * storm + 0.25 * st["kick"] * drive) * alive
    rgb += c["maroon"] * (deep * ~band * glow)[:, None]
    rgb += c["copper"] * (deep * band * glow * 0.9)[:, None]
    rgb += c["copper"] * (limb * (0.35 + 0.35 * storm + 0.6 * st["hit"]) * alive)[:, None]

    # --- its pull: hard rings sinking into it, closer and faster when the drums play
    st["pull"] += beats * (0.12 + 0.38 * drive)
    out = far - size
    ring = ((out / 0.62 + st["pull"]) % 1.0) < 0.26 + 0.12 * st["swell"]
    pull = ring * (out > 0.08) * np.clip(1.15 - out / (0.9 + 1.8 * storm), 0, 1)
    rgb += (c["core"] * 0.5 + c["maroon"] * 0.5 + c["copper"] * (0.35 * storm)) * (
        pull * (0.26 + 0.80 * storm * (0.5 + 0.5 * st["swell"])) * st["front"] * alive)[:, None]

    # --- the slap: a shock ring that leaves the hit and crosses the whole frame in a beat
    for one in st["shocks"]:
        one[1] += beats
        (i, j, k), age, force = one
        away = np.sqrt((x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2)
        wave = np.clip(1 - np.abs(away - 3.6 * age) / (0.14 + 0.26 * storm), 0, 1) * max(0.0, 1 - age / 1.1)
        rgb += c["copper"] * (wave * force * (0.3 + 0.9 * drive) * st["front"] * alive)[:, None]
    st["shocks"] = [o for o in st["shocks"] if o[1] < 1.1]
    if st["landed"] < 2.2:   # the great one: a thick copper ring the size of the frame, opening from where it was hit
        i, j, k = -st["home"][st["corner"]] * np.array([1, 1, -1], np.float32)
        away = np.sqrt((x - i) ** 2 + (y - j) ** 2 + (z - k) ** 2)
        blast = np.abs(away - 2.4 * st["landed"]) < 0.42
        rgb *= (1 - 0.8 * blast)[:, None]
        rgb += c["copper"] * (blast * (1.15 - 0.3 * st["landed"]) * alive)[:, None]
    rgb *= 1 - 0.97 * st["hush"]

    # --- the probe, last and brightest: a hard white head and a wake as long as it is fast
    u = min(st["u"], 0.995)
    at = where(u)
    fast = 2.3 * (1 - u / 0.7) if u < 0.7 else 1.33 * (u - 0.7) / 0.3
    tail = 0.24 + 0.04 * storm + (0.045 + 0.07 * drive) * fast + 0.03 * h.level * drive
    mirrored = st["stops"][::-1] if len(st["stops"]) == 5 else (st["stops"][0], st["stops"][3])
    paths = [(st["stops"], 1.0)] + ([(mirrored, storm)] if storm > 0.05 else [])
    for stops, much in paths:
        idx, along = way(f.cube, st, stops)
        behind = at - along
        head = (behind > -0.012) & (behind < 0.030)
        wake = np.clip(1 - behind / tail, 0, 1) * (behind >= 0.0)
        amount = much * alive * (1 - 0.95 * st["hush"]) * (0.75 + 0.25 * drive)
        now = c["wake"] * (0.95 * wake)[:, None]
        now[head] = c["probe"] * 1.3
        rgb[idx] = np.maximum(rgb[idx], now * amount)
    # and the corner it skims goes white for a moment
    skim = np.clip(1 - g.gaps[:, st["stops"][0]] / 0.17, 0, 1) > 0
    rgb += c["probe"] * (skim * np.exp(-st["since"] / 0.35) * (0.35 + 0.75 * drive) * alive * (1 - st["hush"]))[:, None]
