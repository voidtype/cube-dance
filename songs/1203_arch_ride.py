"""The ride up inside the big steel arch in St Louis, with everyone squeezed into one pod. The two
front posts are the legs of the arch and the front top edge is its crown. A train of round cream
seats climbs a silver rung a beat, stops with a clunk, sags on the bass and goes over the top.
It starts with one seat and somebody else gets in every two bars. Cola slops about along the floor.

The chorus is the top. Slit windows slide open all along the roof edge, the one being sung at
flares, the town glitters below on the floor rail and gold coins tumble down both legs. The next
time round two pods go up at once and meet in the middle, and then the coins fly back up.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Ride Wit Me", "artist": "Nelly/City Spud", "bpm": 101.86, "seconds": 291}
SWATCHES = {"seat": "#ffe2b0", "steel": "#8fa6bd", "cola": "#8a2f08", "fizz": "#ff8a1c", "coin": "#ffc21a",
            "face": "#ff5a2a"}
INK = {name: i for i, name in enumerate(SWATCHES)}
RUNGS, SLITS = 18, 5                               # rungs over the whole arch, windows in the roof edge


def setup(cube):
    at = Place(cube)
    x, y, z = (v.astype(np.float32) for v in (at.x, at.up, at.z))
    # One line up the left leg (0 to 1), over the crown (to 2) and down the right leg (to 3)
    arch = np.where(x < 0, y + (x + 1) / 2, 3 - y - (1 - x) / 2).astype(np.float32)
    legs = (np.abs(x) > 0.70) & (np.abs(z) > 0.70)
    front, floor, roof = z > 0.6, (y < 0.13) & ~legs, (y > 0.87) & ~legs
    on_arch = ((legs | roof) & front).astype(np.float32)
    along = np.where(np.abs(x) < np.abs(z), x, z)
    return {"hero": Hero("voice", 260, 1200), "score": Score(), "x": x, "y": y, "arch": arch,
            "on": on_arch.astype(np.float32), "legs": (legs & front).astype(np.float32),
            "floor": (floor * np.where(front, 1.0, np.where(z > -0.6, 0.5, 0.0))).astype(np.float32),
            "roof": (roof * np.where(front, 1.0, np.where(z > -0.6, 0.5, 0.0))).astype(np.float32), "along": along.astype(np.float32),
            "lane": at.lane.astype(np.float32), "slit": np.clip(((along / 0.82 + 1) / 2 * SLITS), 0, SLITS - 0.01).astype(np.float32),
            "ink": np.zeros((len(SWATCHES), cube.n), np.float32),
            "stop": 0, "age": 9.0, "clunk": 0.0, "open": 0.0, "window": 0, "flare": np.zeros(SLITS),
            "fall": 0.0, "slosh": 0.0, "tilt": 0.0, "glint": 0.0}


def render(f, rgb):
    st, c = f.state, f.colour
    h, x, y, arch = st["hero"], st["x"], st["y"], st["arch"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    if f.discontinuity:
        st["stop"], st["open"] = 0, 0.0
        st["flare"][:] = 0
    w = st["ink"]
    w.fill(0)
    alive, drive, storm = min(1.0, 3 * f.energy), s.drive, s.storm
    top = float(np.clip((storm - 0.6) * 3.5, 0, 1))        # up at the windows
    scene = s.scene % 3 if top > 0.3 else 0
    if s.drops > 1 and top > 0.3:
        scene = (s.scene + 1) % 3
    closing = float(np.clip(1 - s.togo / 4, 0, 1)) if s.togo < 90 else 0.0

    # --- the pod: a rung a beat, with a clunk and a swing ---
    if ear.beat and f.energy > 0.05:
        st["stop"] += 1
        st["age"] = 0.0
        st["tilt"] = 1.0
    st["age"] += beats
    st["tilt"] *= np.exp(-beats / 0.5)
    if ear.snap:
        st["clunk"] = 1.0
    st["clunk"] *= np.exp(-beats / 0.35)
    age = st["age"]
    move = min(1.0, age * 2.8) ** 2 + 0.22 * np.sin(age * 11) * np.exp(-age * 3.5) * (age > 0.36)
    head = (st["stop"] - 1 + move) * 0.25
    seats = 5 if s.drops else min(5, 1 + s.opened // 8)
    gap = 0.27 - 0.05 * ear.thump * drive            # they all squash up on the kick
    way = arch if scene != 1 else np.minimum(arch, 3 - arch)   # both legs at once, to meet on top
    lap = 3.0 + 5 * 0.27 if scene != 1 else 1.5 + 5 * 0.27
    seat = np.zeros_like(y)
    face = np.zeros_like(y)
    for pod in range(2 if scene != 1 and (drive > 0.5 or s.drops) else 1):
        # How far behind the front of the train each light is, counted in seats
        behind = ((head + pod * lap / 2) % lap - way) / gap
        inside = (behind > 0) & (behind < seats)
        part = behind % 1.0
        seat += inside * np.clip((0.40 - np.abs(part - 0.5)) * 14, 0, 1)
        face += inside * (np.abs(part - 0.5) < 0.12)
    seat *= st["on"]
    face *= st["on"]

    # --- the leg it climbs in: steel rungs, ringing on the clap ---
    rung = (arch / 3 * RUNGS) % 1.0 < 0.34
    steel = rung * st["on"] * (0.10 + 0.85 * st["clunk"] * drive) * (1 - 0.55 * top)
    w[INK["steel"]] += steel * alive

    # --- cola slopping along the floor with the bass, fizz on its lip ---
    st["slosh"] += beats
    reach = 0.12 + 0.95 * ear.rumble * (0.35 + 0.65 * drive)
    lean = st["along"] * (1 if st["stop"] % 2 else -1)
    lip = reach - (0.5 + 0.5 * lean)
    wet = np.clip(lip * 14, 0, 1) * st["floor"]
    w[INK["cola"]] += wet * (0.75 * alive * (1 - 0.7 * top))
    w[INK["fizz"]] += (np.abs(lip) < 0.07) * st["floor"] * (0.9 * alive * (1 - 0.5 * top))
    # and it climbs the bottom of the legs a little on each kick
    foot = np.clip((0.10 + 0.20 * ear.thump * drive - y) * 16, 0, 1) * st["legs"]
    w[INK["cola"]] += foot * (0.8 * alive * (1 - top))

    # --- the top: windows, town, coins ---
    if s.drop:
        st["open"] = 0.0
        st["flare"][:] = 1.0
    st["open"] += ((1.0 if top > 0.4 else 0.0) - st["open"]) * (1 - np.exp(-beats / (0.15 if top > 0.4 else 1.0)))
    if h.note:                                         # each word flares the next window along
        st["window"] = (st["window"] + 2) % SLITS
        st["flare"][st["window"]] = 1.0
    st["flare"] *= np.exp(-beats / 0.8)
    if st["open"] > 0.03:
        part = np.abs(st["slit"] % 1.0 - 0.5)
        glass = np.clip((0.36 * st["open"] - part) * 16, 0, 1) * st["roof"]
        sung = st["flare"][st["slit"].astype(int)]
        bright = 0.32 + 0.35 * ear.thump + 0.85 * sung
        w[INK["coin"]] += glass * (1 - 0.6 * sung) * bright * alive
        w[INK["seat"]] += glass * sung * bright * alive * s.hero_light
    if top > 0.02:
        # The town at night, in blocks that swap on the beat
        st["glint"] += beats
        town = np.sin(5.0 * np.floor(st["along"] * 7) + 1.7 * st["stop"]) > 0.25
        w[INK["fizz"]] += town * st["floor"] * (top * (0.40 + 0.45 * ear.thump) * alive)
        # Coins: hard bright dashes, turning as they drop. They fly back up in the third scene.
        st["fall"] += beats * (0.55 + 0.55 * ear.thump) * (-1 if scene == 2 else 1)
        phase = (y * 1.5 + st["fall"] + np.where(x > 0, 0.5, 0.0) + 0.15 * st["lane"]) % 1.0
        turning = 0.09 + 0.10 * np.abs(np.sin(2.2 * st["glint"] + 20 * st["lane"]))
        coin = np.clip((turning - np.abs(phase - 0.5)) * 18, 0, 1) * st["legs"]
        w[INK["coin"]] += coin * (top * (0.70 + 0.55 * st["clunk"]) * alive) * (1 - np.minimum(seat, 1))

    w *= s.light * (1 - 0.75 * closing)
    # --- everyone in the pod, on top of it all, louder when they sing ---
    glow = (0.42 + 0.60 * h.level + 0.15 * st["tilt"]) * alive * s.hero_light
    w *= 1 - 0.85 * np.minimum(seat, 1)
    w[INK["seat"]] += seat * glow * (1 - 0.8 * np.minimum(face, 1))
    w[INK["face"]] += face * glow
    rgb += w.T @ np.array([c[name] for name in SWATCHES], np.float32)
