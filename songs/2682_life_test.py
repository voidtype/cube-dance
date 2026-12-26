"""A lamp factory endurance test. A voice jumps between hot filaments, singing through
gaps where lamps have blown. Kick current surges up the racks, the wobble fattens the
glass and a snare blows a blue fuse. In the hush one front filament refuses to die.
On the first drop it ignites the sockets next door, on the next two fronts collide."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Life feat. Gift of Gab & Syreneiscreamy (SugarBeats Remix)", "artist": "OPIUO", "bpm": 176, "seconds": 252}
SWATCHES = {"glass": "#ffbb32", "hot": "#ff3a02", "arc": "#6adfff", "core": "#ffefb4"}
N = 7


def setup(cube):
    # Seven separate sockets per beam. Run the front clockwise from the last live wire.
    order = (5, 3, 7, 1, 9, 11, 10, 8, 4, 2, 6, 0)
    pixels, cell, dist = [], [], []
    for row, edge in enumerate(order):
        j = cube.paths[edge]
        x = cube.xyz[j, edge // 4]
        u = (x - x.min()) / (x.max() - x.min())
        if row in (2, 3, 4, 5, 6, 7, 10, 11):
            u = 1 - u
        slot = np.minimum((N * u).astype(int), N - 1)
        pixels.append(j)
        cell.append(row * N + slot)
        dist.append(np.abs(N * u - slot - .5) * 2)
    row, bulb = np.divmod(np.arange(12 * N), N)
    # Distance in sockets along the wires, with a branch at every corner.
    steps = np.minimum(np.abs(row * N + bulb - 3), 4 * N - np.abs(row * N + bulb - 3))
    depth = np.where(row < 4, steps, np.where(row < 8, bulb + 4 + ((row == 5) | (row == 6)) * 7,
                     11 + (row - 8) % 2 * 4 + np.minimum(bulb, 6 - bulb)))
    pin = np.flatnonzero(cube.corners)
    x, y, z = cube.xyz[pin].T
    rng = cube.rng
    health = rng.random(12*N) * .78 + .22 * (row < 4)
    return dict(score=Score(), rap=Hero("voice", 315, 1030), idx=np.concatenate(pixels),
                cell=np.concatenate(cell), d=np.concatenate(dist), row=row, bulb=bulb, depth=depth,
                panel=(pin, x > 0, y > 0, z > 0, cube.diagonals[pin]),
                rate=rng.uniform(3., 10., 12*N), angle=rng.uniform(0., 6.28, 12*N),
                health=health, spent=np.zeros(12*N, bool), spark=np.zeros(12*N),
                talk=np.zeros(4*N), phase=0., k=9., sn=9., kick=0, snap=0, last=0, start=0,
                live=1., low=0., loss=0., gap=0., chorus=False, relay=99., full=9., fast=False)


def render(f, rgb):
    t, c = f.state, f.colour
    h = t["rap"]
    s = t["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        t.update(phase=0., k=9., sn=9., kick=0, snap=0, last=0, start=0, live=1., low=0., loss=0., gap=0., chorus=False, relay=99., full=9., fast=False)
        t["spent"][:] = False
        t["talk"][:] = t["spark"][:] = 0.
    # Energise the relay on entry, even if the first kick lands a beat into the chorus.
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind == "chorus")
    t["relay"] += dt
    make = chorus and not t["chorus"] and f.energy > .12
    t["chorus"] = chorus
    if make or (s.drop and t["relay"] > 4):
        t["relay"] = 0.
        t["spent"][:] = False
        t.update(start=e.beats, loss=0., live=1.)
    n = e.beats - t["start"]
    reverse, pair, scene = n // 8 % 2, n // 16 % 2, n // 32 % 3
    t["phase"] += dt
    t["k"] += dt
    t["sn"] += dt
    t["gap"] += dt
    t["talk"] *= np.exp(-dt * 2.9)
    t["spark"] *= np.exp(-dt * 4.4)
    if e.kick or make or s.drop:
        t["k"] = 0.
        t["kick"] += 1
    t["full"] += dt
    if e.snap:
        t["fast"] = t["full"] < 1.12
        if not t["fast"]:
            t["full"] = 0.
        t["sn"] = 0.
        t["snap"] += 1
    kick, crack = np.exp(-t["k"] * 3.1), np.exp(-t["sn"] * 3.8)
    over = min(1., max(0., (13 - t["relay"]) / 5))
    go = max(s.drive, over)
    intro = f.track and f.track.phrase and f.track.phrase.kind == "intro"
    if intro:
        go *= .48
    t["low"] += (e.rumble - t["low"]) * (1 - np.exp(-dt * 9))
    # Every few snares the weakest surviving bulb goes blue and dies. Replace a bank
    # at the next test cycle, so even a long final section still plays at full scale.
    row, bulb = t["row"], t["bulb"]
    if e.beat and n % 32 == 0:
        t["spent"][row % 3 == scene] = False
    if e.snap and t["gap"] > 1.75 and not over:
        available = ~t["spent"] & (row % 2 == t["snap"] % 2)
        if available.any():
            j = np.argmin(t["health"] + 2 * ~available)
            t["spent"][j] = True
            t["spark"][j] = 1.
            t["gap"] = 0.
    t["loss"] = min(.93, t["loss"] + dt * .042) if s.calm > 3 or s.togo < 8 else max(0., t["loss"] - dt * .23)
    t["live"] += (go - t["live"]) * (1 - np.exp(-dt * .56))
    pressure = max(.08, t["live"])
    alive = min(1., 4 * f.energy)
    # The first filament races round both sides of the rack. Later, a second source
    # starts in the other post. Bright just at the point where glass takes the current.
    depth = t["depth"]
    if s.drops >= 2:
        depth = np.where(row < 4, np.minimum(depth, 14 - depth), depth * .68)
    time = 12 * t["relay"] - depth
    supply = (time >= 0) & ~t["spent"] & (t["health"] > .16 + t["loss"] * .76)
    supply |= (time >= 0) & (over > .5)
    if not over:
        # Two different wiring faults leave dark gaps between the groups of working lamps.
        if scene == 1:
            supply &= ((bulb + row + reverse) % 4 != 0)
        elif scene == 2:
            supply &= (row < 4) | ((row + pair) % 2 == 0)
    supply[3] = True
    # On a kick a fat orange stripe of current jumps from bulb to bulb. The snare
    # breaks the circuit in the other direction, skipping alternate racks.
    travel = np.where((row + reverse) % 2 == 0, bulb, 6 - bulb)
    if scene == 1:
        travel = np.abs(bulb - 3) * 2
    elif scene == 2:
        travel = np.where(row % 2, 6 - bulb, bulb)
    surge = (np.abs(travel - 9 * t["k"]) < 1.55) & ((row < 4) | ((row + t["kick"]) % 2 == 0))
    arc = (np.abs(6 - travel - 12 * t["sn"]) < 1.25) & ((row + t["snap"] + pair) % 2 == 0)
    arc_power = arc * go * (.31 + .35 * crack) * (.55 if t["fast"] else 1.) + t["spark"] + ((time >= 0) & (time < 2.2)) * .82
    wobble = t["low"] * (1 - .65 * kick)
    thick = .25 + .09 * pressure + .22 * wobble * go + .09 * over
    radius = np.where(supply, thick, 0.) + .29 * surge * go
    radius = np.maximum(radius, .76 * np.minimum(1., arc_power * 1.6))
    flicker = .76 + .24 * np.sin(t["rate"] * t["phase"] + t["angle"])
    straw = supply * flicker * (.38 + .31 * pressure + .10 * over) * np.where(row < 4, 1., .72)
    red = go * surge * (.65 + .46 * kick) + .35 * wobble * supply
    palette = (straw[:, None] * c["glass"] + red[:, None] * c["hot"] + arc_power[:, None] * c["arc"]).astype(np.float32)
    cell, d = t["cell"], t["d"]
    # Gaps in the glass stay black, even in overload.
    show = np.flatnonzero(d < np.minimum(radius, .87)[cell])
    rgb[t["idx"][show]] += palette[cell[show]]
    pin, right, top, front, diagonal = t["panel"]
    fuse = (right ^ top) == bool((t["snap"] + reverse) % 2)
    wire = (front | (over > .5)) & (diagonal | (over > .6))
    blue = wire & fuse & (top | front) & (diagonal | front)
    foot = wire & ~fuse & (~top | front)
    rgb[pin[blue]] += c["arc"] * go * (.14 + (.18 if t["fast"] else .46) * crack + .08 * over)
    rgb[pin[foot]] += c["hot"] * go * (.18 + .82 * kick + .23 * over)
    build = .2 + .8 * min(1., max(0., s.togo / 8))
    gate = max(s.light, .92 if t["relay"] < 1.5 else 0.)
    rgb *= alive * gate * build * (.81 + .19 * over) * (1 - .23 * h.level)

    # Rap syllables bridge failed sockets with a live tungsten coil. A long vowel
    # draws out two glowing shoulders, and the quietest line curls back to socket 3.
    if h.note:
        loc = round(5 * h.pitch)
        t["last"] = ((t["last"] // N + (3 if reverse else 1)) % 4) * N + loc
    centre = 3 if t["loss"] > .54 else t["last"]
    t["talk"][centre] = max(t["talk"][centre], .31 + .68 * h.level, float(h.note))
    if pair and go > .55:
        t["talk"][(centre + 14) % 28] = .56 * t["talk"][centre]
    heat = np.maximum(t["talk"], .65 * np.maximum(np.roll(t["talk"], 1), np.roll(t["talk"], -1)))
    front_end = np.searchsorted(cell, 4 * N)
    power = heat[cell[:front_end]]
    j = np.flatnonzero((power > .07) & (d[:front_end] < .56 + .51 * power))
    pix = t["idx"][j]
    rgb[pix] *= .09
    rgb[pix] += (c["hot"] + (d[j] < .42)[:, None] * c["core"]) * (1.22 * power[j] * alive * max(gate, s.hero_light) * (.4 + .6 * build))[:, None]
