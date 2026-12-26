"""A tug holding a loose tanker in a gale.

A stubby orange boat digs in at the front left corner. A taut white hawser runs from it along the
floor and up over the roof to a black hull on the right, as big as a face, that only shows by its red
lead and its row of deck lamps. The bass is in the line: it hums and splits into more and shorter
loops as the growl opens up, and each growl drags the hull an inch further across the front, until
the tug heaves it back. Kicks are the tug's engine, snares are seas breaking up the hull's side. The
drop snaps the line. The cable whips round the frame, roof then floor, and the wall swings in across
the front, red, heeling, with the tug running to and fro underneath it.
"""
import numpy as np
from cube_dance.program import Knob
from cube_dance.songkit import TAU, Hero, Place, Score

API = 1
SONG = {"title": "Interrogate", "artist": "KOAN Sound", "bpm": 130.0, "seconds": 197}
SWATCHES = {"tug": "#ff6a00", "line": "#fff6e6", "sea": "#0e7f96", "foam": "#8fe6ee",
            "lead": "#c4140a", "deck": "#ffd27a"}
KNOBS = {"gale": Knob(1.0, 0.2, 1.5), "strain": Knob(1.0, 0.4, 1.4)}
REST = 0.66  # where the hull's side lies when the tug is winning


def setup(cube):
    at = Place(cube)
    x, y, z = at.x, at.y, at.z
    front = z > 0.6
    # Two ways from the boat to the ship: along the floor, and up and over the roof
    low = front & (y < -0.68)
    high = front & ((y > 0.68) | (x < -0.68))
    u = np.zeros(cube.n, np.float32)
    u[low] = (x[low] + 1) / 2
    u[high] = np.where(y[high] > 0.68, 0.5 + (x[high] + 1) / 4, (y[high] + 1) / 4)
    thin = np.maximum(np.abs(y), np.abs(x)) > 0.84  # the outside bars only
    return {
        "hero": Hero("bass", 45, 240), "score": Score(), "at": at, "front": front,
        "face": np.where(front, 1.0, 0.5).astype(np.float32), "low": low, "high": high, "u": u, "thin": thin,
        "slant": (0.9 * at.around * 4 + 0.55 * y).astype(np.float32),
        "lamp": (np.abs(y - 0.86) < 0.16) & (np.sin((x + 1.3 * z) * 15) > 0.45),
        "from_tug": np.sqrt(np.square((x + 1) / 1.0) + np.square(y + 1) + np.square((z - 1) * 0.6)).astype(np.float32),
        "loud": 0.0, "most": 0.36, "full": 0.0, "hull": REST, "pull": 0.0, "loops": 2.0, "hum": 0.0,
        "blow": 0.0, "burst": 9.0, "heave": 0.0, "q": 0.0, "lash": 99.0, "shut": 0.0, "act": 0, "tugx": -0.86,
    }


def render(f, rgb):
    v, c = f.state, f.colour
    h, g = v["hero"], v["at"]
    s = v["score"].follow(f, h)
    ear, x, y, z = s.ear, g.x, g.y, g.z
    beats = f.dt / s.span
    way = -1 if f.reverse else 1
    if f.discontinuity:
        v.update(hull=REST, pull=0.0, lash=99.0, burst=9.0, shut=0.0, heave=0.0)

    def ease(name, to, up, down=None):
        v[name] += (to - v[name]) * (1 - np.exp(-beats / (up if to > v[name] else down or up)))

    wave = f.audio.wave
    now = float(np.sqrt(np.square(np.asarray(wave)).mean())) if wave is not None and len(wave) else f.energy * 0.4
    v["loud"] += (now - v["loud"]) * (1 - np.exp(-f.dt / 0.5))
    v["most"] = max(v["loud"], v["most"] * np.exp(-f.dt / 240), 0.36)
    alive = min(1.0, 4 * f.energy)
    loose = s.drops > 0
    goal = float(np.clip((v["loud"] / v["most"] - (0.35 if loose else 0.50)) / 0.32, 0, 1))
    ease("full", max(goal, float(s.since < 16)) * alive, 0.5, 2.0)
    if s.drop:
        v["full"], v["lash"], v["burst"] = 1.0, 0.0, 0.0
    full = v["full"]
    ease("shut", float(s.togo < 6 and s.since > 20), 1.0, 0.05)
    calm_sea = 1 - 0.9 * v["shut"]
    v["q"] += beats
    if ear.beat:
        v["q"] += (np.round(v["q"]) - v["q"]) * 0.5
    q = v["q"]

    # --- the strain ---------------------------------------------------------------------
    if h.note:
        v["pull"] = min(0.95, v["pull"] + 0.05 + 0.05 * full)  # it gives an inch
    act = int(q // 16)
    if act != v["act"]:
        v["act"], v["heave"] = act, 1.0  # and the boat takes it all back
        v["pull"] = 0.0
    v["heave"] *= np.exp(-beats / 1.5)
    v["blow"] = 1.0 if ear.kick else v["blow"] * np.exp(-beats / 0.45)
    v["burst"] = 0.0 if ear.snap and v["burst"] > 0.8 else v["burst"] + beats
    ease("loops", 2 + 6 * h.pitch, 0.25)
    ease("hum", h.level * (0.45 + 0.55 * full), 0.06, 0.35)
    ease("hull", REST - v["pull"], 0.12, 0.8)
    v["lash"] += beats
    v["tugx"] = -0.86 if not loose else v["tugx"] + (0.62 * np.sin(q * TAU / 16) - 0.24 - v["tugx"]) * (1 - np.exp(-beats / 0.5))

    # --- where the hull is ----------------------------------------------------------------
    if loose:
        # Free, it swings on its own: square on to the crowd first, then to and fro
        swing = np.pi / 2 * min(1.0, s.since / 1.5) if s.since < 8 else np.pi / 2 + 1.05 * np.sin((s.since - 8) * TAU / 16)
        side = x * np.cos(swing) + z * np.sin(swing) - 0.52
        heel = 0.34 * np.sin(q * TAU / 8) + 0.05 * v["blow"]
        water = 0.30 + heel * (x if abs(np.sin(swing)) > 0.6 else z)
    else:
        side = x - v["hull"]
        water = -0.10 + 0.05 * np.sin(q * TAU / 8) + 0.16 * v["blow"] * full
    ship = np.clip(side * 18, 0, 1)
    red = ship * np.clip((water - y) * 14, 0, 1)
    plates = 0.62 + 0.38 * (np.sin(9 * (x - z) + 0.6) > -0.2)  # seams, so it reads as steel
    edge = np.clip(1.4 - np.abs(side) / 0.05, 0, 1)
    paint = [(c["lead"], red * plates * v["face"] * (0.24 + 0.42 * full + 0.38 * v["blow"] * full) * alive * calm_sea),
             (c["deck"], ship * v["lamp"] * v["face"] * (0.30 + 0.6 * ear.crack * full) * alive * calm_sea),
             (c["foam"], edge * v["face"] * (0.25 + 0.5 * full) * alive * calm_sea)]

    # --- the gale: slanting spray, and the hull is a hole in it --------------------------------
    blown = v["slant"] * (3.0 + g.lane) + g.lane * 7 + way * q * (0.30 + 0.45 * full)
    streak = np.clip((np.sin(blown * TAU * 0.5) - 0.80 + 0.45 * full) * 6, 0, 1)
    open_sea = (1 - ship) * v["face"]
    paint.append((c["sea"], open_sea * streak * (0.10 + 0.72 * full + 0.28 * ear.rumble * full) * f.knob["gale"] * alive * calm_sea))
    if v["burst"] < 2.5:  # a sea breaks up the side of the hull
        up = -1.0 + 2.4 * (1 - np.exp(-v["burst"] / 0.35))
        near = np.clip(1.3 - np.abs(side) / (0.18 + 0.20 * full), 0, 1)
        paint.append((c["foam"], near * np.clip((up - y) * 8, 0, 1) * np.exp(-v["burst"] / 0.6)
                      * (0.25 + 0.85 * full) * v["face"] * alive * calm_sea))

    # --- the boat -----------------------------------------------------------------------------
    if loose:
        gap = np.maximum(np.abs(x - v["tugx"]) / 0.30, np.where(v["low"], 0.0, 9.0))
        boat = np.clip((1.0 + 0.35 * v["blow"] - gap) * 7, 0, 1)
    else:
        size = 0.50 + (0.55 * v["blow"] * (0.25 + 0.75 * full) + 0.5 * v["heave"] * full)
        boat = np.clip((size - v["from_tug"]) * 9, 0, 1) * v["front"]
    digs = (0.55 + 0.5 * v["blow"]) * alive * (1 - 0.7 * v["shut"])

    rgb += np.stack([w for _, w in paint], 1).astype(np.float32) @ np.array([k for k, _ in paint], np.float32)
    rgb *= (1 - boat)[:, None]
    rgb += c["tug"] * (boat * digs)[:, None]
    rgb *= s.light

    # --- the line, on top ---------------------------------------------------------------------
    u, strain = v["u"], f.knob["strain"] * alive * s.hero_light
    if not loose:
        cable = np.zeros(g.n, np.float32)
        beat = 0.5 + 0.5 * np.cos(q * TAU * 2)
        for where, loops in ((v["low"], v["loops"]), (v["high"], 1.7 * v["loops"])):
            belly = np.abs(np.sin(np.pi * loops * u))  # still at the knots, wide in between
            core = v["thin"] * (0.14 + 0.30 * v["shut"])
            wide = np.clip((belly * (0.55 + 0.75 * v["hum"]) - (0.62 if full < 0.3 else 0.50)) * 5, 0, 1)
            cable += where * (core + wide * v["hum"] * (0.55 + 0.45 * beat))
        cable *= (1 - ship) * (1 - boat)
        rgb *= (1 - 0.7 * np.clip(cable, 0, 1))[:, None]
        rgb += c["line"] * (cable * (0.75 + 0.45 * full) * strain)[:, None]
    else:
        # Snapped. A lap in two beats, roof then floor, and again whenever the bass cracks it.
        if v["lash"] > 8 and h.note and full > 0.25:
            v["lash"] = 0.0
        if v["lash"] < 7:
            laps = v["lash"] / 2
            head = (0.25 + way * laps) % 1.0  # starts at the front
            behind = (head - g.around) * way % 1.0
            tail = np.exp(-behind / 0.13) * np.clip((laps - behind) * 40, 0, 1)
            roof = np.where(int(laps) % 2 == 0, y > 0.62, y < -0.62) | (np.abs(np.abs(x) - 0.86) < 0.2) & (behind < 0.10)
            whip = tail * roof * np.exp(-v["lash"] / 6)
            rgb *= (1 - 0.8 * whip)[:, None]
            rgb += c["line"] * (whip * 1.2 * strain)[:, None]
        # The loose end still hangs from the roof and twitches with every growl
        reach = 0.95 - 1.1 * v["hum"]
        end = v["front"] * (np.abs(x + 0.86) < 0.2) * v["thin"] * (y > reach)
        rgb += c["line"] * (end * (0.25 + 0.75 * v["hum"]) * strain)[:, None]
