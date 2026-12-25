"""The cube is vacuum-packed. The bass is a thumb pushing into tight plastic: a hard black dent opens on a
corner, deeper as the growl opens, and the stressed film round it shows pink, yellow and blue bands like plastic between polarisers. A snare
makes it let go and it pops back, with one white ring running away through the skin.

Intro: one strip of bubble wrap on a dark frame, and each hit bursts a blister. New strips are added as it goes.
Breakdown: loose cling film, one thin fold sliding through the air, then drawn in tight round a corner.
First drop: two thumbs trade blows across the cube; then the plastic is pulled out along the edges like gum and
snaps back; then whole patches of wrap burst. Second drop: a roll of film winds round the cube on the skew while
the thumb tears bites out of it, and the pulls come from both ends at once.
"""
import numpy as np

from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score, inside, skin, slab, turned

API = 1
SONG = {"title": "Phace & Rawtekk - Stretch Pack (Rockwell Remix)", "artist": "", "bpm": 175, "seconds": 270}
SWATCHES = {"film": "#bdf4ff", "pink": "#ff1470", "acid": "#ffd000", "petrol": "#0a4cff", "air": "#1690c8"}
KNOBS = {"stretch": Knob(1.0, 0.5, 1.5), "bubbles": Knob(1.0, 0, 1.5)}
PADS = {"pop": Pad("fire", "film"), "press": Pad("hold", "pink")}
CELLS = 7                                     # blisters along an edge
ROW = (0, 3, 6, 9, 1, 5, 8, 11, 2, 4, 7, 10)  # the order strips of wrap are laid on the frame


# Strain colours from the lip of the dent outwards. They repeat, fainter, as they do in real plastic
STRAIN = (("film", 1.0), ("pink", 1.0), ("acid", 0.8), ("petrol", 1.0), ("pink", 0.6), ("petrol", 0.65))


def setup(cube):
    at = Place(cube)
    pts = cube.xyz.astype(np.float32)
    # how far along its own edge each light is, 0 to 1
    flat = np.abs(np.stack((at.x, at.y, at.z), 1))
    along = np.take_along_axis(cube.xyz01, flat.argmin(1)[:, None], 1)[:, 0]
    cell = np.minimum((along * CELLS).astype(int), CELLS - 1)
    dome = np.abs(along * CELLS % 1.0 - 0.5) * 2           # 0 mid-blister, 1 in the seam
    corners = np.asarray(cube.corner_xyz, np.float32)
    far = [np.linalg.norm(pts - c, axis=1) for c in corners]
    # pulls: from each corner, distance along the three edges that leave it
    pull = []
    for c in range(8):
        d = np.full(cube.n, 9.0, np.float32)
        for bit in (4, 2, 1):
            idx, way = cube.route(c, c ^ bit)
            d[idx] = np.minimum(d[idx], way)
        pull.append(d)
    return {"hero": Hero("bass", 60, 420), "score": Score(), "at": at, "pts": pts, "along": along,
            "blister": at.edge * CELLS + cell, "dome": dome, "far": far, "pull": pull, "rng": cube.rng,
            "full": np.ones(12 * CELLS, np.float32), "burst": np.full(12 * CELLS, 9.0, np.float32),
            "edge_of": np.repeat(np.arange(12), CELLS), "order": np.array(ROW),
            "rank": np.argsort(ROW), "thumb": 0, "deep": 0.0, "speed": 0.0, "pops": [], "turn": 0.0,
            "slack": 0.0, "hits": 0, "snap": 9.0, "let": 9.0, "acts": 0, "low": 0.0, "clock": 0.0}


def fringes(far, r, tight, c, rgb, gain, orders):
    """A black dent of radius r with hard bands of strain colour round it."""
    d = (far - r) / tight
    for i, (name, g) in enumerate(STRAIN[:orders]):
        band = np.clip((0.40 - np.abs(d - 0.5 - i)) * 9, 0, 1)
        rgb += (band * g * gain)[:, None] * c[name]


def render(f, rgb):
    q, c, k = f.state, f.colour, f.knob
    h, g, far = q["hero"], q["at"], q["far"]
    s = q["score"].follow(f, h)
    ear, beats = s.ear, f.dt / s.span
    way = 0 if f.freeze else -1 if f.reverse else 1
    alive = min(1.0, 3 * f.energy)
    if f.discontinuity:
        q["pops"].clear()
        q["full"][:], q["burst"][:] = 1, 9
        q.update(deep=0.0, speed=0.0, hits=0, snap=9.0, acts=0, low=0.0, clock=0.0)
    # A long chorus is reported again every phrase. Only a drop out of a lighter stretch is a new act.
    big = s.drop and q["low"] < 0.75
    if big:
        q["acts"] += 1
        q["clock"], q["low"] = 0.0, 1.0
    q["low"] = min(q["low"], s.storm)
    q["clock"] += beats
    part, storm, second = int(q["clock"] // 32), s.storm, q["acts"] >= 2
    calm = float(np.clip(s.calm / 6, 0, 1)) * (1 - storm)
    scene = ((part + 3) % 4 if second else part % 3) if storm > 0.4 else -1
    q["turn"] += way * beats * (0.03 + 0.09 * storm)
    q["snap"] = 0.0 if big or f.pad["pop"].pressed else q["snap"] + beats

    # --- the thumb: a sprung dent, so it overshoots and wobbles as it comes back ---------------
    # The bass pushes, deeper as it opens up. A snare, or a new note, makes it let go and move on.
    q["let"] += beats
    go = q["let"] > 1.6 and (ear.snap and q["deep"] > 0.3 or h.note)
    if go:
        q["let"] = 0.0
    pressed = h.level * (h.on or h.level > 0.5) * (0.45 + 0.65 * h.pitch) * (q["let"] > 0.15)
    pressed = max(pressed, float(f.pad["press"].held))
    if ear.kick:                              # a kick leans on it
        q["speed"] += 3.5 * (q["deep"] > 0.1)
    if go or s.drop:
        if q["deep"] > 0.12:
            q["pops"] = q["pops"][-2:] + [[0.0, q["thumb"]]]
        q["deep"] = q["speed"] = 0.0
        q["thumb"] = q["thumb"] ^ (7 if ear.beats % 4 < 2 else (5, 6, 3)[ear.beats % 3])
    step = min(beats, 0.25) / 4
    for _ in range(4):
        q["speed"] += step * (190 * (pressed - q["deep"]) - 13 * q["speed"])
        q["deep"] += step * q["speed"]
    deep = float(np.clip(q["deep"], 0, 1.25))

    # --- bubble wrap: hits burst blisters, and a fresh sheet goes on when it's used up -------------
    if ear.beat and s.drive > 0.4:
        q["hits"] += 1
    strips = 12 if scene == 2 else min(5, 1 + q["hits"] // 32) if storm < 0.4 else 0
    on = q["rank"][q["edge_of"]] < strips
    q["burst"] += beats
    left = np.flatnonzero(on & (q["full"] > 0.5))
    if (ear.kick or ear.snap or ear.beat) and len(left):
        if scene == 2:                        # a patch: everything near one blister goes
            first = int(left[int(q["rng"].integers(len(left)))])
            gone = left[np.isin(left // CELLS, (first // CELLS, (first // CELLS + 1) % 12))]
        else:                                 # along the strips in order, one on each
            gone = np.array([left[left // CELLS == e][0] for e in np.unique(left // CELLS)])
            gone = gone[::2] if ear.beats % 2 else gone[-1::-2]
        q["full"][gone], q["burst"][gone] = 0, 0
    if len(left) == 0 or len(left) < 0.25 * on.sum():
        q["full"][on & (q["burst"] > 1.5)] = 1
    wrap = s.drive * alive * k["bubbles"] * (1 - 0.75 * h.shine * (storm < 0.4))
    if strips and wrap > 0.01:
        b, dome = q["blister"], q["dome"]
        whole = (q["full"] * on)[b]
        rim = np.clip((dome - 0.45) * 8, 0, 1) * (dome < 0.80)      # the blister's two shiny sides
        rgb += (whole * (dome < 0.80) * 0.28 * wrap)[:, None] * c["petrol"]
        rgb += (whole * rim * 0.85 * wrap)[:, None] * c["air"]
        old = (q["burst"] + 9 * ~on)[b]
        rgb += ((dome < 0.8) * np.exp(-old / 0.28) * 1.2 * wrap)[:, None] * c["film"]

    # --- loose film in the breakdown: a fold that slides, sags, and is drawn in tight ----------------
    if calm > 0.01:
        pull = float(np.clip(1 - s.togo / 32, 0, 1)) if s.togo < 90 else 0.0
        q["slack"] += way * beats * (0.05 + 0.10 * pull)
        t = q["slack"]
        p = turned(q["pts"], 0.7 * t, 0.9 + 0.25 * np.sin(0.8 * t), 0, (0, 0.9 * np.sin(1.1 * t), 0))
        sag = 0.16 * (1 - pull) * np.sin(3.1 * p[:, 0] + 2 * t) * np.cos(2.3 * p[:, 2] - 1.4 * t)
        d = np.abs(p[:, 1] + sag)
        lit = calm * alive * (1 - 0.5 * h.shine)
        rgb += (skin(d, 0.16) * 0.9 * lit)[:, None] * c["film"]
        rgb += (skin(d - 0.32, 0.09) * 0.8 * lit)[:, None] * c["petrol"]
        rgb += (skin(d - 0.54, 0.06) * 0.6 * lit)[:, None] * c["pink"]
        if pull > 0:                          # shrink wrap: a shell closing on the corner the thumb will leave
            rgb += (skin(far[q["thumb"]] - 3.6 * (1 - pull) - 0.25, 0.10) * pull * alive)[:, None] * c["acid"]

    # --- the drop's own plastic ------------------------------------------------------------------------
    if storm > 0.02:
        if scene == 3:                        # a roll of film wound round on the skew, biting tighter
            p = turned(q["pts"], q["turn"] * 3, 0.55, 0.35)
            lap = (np.arctan2(p[:, 2], p[:, 0]) / (2 * np.pi) + 0.75 * p[:, 1] - 1.5 * q["turn"]) % 1.0
            tape = np.clip((0.15 + 0.05 * ear.thump - np.abs(lap - 0.5)) * 30, 0, 1)
            seam = np.clip((0.03 - np.abs(np.abs(lap - 0.5) - 0.17)) * 90, 0, 1)
            rgb += (tape * 0.6 * storm)[:, None] * c["petrol"] + (seam * storm)[:, None] * c["film"]
        if scene == 1:                        # gum: pulled out of a corner along its edges, then let go
            ends = (q["thumb"], q["thumb"] ^ 7) if second else (q["thumb"],)
            for e in ends:
                d, reach = q["pull"][e], 0.98 * min(1.0, deep * k["stretch"])
                thin = np.clip((reach - d) * 25, 0, 1)
                rgb += (thin * 0.6 * storm)[:, None] * (c["pink"] * (1 - 0.6 * reach) + c["acid"] * 0.6 * reach)
                rgb += (np.clip(1.6 - np.abs(d - reach) / 0.05, 0, 1) * (reach > 0.08) * storm)[:, None] * c["film"]
    rgb *= s.light

    # --- the hero: the dent. It eats what's under it, and wears its strain on the outside ----------------
    show = s.hero_light * alive * (1 if storm > 0.4 else 0.75)
    if deep > 0.05 and scene != 1:
        r = (0.25 + (0.95 if storm > 0.4 else 0.55) * deep) * k["stretch"] * f.size
        bands = 6 if storm > 0.4 else 4
        tight = (0.30 if storm > 0.4 else 0.24) - 0.11 * h.pitch         # the more the bass opens, the finer the strain
        for e in ((q["thumb"], q["thumb"] ^ 7) if scene == 0 and second else (q["thumb"],)):
            rgb *= (1 - inside(far[e] - r - bands * tight, 0.03))[:, None]
            fringes(far[e], r, tight, c, rgb, show * min(1.0, 1.6 * deep), bands)
    # let go: one white ring runs off through the skin
    for pop in q["pops"]:
        pop[0] += beats
        ring = skin(far[pop[1]] - 0.3 - 2.2 * pop[0], 0.15)
        rgb += (ring * np.clip(1.3 - pop[0] / 1.3, 0, 1) * show * (0.35 + 0.65 * storm))[:, None] * c["film"]
    q["pops"] = [p for p in q["pops"] if p[0] < 1.6]

    # --- the drop: the pack bursts. Every edge splits in the middle and the torn ends whip to the corners
    if q["snap"] < 4:
        gap = min(1.0, q["snap"] / 2.0) ** 0.7
        tear = 1 - g.arm                      # 0 mid-edge, 1 in the corner
        if q["snap"] < 2:
            rgb *= 0.12                       # nothing else shows while it tears
        lip = np.clip(1.5 - np.abs(tear - gap) / 0.06, 0, 1) * np.clip(2 - q["snap"], 0, 1)
        hot = np.clip(1.5 - np.abs(tear - gap - 0.16) / 0.07, 0, 1) * np.clip(2 - q["snap"], 0, 1)
        rgb += lip[:, None] * c["film"] + hot[:, None] * c["pink"]
        rest = (tear > gap + 0.26) * np.clip(2 - q["snap"], 0, 1)
        rgb += (rest * 0.45)[:, None] * c["petrol"]
    f.light("press", c["pink"], 0.2 + 0.8 * min(1.0, deep))
