"""A flywheel that stores a city's power: a steel drum stands in a black case on two rings of cold violet magnets.
One white mark on its rim comes round and round, and the bass smears it to a band. The gap at each end is a hair of
light that must not close. On the drop it closes: the rim kisses the case and orange grit sprays off flat, all the way
round. Every kick after that is another touch, and each snare splits the drum. On the second drop the wheel falls on
its side and spins face-on to the crowd, throwing its grit round the front square.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Energie", "artist": "Misanthrop/Phace", "bpm": 172, "seconds": 340}
SWATCHES = {"steel": "#4f86b8", "violet": "#4a10ff", "mark": "#f2f7ff", "grit": "#ff5a08", "spark": "#ffc060"}


def setup(cube):
    at = Place(cube)
    # Two ways for the wheel to stand: (along its axle, angle round it). 0.25 is the front, or the top.
    upright = at.y.astype(np.float32), at.around.astype(np.float32)
    fallen = at.z.astype(np.float32), (np.arctan2(at.y, at.x) / (2 * np.pi) % 1).astype(np.float32)
    return {"hero": Hero("bass", 60, 260), "score": Score(), "at": at, "ways": (upright, fallen),
            "spin": 0.0, "coil": 0.0, "lean": 0.0, "smear": 0.03, "gap": 0.2, "load": 0.0,
            "touch": [], "count": 0, "split": 9.0, "wait": 9.0}


def render(f, rgb):
    m, c, dt = f.state, f.colour, f.dt
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    if f.discontinuity:
        m["touch"].clear()
        m["split"] = 9.0
    b = dt / s.span
    ear, storm, drive = s.ear, s.storm, s.drive
    alive = min(1.0, 3 * f.energy)
    near = np.clip(s.togo / 8, 0, 1)  # 1, then 0 as the drop comes
    m["load"] += (max(drive, storm) - m["load"]) * (1 - np.exp(-b / 1.5))
    load = m["load"]
    down = s.drops >= 2 and s.since < 900
    axle, angle = m["ways"][1 if down else 0]
    # Later in a drop the two halves of the drum turn against each other
    counter = storm > 0.5 and s.scene % 3 == 2
    way = np.where(axle > 0, 1.0, -1.0).astype(np.float32) if counter else 1.0

    m["spin"] += b * (0.10 + 0.13 * load + 0.07 * storm + 0.05 * (1 - near))
    m["coil"] += b * 0.03
    m["lean"] += b * (0.06 + 0.10 * storm)
    m["split"] += b
    m["wait"] += b
    goal = 0.03 + 0.03 * load + (0.02 + 0.10 * h.level) * load * near
    m["smear"] += (goal - m["smear"]) * (1 - np.exp(-b / 0.25))
    # The gap: wide at rest, a hair before the drop, shut in it
    shut = 0.26 - 0.10 * load - 0.10 * (1 - near) - 0.12 * storm
    m["gap"] += (shut - m["gap"]) * (1 - np.exp(-b / 0.2))
    wobble = (0.03 + 0.10 * storm) * np.cos(2 * np.pi * (angle - m["lean"])) * np.sign(axle)
    end = 1 - m["gap"] + wobble  # where the drum stops, along the axle
    far = np.abs(axle)
    drum = np.clip((end - far) * 25, 0, 1)
    case = 1 - drum

    # --- the magnets that hold it up: cold coils in both rings, with the drum's shadow turning in them
    coil = ((angle * 8 - m["coil"] * 8) % 1 < 0.22 - 0.10 * storm) * (far > 0.9)
    rgb += c["violet"] * (coil * alive * (0.60 - 0.25 * storm) * (0.45 + 0.55 * near))[:, None]
    # and the hair of light in the gap
    hair = np.clip(1.4 - np.abs(far - end - 0.035) / 0.035, 0, 1) * (far < 0.97)
    rgb += c["violet"] * (hair * alive * 1.1)[:, None] + c["mark"] * (hair * alive * 0.25 * (1 - near))[:, None]

    # --- the drum: grooves cut in a spiral, so its turning can be read on every post
    turn = way * angle
    groove = (turn * 2 + axle * 1.1 - m["spin"] * 2) % 1
    cut = (groove < 0.17 + 0.12 * load * near) * (far < 0.86)
    rgb += c["steel"] * (cut * drum * alive * (0.16 + (0.30 + 0.45 * h.level) * load) * (0.25 + 0.75 * near))[:, None]

    # --- a snare splits it: a hot flat cut in the middle that opens to both ends in a beat
    if ear.snap and m["wait"] > 1.5 and drive > 0.4:
        m["split"], m["wait"] = 0.0, 0.0
    if m["split"] < 1.4:
        p = m["split"]
        cutline = np.clip(1.6 - np.abs(far - 0.9 * p) / 0.11, 0, 1) * (1 - p / 1.4)
        rgb += c["spark"] * (cutline * load * near * 0.95)[:, None]

    # --- a kick is a touch: grit flies off flat along the case, the way the drum turns
    if ear.kick and drive > 0.4 and s.since > 1:
        m["count"] += 1
        # touches land on the crowd's side, left and right, top and bottom in turn
        m["touch"] = m["touch"][-3:] + [[0.0, (0.13, 0.33)[m["count"] % 2], 1 if m["count"] % 4 < 2 else -1]]
    grit = np.zeros(g.n, np.float32)
    for one in m["touch"]:
        one[0] += b
        p = one[0]
        if p > 1.6:
            continue
        ahead = (way * (angle - one[1])) % 1
        reach = 0.08 + 0.34 * (1 - np.exp(-1.6 * p))
        side = axle * one[2] > 0
        flying = (ahead < reach) * (g.grain < 1.05 - 0.7 * ahead / reach) * np.clip(1.2 - p / 1.4, 0, 1)
        grit = np.maximum(grit, flying * side)
    m["touch"] = [one for one in m["touch"] if one[0] < 1.6]
    rgb += c["grit"] * (grit * (far > 0.86) * load * near * (0.55 + 0.45 * storm))[:, None]
    # while it leans on the case it grinds there without a break
    if storm > 0.02:
        bite = np.clip((wobble - 0.03) * 30, 0, 1) * (far > 0.86)
        streak = ((angle * 24 - m["spin"] * 24 + 5 * g.grain) % 1 < 0.28)
        rgb += c["grit"] * (bite * streak * storm * (0.45 + 0.5 * ear.rumble))[:, None]

    # --- the drop: the hair shuts, and one flat sheet of grit runs both ways round from the crowd
    if s.since < 6:
        gone = np.abs((angle - 0.25 + 0.5) % 1 - 0.5) * 2
        sheet = np.clip((s.since * 1.6 - gone) * 12, 0, 1) * np.clip(1.25 - s.since / 5, 0, 1)
        keep = g.grain < 1.1 - 0.13 * s.since
        rgb += c["grit"] * (sheet * keep * (far > 0.84))[:, None]
        rgb += c["spark"] * (np.clip(1 - np.abs(s.since * 1.6 - gone) / 0.12, 0, 1) * (far > 0.84))[:, None]

    rgb *= s.light
    # --- the white mark, always the brightest thing. Hard in front, smeared behind.
    tail = (m["spin"] - turn) % 1
    if storm > 0.5 and s.scene % 3 == 1:
        tail = np.minimum(tail, (tail + 0.5) % 1) * 1.6  # two shorter marks
    w = m["smear"]
    mark = (tail < w) * (1 - 0.75 * tail / w)
    rgb *= (1 - 0.7 * mark)[:, None]
    rgb += c["mark"] * (mark * alive * s.hero_light * (0.75 + 0.35 * h.level))[:, None]
