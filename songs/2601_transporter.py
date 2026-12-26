"""A parcel sent by fax machine. A planked tangerine crate is fed down through a hard white reading
bar on one post and shaved away a line at a time, while the same lines chatter out of a printer on the other
post in smeared purple-grey and stack up into a crate again. Kicks lurch the feed, snares fire the reading
lamp and send the scanned line across the front rails, and each note of the tune is one white line that goes
in on the left and is slapped onto the copy on the right. In the breakdown the paper jams with half a
box on each side. The drop is a crate as big as the whole cube going under one bar, then crate after crate:
one way, back the other way, both posts at once, and at the end the copies come out full tangerine.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Transporter", "artist": "Logistics", "bpm": 176.0, "seconds": 312}
SWATCHES = {"crate": "#ff6a08", "toner": "#9a7cf0", "lamp": "#f4f8ff"}
LINES = 14  # scan lines in a crate


def setup(cube):
    g = Place(cube)
    left, front = g.x < -0.3, g.z > 0
    tall, low = (g.y + 0.72) / 1.72, (g.y + 1.0) / 1.72
    half, foot = g.y - 0.04, (g.y + 1.0) / 0.96
    right = g.x > 0.3
    ways = [(left, right, tall, low), (right, left, tall, low), (left | right, left | right, half, foot),
            (np.where(front, left, right), np.where(front, right, left), tall, low)]
    ways = [(a.astype(np.float32), b.astype(np.float32), u.astype(np.float32), v.astype(np.float32)) for a, b, u, v in ways]
    return {"hero": Hero("lead", 300, 1100), "score": Score(), "at": g, "ways": ways,
            "near": np.where(front, 1.0, 0.6).astype(np.float32),
            "late": np.where(front, 0.0, 0.5).astype(np.float32),
            "rail": (front & (np.abs(g.y) > 0.7)).astype(np.float32),
            "plank": (np.abs((g.y * 4.5) % 1.0 - 0.5) < np.where(front, 0.34, 0.13)).astype(np.float32),
            "feed": 0.0, "crates": 0, "lines": [], "sent": [], "jam": 0.0, "shake": 0.0, "lamp": 0.0, "mode": 0}


def render(f, rgb):
    m, c = f.state, f.colour
    h, g = m["hero"], m["at"]
    s = m["score"].follow(f, h)
    ear, dt, beats = s.ear, f.dt, f.dt / s.span
    if f.discontinuity:
        m["lines"].clear(), m["sent"].clear()
        m.update(crates=0, jam=0.0)
    alive = 0.3 + 0.7 * min(1.0, 3 * f.energy)
    hot = s.drive
    big = s.since < 900 and s.storm > 0.5
    m["mode"] = s.scene % 4 if big else 0
    if s.drop:
        m["feed"], m["crates"] = 0.0, 0
        m["lines"].clear()
    # The paper jams a while after the drums go, with the crate half way through
    jam = s.calm > 4 and s.opened > 8
    m["jam"] += (jam - m["jam"]) * (1 - float(np.exp(-beats / 1.5)))
    m["lamp"] = 1.0 if ear.snap or s.drop else m["lamp"] * float(np.exp(-beats / 0.45))
    if ear.beat or h.note:
        m["shake"] = 1.0 if m["shake"] <= 0 else -1.0
    m["shake"] *= float(np.exp(-beats / 0.6))
    pace = 1 / 4 if big else 1 / 8 if hot > 0.5 else 1 / 16
    before = m["feed"]
    m["feed"] += beats * pace
    if jam and before % 1 <= 0.5 < m["feed"] % 1 + (m["feed"] // 1 > before // 1):
        m["feed"] = before
    if int(m["feed"]) > int(before):
        m["crates"] += 1
    way_in, way_out, u, v = m["ways"][m["mode"]]
    # It moves a line at a time with a snap, never smoothly
    clock = (m["feed"] + m["late"] * (1 - m["jam"])) % 1.0
    step = clock * (LINES + 3)
    done = np.minimum((np.floor(step) + np.minimum(1, (step % 1) * 4)) / LINES, 1.0)
    enter = np.clip((clock * (LINES + 3) - LINES) / 2.5, 0, 1)  # the next crate slides in at the end
    lurch = 0.07 * ear.thump * hot + 0.05 * m["shake"] * m["jam"]
    near = m["near"]

    # --- the crate going in: its top sinks to the bar
    solid = ((u > 0.0) & ((u < 1.0 - done + lurch) | (enter > 0) & (u > 1.02 - enter))) * way_in
    wood = solid * (0.08 + 0.92 * m["plank"]) * near * (0.42 + 0.33 * ear.rumble + 0.25 * ear.thump * hot)
    lid = np.clip(1.5 - np.abs(u - (1.0 - done + lurch)) / 0.035, 0, 1) * way_in * (done < 0.98)
    orange = wood + 0.7 * lid * near

    # --- the copy coming out: lines drop from the printer onto the stack, a bit smeared
    fid = float(np.clip((m["crates"] - 3) / 5, 0, 1)) if s.drops >= 2 else 0.0
    tone = c["toner"] + (c["crate"] - c["toner"]) * fid
    smear = 1 - (1 - fid) * 0.65 * (g.grain > 0.62)
    stack = ((v < done - 0.4 * lurch) & (enter < 0.9)) * way_out
    copy = stack * (0.08 + 0.92 * m["plank"]) * smear * near * (0.45 + 0.3 * ear.rumble + 0.25 * ear.crack * hot)
    fall = (v * 5 + m["feed"] * (LINES + 3) * 0.5) % 1.0
    chatter = (fall < 0.3) * (v > done) * (v < 1.0) * way_out * (1 - m["jam"])
    purple = copy + chatter * smear * near * (0.22 + 0.4 * ear.air)

    # --- the reading bar and the printer's slot, always there
    bar = np.clip(1.6 - np.abs(u) / 0.045, 0, 1) * way_in + 0.6 * np.clip(1.6 - np.abs(v - 1.0) / 0.035, 0, 1) * way_out
    glow = 0.45 + 0.55 * m["lamp"] * hot + 0.2 * m["jam"] * (ear.beats % 2)
    white = bar * glow * near

    # --- each snare sends the line it read across the front rails, orange in and purple out
    flip = -1 if m["mode"] == 1 else 1
    if ear.snap and hot > 0.3:
        m["sent"] = m["sent"][-2:] + [0.0]
    m["sent"] = [a + beats for a in m["sent"] if a < 1.3]
    for a in m["sent"]:
        lag = (-1.1 + 2.6 * a) - g.x * flip
        dash = ((lag > 0) & (lag < 0.75)) * m["rail"] * (1 - 0.6 * np.clip(lag / 0.75, 0, 1))
        mix = np.clip(0.5 + 0.8 * g.x * flip, 0, 1)
        orange = orange + dash * hot * (1 - mix)
        purple = purple + dash * hot * mix

    # --- the drop: the whole cube is one crate, and one bar takes it away
    orange, purple, white = orange * alive, purple * alive, white * alive
    if s.since < 4.3:
        level = 1.15 - 2.4 * s.since / 4.2
        above = g.y > level
        orange = orange * above + ~above * (0.06 + 0.94 * m["plank"]) * (0.8 + 0.2 * ear.thump)
        purple, white = purple * above, white * above + np.clip(1.6 - np.abs(g.y - level) / 0.06, 0, 1)
    held = float(np.clip(s.togo / 10, 0.2, 1.0)) if s.togo < 10 else 1.0
    dim = float((1 - 0.35 * h.shine) * s.light * held)
    orange, purple, white = orange * dim, purple * dim, white * dim

    # --- the tune: a white line goes in at the note's height and is stuck on the copy
    if h.note:
        m["lines"] = m["lines"][-3:] + [[0.0, -0.75 + 1.5 * float(np.clip(h.pitch, 0, 1))]]
    for line in m["lines"]:
        line[0] += beats
        a = line[0]
        there = np.clip((a - 0.25) * 8, 0, 1)
        thick = np.clip(1.6 - np.abs(g.y - line[1]) / 0.07, 0, 1) * near
        into, onto = float(np.exp(-a / 0.35) * s.hero_light), float(there * np.exp(-a / 1.1) * s.hero_light)
        white = white + thick * (way_in * into + way_out * onto)
    m["lines"] = [x for x in m["lines"] if x[0] < 4]
    for k in range(3):
        rgb[:, k] += orange * float(c["crate"][k]) + purple * float(tone[k]) + white * float(c["lamp"][k])
