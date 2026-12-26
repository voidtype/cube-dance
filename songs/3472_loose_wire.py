"""A tower with no part touching another. Six ivory struts float in the frame, held apart only by the
striped wires strung round its corners. Each kick winds one wire a quarter turn and hauls a strut from one end of its
edge to the other, the snare makes them all jolt, and the wires go from slate blue to violet to a thin screaming white while the struts shiver and draw in.
Every sixteen bars or so a wire slips. The drop lets one go: a loose end races round the frame, the struts sail
out to full length, the whole tower lies down flat on the floor in a sigh of rose, and in four beats it
picks itself up. After that it stands loose and rosy, and is wound up and let go again every eight bars.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tension and Release v16 mixdown 2", "artist": "", "bpm": 124.0, "seconds": 402}
SWATCHES = {"ivory": "#ffe6b8", "slate": "#4a70a8", "violet": "#7a28ff", "scream": "#e8f0ff", "rose": "#ff3868"}


def setup(cube):
    at = Place(cube)
    p = np.stack((at.x, at.y, at.z), 1).astype(np.float32)
    axis = np.abs(p).argmin(axis=1)                             # which way this edge runs
    along = p[np.arange(cube.n), axis]
    x, y, z = p.T
    # Six struts: the four edges of the front, and the two back posts
    strut = np.full(cube.n, -1)
    strut[(axis == 1) & (z > 0)] = np.where(x[(axis == 1) & (z > 0)] < 0, 0, 2)
    strut[(axis == 0) & (z > 0)] = np.where(y[(axis == 0) & (z > 0)] > 0, 1, 3)
    strut[(axis == 1) & (z < 0)] = np.where(x[(axis == 1) & (z < 0)] < 0, 4, 5)
    post = np.abs(x) > np.abs(y)
    loop = np.where(post, np.where(x < 0, (y + 1) / 2, 2 + (1 - y) / 2),
                    np.where(y > 0, 1 + (x + 1) / 2, 3 + (1 - x) / 2)) % 4
    # Wires are wound in turn round the front; the back one goes with its twin
    wire = np.where(x < 0, np.where(y > 0, 1, 0), np.where(y > 0, 2, 3))
    out = np.abs(p - np.where(p >= 0, 1, -1)).sum(axis=1)       # how far along the wire from its corner
    return {"hero": Hero("stab"), "score": Score(), "along": along, "strut": strut, "y": y,
            "loop": loop.astype(np.float32), "wire": wire, "out": out.astype(np.float32), "ring": np.abs(z) > 0.8,
            "turn": np.zeros(4), "to": np.zeros(4), "hit": np.zeros(4), "count": 0, "tight": 0.0, "kick": 0.0, "snare": 0.0,
            "stab": 0.0, "slip": 99.0, "side": np.array([1.0, -1, -1, 1, -1, 1]), "place": np.zeros(6), "big": False, "t": 0.0, "last": 0, "scene": 0, "rosy": 0.0, "long": 0.5}


def ease(v):
    v = min(1.0, max(0.0, v))
    return v * v * (3 - 2 * v)


def slip_over(st):
    return not (st["big"] and st["slip"] < 16)


def render(f, rgb):
    st, c, dt = f.state, f.colour, f.dt
    h = st["hero"]
    s = st["score"].follow(f, h)
    ear, beats = s.ear, dt / s.span
    if f.discontinuity:
        st.update(slip=99.0, last=s.opened // 64, scene=s.scene, tight=0.0, rosy=0.0)
    alive = min(1.0, 4 * f.energy)
    st["t"] += beats
    st["slip"] += beats
    st["hit"] *= np.exp(-beats / 0.55)
    st["kick"] *= np.exp(-beats / 0.30)
    st["snare"] *= np.exp(-beats / 0.30)
    st["stab"] *= np.exp(-beats / 0.40)
    if ear.kick or ear.beat and s.drive > 0.7:
        if st["kick"] < 0.4:
            k = st["count"] % 4
            st["count"] += 1
            st["to"][k] += 0.5
            st["hit"][k] = 1.0
            st["side"][k] *= -1                                 # and its strut is hauled to the other end
            if k in (0, 2):
                st["side"][4 + k // 2] *= -1
        st["kick"] = 1.0
    if ear.snap:
        st["snare"] = 1.0
    if h.note:
        st["stab"] = 1.0
    st["turn"] += (st["to"] - st["turn"]) * (1 - np.exp(-beats / 0.25))
    kick, snare, drive = st["kick"], st["snare"], s.drive

    # How tight it is, and when it lets go
    storm = s.drops > 0 and s.storm > 0.5
    back = s.calm > 8 and ear.beat and ear.drive > 0.6 and s.opened > 16     # the beat is back: don't wait to be told
    if (s.drop or back) and slip_over(st):
        st.update(slip=0.0, big=True, tight=0.0, rosy=1.0, scene=s.scene, last=s.opened // 64)
    elif storm and s.scene != st["scene"] and s.since > 24 and slip_over(st):
        st.update(slip=0.0, big=True, tight=0.0, rosy=1.0, scene=s.scene)
    elif not storm and s.opened // 64 != st["last"]:
        st.update(slip=0.0, big=False, tight=0.0, rosy=0.5)
        st["last"] = s.opened // 64
    if drive < 0.5:
        goal = 0.25 + 0.75 * min(1.0, s.calm / 40)
    elif storm:
        goal = 0.75 * min(1.0, max(0.0, s.since % 32 - 8) / 24)
    else:
        goal = 0.15 + 0.85 * (s.opened % 64) / 64
    if s.togo < 8:
        goal = 1.0
    st["tight"] += (goal - st["tight"]) * (1 - np.exp(-beats / 2.0))
    st["rosy"] *= np.exp(-beats / 24)
    tight, slip, big = st["tight"], st["slip"], st["big"]
    loose = float(np.exp(-max(0.0, slip - (8 if big else 1)) / 3)) if slip < 40 else 0.0

    # The struts: shorter and harder as it winds up, sailing out when it goes
    want = 0.40 - 0.20 * tight + 0.08 * kick * drive + 0.06 * st["stab"]
    want = max(want, 1.05 * loose)
    st["long"] += (want - st["long"]) * (1 - np.exp(-beats / 0.12))
    one = np.arange(6)
    side = np.where(one % 2, 1, -1)
    st["place"] += (st["side"] - st["place"]) * (1 - np.exp(-beats / 0.45))
    room = max(0.0, 0.95 - st["long"]) * (1 - 0.35 * tight)
    slide = st["place"] * room + side * 0.12 * snare * drive
    slide = slide + 0.05 * tight**2 * np.sin(st["t"] * 2 * np.pi * 1.5 + 2.1 * one)      # the shiver
    k = st["strut"]
    part = (k >= 0) & (np.abs(st["along"] - slide[k]) < st["long"])
    shade = c["ivory"] * (1 - st["rosy"]) + c["rose"] * st["rosy"]
    hush = min(1.0, max(0.0, (s.calm - 2) / 6)) * (1 - ear.drive)
    bright = (0.62 + 0.15 * tight + 0.22 * snare * drive + 0.15 * st["stab"]) * (1 - 0.55 * hush)

    # The wires: stripes that screw round, closer and thinner the tighter it gets
    w = st["wire"]
    many = 2.5 + 2.5 * tight
    stripe = (st["out"] * many - st["turn"][w]) % 1 < 0.38 - 0.16 * tight
    if tight < 0.5:
        tint = c["slate"] + (c["violet"] - c["slate"]) * (2 * tight)
    else:
        tint = c["violet"] + (c["scream"] - c["violet"]) * (2 * tight - 1) ** 2
    wound = st["hit"][w]
    lit = ~part * stripe * (0.34 + 0.25 * tight + 0.45 * wound * max(drive, 0.3)) * (1 - 0.6 * loose) * (1 - 0.5 * hush)
    # The one just wound is lit through, not only striped
    lit = np.maximum(lit, ~part * np.clip(wound * 2 - 0.4, 0, 1) * (st["out"] < 0.7) * 0.45 * drive)
    rgb += shade * (bright * part)[:, None] + tint * lit[:, None]

    # The big one lies down flat, and gets up again
    if big and slip < 8.5:
        down = ease((slip - 1.25) / 1.0) - ease((slip - 4.0) / 4.0)
        lid = 1.15 - 1.95 * down                                 # everything above this has fallen
        y = st["y"]
        rgb *= (y < lid)[:, None]
        heap = (y < lid) * down
        rgb += c["rose"] * (1.1 * heap * (0.75 + 0.25 * kick))[:, None]
        rgb += c["ivory"] * (0.9 * (np.abs(y - lid) < 0.07) * (down > 0.02))[:, None]
        rgb += c["rose"] * (0.55 * max(0.0, 1 - slip / 1.5) * (y < lid))[:, None]
    rgb *= s.light * alive

    # The loose end
    if slip < 2.2:
        head = 4.0 * slip
        back = (head - st["loop"]) % 4
        whip = st["ring"] * (back < min(head, 1.3)) * np.clip(1 - back / 1.3, 0, 1)
        whip = whip * min(1.0, 2.2 - slip)
        rgb *= (1 - 0.7 * whip)[:, None]
        rgb += c["scream"] * (1.3 * whip * s.hero_light)[:, None]
