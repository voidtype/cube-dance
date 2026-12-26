"""Eyes Closed. A pearl cane taps its way over an invisible kerb. A teal
circle from the tip finds a column or steps, then loses them again. A few
lit paving stones are all that remain of the route in the quiet.
The bass opens the hall. Each kick strikes the column feet, each snare rings
the capitals and the tap returns from four walls. On the second arrival
the floor is overhead and the reflections meet the cane on the way down.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Eyes Closed", "artist": "Netsky", "bpm": 174, "seconds": 379}
SWATCHES = {"stone": "#097789", "echo": "#00f0bb", "pearl": "#d2fff0",
            "deep": "#073bcb", "chime": "#78dfff"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # The distance table lets a reflection turn the corner without a jump.
    taps = []
    for point in np.linspace(.08, .92, 7):
        distance = np.sqrt((x-point)**2 + y*y + (1-z)**2)
        taps.append(distance.astype(np.float32))
    posts = np.flatnonzero(np.isin(g.edge, [0, 2, 4, 6]))
    base = np.flatnonzero(np.isin(g.edge, [1, 7, 11, 8]))
    roof = np.flatnonzero(np.isin(g.edge, [10, 3, 9, 5]))
    return dict(audience=(z > .3) | (g.post & (g.lane < .60)), score=Score(), h=Hero("stab", 280, 1490), taps=taps,
                posts=posts, height=y[posts], near=z[posts] > .5, right=x[posts] > .5,
                base=base, roof=roof, paving=np.minimum(np.abs(x[base]-.5), np.abs(z[base]-.5)),
                capitals=np.minimum(np.abs(x[roof]-.5), np.abs(z[roof]-.5)),
                apron=z[base] > .5, brow=z[roof] > .5, side=x[roof] > .5,
                depth=((.45+.55*z)*(z > .22)).astype(np.float32), steps=(np.floor(9*y)%2 == 0),
                trail=np.zeros(cube.n, np.float32), beat=0, ripples=[], since=99.,
                hits=0, power=0., floor=0., force=0., strike=9., toll=9.,
                last=9., tip=3, turn=0, time=0., foot=0)


def light(rgb, tint, values, idx=None):
    j = np.flatnonzero(values > .012)
    if j.size:
        rgb[j if idx is None else idx[j]] += values[j, None]*tint


def render(f, rgb):
    a, c = f.state, f.colour
    h = a["h"]
    s = a["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        a.update(beat=0, ripples=[], since=99., hits=0, power=0., floor=0.,
                 force=0., strike=9., toll=9., last=9., tip=3, turn=0, time=0., foot=0)
        a["trail"].fill(0)
    # There are no phrase cues for this cut. Compare the low end with the
    # previous room tone, retaining a floor for the nearly silent opening.
    if f.audio.wave is not None and len(f.audio.wave) >= 64:
        mono = f.audio.wave.mean(axis=1)
        low = np.cumsum(mono)
        m = max(4, len(mono)//16)
        weight = float(np.sqrt(np.mean(((low[m:]-low[:-m])/m)**2)))
    else:
        weight = .21*e.rumble
    a["power"] += (weight-a["power"])*(1-np.exp(-db/.85))
    a["floor"] += (a["power"]-a["floor"])*(1-np.exp(-db/15))
    power = a["power"]
    a["time"] += db
    a["since"] += db
    opens = power > max(.068, 1.68*a["floor"]) and a["time"] > 9
    if a["since"] > 28 and (s.drop or opens and (e.kick or e.beat)):
        a.update(hits=a["hits"]+1, since=0., beat=0, ripples=[], tip=3)
    elif e.beat:
        a["beat"] += 1
    age = a["since"]
    burst = min(1., max(0., (11-age)/3))
    b = a["beat"]
    odd = (b//8)%2
    double = (b//16)%2
    scene = (b//32)%4
    upside = a["hits"] >= 2 and scene in (0, 2)
    force = max(burst, min(1., max(0., (power-.026)*11))*(.54+.46*s.drive))
    a["force"] += (force-a["force"])*(1-np.exp(-db/(.4 if force > a["force"] else 2.2)))
    hall = max(burst, a["force"])
    a["strike"] = 0. if e.kick or age == 0 else a["strike"]+db
    a["toll"] += db
    if e.snap or age == 0:
        a["turn"] ^= 1
        a["toll"] = 0.
    # Tap. Short, alternating sweeps become longer as the cane finds its way.
    a["last"] += db
    if age == 0 or (a["last"] > .65 and h.note) or (a["last"] > 1.8 and (e.kick or e.beat)):
        a["foot"] ^= 1
        offset = min(3, int(1+3*h.pitch))
        a["tip"] = 3 + (offset if a["foot"] else -offset) if age else 3
        a["ripples"] = a["ripples"][-1:]+[[a["tip"], 0.]]
        a["last"] = 0.
    trail = a["trail"]
    trail *= np.exp(-db/.59)
    for point, t in a["ripples"]:
        # Cylindrical steps are picked out in the aftersound.
        radius = .045+t*(.58+.31*hall)
        dist = a["taps"][point]
        gap = np.abs(dist-radius)
        ring = np.clip(1.36-gap/(.067-.024*hall), 0, 1)
        if t > 1 and hall > .3 and (burst or double):
            ring = np.maximum(ring, hall*np.clip(1.2-np.abs(dist+radius-2.67)/.043, 0, 1))
        np.maximum(trail, ring, out=trail)
        light(rgb, c["echo"], ring*a["depth"]*min(1., 2.85-t)*(.64+.20*hall))
    a["ripples"] = [[k, t+db] for k, t in a["ripples"] if t+db < 2.8]
    light(rgb, c["stone"], trail*a["steps"]*a["depth"]*.55)

    # Remember each landing as a short flight of steps on the near column.
    # The steps survive the ring, then slip away underneath the next one.
    if hall < .85:
        i = a["posts"]
        stairs = 8*a["height"]
        tread = (stairs % 1 < .57) & (stairs < min(7., 1.4+4*a["last"]))
        bank = a["right"] != a["foot"]
        light(rgb, c["stone"], tread*bank*a["near"]*(1-hall)*.56, i)

    # Bass: separated arches grow from the stone footings. Kick: their
    # reflections shoot to the capitals and reverse on alternate eights.
    i, y, near = a["posts"], a["height"], a["near"]
    p = 1-y if upside else y
    amount = np.where(near, 1., .56).astype(np.float32)
    span = .042+.17*e.rumble+.095*burst
    edge = np.abs(p-.12-.14*np.sin(.78*a["time"])*np.where(a["right"], 1, -1))
    light(rgb, c["deep"], (edge < span)*hall*amount*(.52+.43*e.rumble), i)
    u = a["strike"]
    if u < 1.25:
        outward = 1-p if odd else p
        gap = 1.32*u-outward
        wave = (gap > -.076)*np.clip(1-gap/.23, 0, 1)
        light(rgb, c["echo"], wave*hall*amount, i)
    if burst or scene == 3:
        bands = np.abs(np.sin(9.42*p-2.5*age))
        light(rgb, c["echo"], (bands < .5)*amount*hall*(.48+.49*burst), i)
    # Snare strikes one end of the lintel. Its twin answers across the room.
    j, r = a["roof"], a["capitals"]
    v = a["toll"]
    if v < 1.3:
        d = .5-r+.34*(a["side"] == a["turn"])*(1-double)
        bell = np.clip(1.3-np.abs(d-.79*v)*5.3, 0, 1)
        light(rgb, c["chime"], bell*hall*a["brow"], j)
        light(rgb, c["pearl"], (np.abs(1-p-.82*v) < .08)*hall*amount*(1-.66*v), i)
    k, floor = a["base"], a["paving"]
    grout = (floor*9 % 1 < .53)
    light(rgb, c["stone"], grout*(.36+.44*hall)*a["apron"], k)
    light(rgb, c["echo"], (np.abs(floor-.43*e.thump) < .10)*hall*a["apron"], k)
    rgb *= s.light*(.55+.45*hall)
    # The tip and the point last felt are the only lights in the silence.
    tip = a["taps"][a["tip"]]
    light(rgb, c["pearl"], np.clip(1.6-tip/(.081+.055*h.level), 0, 1)*s.hero_light)
    rgb *= min(1., 4*f.energy)
    # Keep the strong attacks local, especially when several returns coincide.
    rgb[~a["audience"]] *= .64 if burst else 0.
