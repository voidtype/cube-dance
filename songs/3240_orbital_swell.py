"""Small orbits, one long wave. Each pearl turns about a fixed point, lighting
the outer chord on the way up and the inner on the way down. The voice
opens a coral float in a pocket of darkness. It rides the first breaker
from floor to roof and back. The next sea crosses itself and the last
breaks into two trains of foam. In the lulls only the low tide rocks."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Waves - Robin Schulz Radio Edit", "artist": "Mr. Probz, Robin Schulz", "bpm": 120.0, "seconds": 205}
SWATCHES = {"deep": "#0c42e7", "sea": "#00b6cb", "pearl": "#b6edff",
            "float": "#ff301c", "sun": "#ffb578"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    # Resolve the two projections of a particle's orbit on the truss chords.
    across = np.abs(x) < np.abs(z)
    u = np.where(a.post, y, np.where(across, x, z))
    outer = np.where(a.post, np.abs(z), np.abs(y)) > .88
    cell = np.rint(u * 3)
    offset = u - cell / 3
    delay = np.where(a.post, 2*x + 1.35*z + .5*cell,
                     np.where(across, cell*.83 + z, cell*.67 + 2.5*x))
    return dict(a=a, h=Hero("voice", 285, 680), score=Score(), t=0., phase_time=0.,
                offset=offset, phase=delay, lane=np.where(outer, 1, -1).astype(np.float32),
                down=(y < 0) & cube.rails, up=(y > 0) & cube.rails,
                shore=(x > 0) & (z > 0) & (a.post | a.corner),
                volume=np.where(z > 0, 1., .55).astype(np.float32),
                low=np.minimum(a.gaps[:, 1], a.gaps[:, 5])*2,
                salt=np.minimum(a.gaps[:, 3], a.gaps[:, 7])*2,
                kick=9., snap=9., breath=9., bass=0., high=.45)


def band(d, r):
    return np.clip((r - np.abs(d))*42 + .45, 0, 1)


def light(rgb, weight, tone):
    for channel in range(3):
        rgb[:, channel] += weight*tone[channel]


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(kick=9., snap=9., breath=9., t=0., phase_time=0., bass=0., h=Hero("voice", 285, 680))
    a, h = w["a"], w["h"]
    s = w["score"].follow(f, h)
    e, step = s.ear, f.dt/s.span
    if s.drop:
        w["t"] = w["phase_time"] = 0.
    else:
        w["t"] += step
    for key, hit in (("kick", e.kick), ("snap", e.snap), ("breath", h.note)):
        w[key] = 0. if hit else w[key] + step
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-step*7))
    if h.note:
        w["high"] = h.pitch
    t, bass = w["t"], w["bass"]
    full = max(0., min(1., (12-s.since)/3))
    go = max(s.drive, full)
    tide = max(full, s.storm * go)
    act = int(t//8)
    lift = min(1., s.togo/8)
    alive = min(1., 3*f.energy)
    # A neighbour reaches the crest a fraction later. A second swell comes
    # in obliquely, then meets the first head-on in the final chorus.
    w["phase_time"] += step*(1+go)*np.pi/8
    phi = w["phase_time"]
    lag = w["phase"] * (-1 if act//2 % 2 else 1)
    wave = phi - lag
    if s.drops >= 2:
        wave = wave + .96*np.sin(phi*.5 + 3*a.z - a.x*2)
    rad = (.052 + .068*a.up) * (.66 + .34*go)
    off = w["offset"] - rad*np.sin(wave)
    turn = .62 + .38*w["lane"]*np.cos(wave)
    depth = w["down"] | (a.post & (a.y < .03))
    surface = w["up"] | (a.post & (a.y >= .03))
    beads = band(off, .046 + .01*go + .005*bass)
    # Dark troughs between groups of pearls, deep ones still visible at rest.
    beads *= (~a.corner & ((np.cos(wave) > -.26) | (depth & (go < .4))))
    bright = beads*turn*(depth*(.62+.24*go) + surface*(.25*go+.59*tide))
    if act % 2:
        bright *= .55 + .45*(a.z > 0) + .24*np.sin(lag+phi)
    if s.calm > 4:
        bright *= .6 + .4*(a.z > 0)
    # A suspended line of pearls at the water surface. The air puts
    # highlights on the upward turn only.
    light(rgb, (bright*w["volume"]), c["sea"])
    light(rgb, (bright*band(off, .032)*(.46+.55*e.air)), c["pearl"])

    # The bass rolls the waterline up the four uprights. The kick pushes
    # the two lower corners apart, the backbeat curls over at the roof.
    swell = np.sin(phi - 2.3*a.x + 1.6*a.z)
    if s.drops == 2 or act % 4 == 3:
        swell = np.cos(phi*2 + a.x*1.5 - a.z)
    centre = -.45 + .39*go + (.12+.46*tide+.14*bass)*swell
    body = band(a.y-centre, .105+.15*bass+.042*go)*a.post
    light(rgb, (body*(.36+.54*bass)*w["volume"]), c["deep"])
    lip = band(a.y-centre-.075-.15*bass, .05+.022*go)*a.post
    light(rgb, (lip*(.44+.44*go)), c["sea"])
    if w["kick"] < 1:
        d = w["low"] - .14 - 1.62*w["kick"]
        light(rgb, (band(d, .19+.055*bass)*go*(1-w["kick"]**2)), c["deep"])
        light(rgb, (band(d-.19, .062)*go*(1-w["kick"])), c["sea"])
    if w["snap"] < .85:
        d = w["salt"] - .12 - 1.95*w["snap"]
        spray = band(d, .16)*(.3+.7*(a.grain>.39))*(1-w["snap"]/.85)
        light(rgb, (spray*go), c["pearl"])
    # A breaker on all four posts, sinking exactly back to its origin.
    cycle = t*np.pi/4
    y = -.41 + .16*np.sin(phi) + .12*h.level
    if tide > .01:
        y += tide*(-.88*np.cos(cycle)-y)
        crest = band(a.y-y, .19)*(a.post | a.corner)
        if s.drops >= 2:
            crest = np.maximum(crest, band(a.y+y, .11)*a.post)
        light(rgb, (crest*tide*(.63+.25*e.thump)), c["sea"])
        if s.drops >= 3:
            light(rgb, (band(a.y+y, .08)*(a.corner | a.post)*tide*(a.grain>.32)), c["pearl"])
    rgb *= s.light*(.24+.76*lift)*(.87+.32*full)*alive
    # The singer rides one wave. Leave a dark moat around the float
    # and pick out its upper edge with every syllable.
    dy = a.y-y
    breath = np.exp(-w["breath"]*3.8)
    radius = .106+.105*h.level+.092*breath+.056*tide
    rgb[w["shore"] & (np.abs(dy)<radius+.084)] = 0
    float_light = w["shore"]*band(dy, radius)*s.hero_light*alive
    light(rgb, (float_light*(.84+.34*breath)), c["float"])
    light(rgb, (float_light*band(dy-radius*.58,.03+.045*w["high"])*(.44+.56*h.level)), c["sun"])
