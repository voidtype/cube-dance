"""Falling In Love. A cream love letter slips out of a lilac window, stalls on a
note and slips again. Its shadow grows as a pair of shoes shuffles underneath.
Snare snaps a fold open, kick changes feet. On the catch the letter unfolds in
blush across the floor. The reply comes from the other window. As the bass
gathers weight, whole concertinas of paper climb back up both front posts."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Falling In Love", "artist": "Mystific", "bpm": 173.99, "seconds": 264}
SWATCHES = {"paper": "#fff2bf", "rose": "#ff326f", "blush": "#ff91a0",
            "dusk": "#8051c1", "ink": "#54208c", "lining": "#d6abff"}


def setup(cube):
    x, y, z = (cube.xyz / 1.30).T
    # A ribbon runs down a jamb, along the sill and up its opposite.
    front = np.flatnonzero(cube.posts & (z > 0))
    floor = np.flatnonzero((y < -.75) & ~cube.posts)
    window = np.flatnonzero((y > .75) & (z > .75) & ~cube.posts)
    wings = np.flatnonzero(cube.rails & (y > .75) & (abs(z) < .75))
    return dict(score=Score(), tune=Hero("lead", 300, 700), time=0., start=0,
                post=front, high=y[front]*.65+.5, right=x[front]>0, lip=z[front]>.9,
                foot=floor, x=x[floor], z=z[floor], seam=cube.diagonals[floor],
                back=z[floor]<0, from_right=False,
                window=window, pane=x[window], latch=cube.diagonals[window],
                wings=wings, depth=z[wings]*.65+.5, east=x[wings]>0,
                step=0, kick=8., snap=8., pitch=.5, stamps=np.zeros(8,np.float32),
                slot=np.clip(((x[window]+1)*4).astype(int),0,7),
                perf=(np.abs((x[window]+1)*4 % 1 - .5)<.37), fall=0., hang=0.)


def ink(rgb, indices, field, colour):
    hit = np.flatnonzero(field > .006)
    if hit.size:
        at, strength = indices[hit], field[hit].astype(np.float32, copy=False)
        for j in range(3):
            rgb[at,j] += strength*colour[j]


def strip(d, width):
    return np.clip((width - abs(d))*55 + .5, 0, 1)


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["tune"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(time=0., start=0, step=0, kick=8., snap=8., fall=0., hang=0., pitch=.5, from_right=False)
        w["stamps"].fill(0.)
    if s.drop:
        w.update(start=e.beats, fall=1., hang=0.)
    w["time"] += dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"] + dt
    w["snap"] = 0. if e.snap else w["snap"] + dt
    if e.kick:
        w["step"] += 1
    w["stamps"] *= np.exp(-dt/3.2)
    if h.note:
        w["pitch"] = h.pitch
        w["hang"] = .32
        w["stamps"][min(7, int(h.pitch*8))] = 1.
    w["hang"] = max(0., w["hang"]-dt)
    t, k, a = w["time"], w["kick"], w["snap"]
    act = (e.beats - w["start"])//8
    catch = np.clip((11.-s.since)/3, 0., 1.)
    running = max(s.drive, .85*catch)
    bass = min(1., .7*e.rumble+.46*f.audio.bass)
    alive = min(1., f.energy*4.)
    clear = .18 + .82*min(1., max(0., s.togo)/8) if s.since > 12 else 1.
    # Fall in little glides. A note holds the paper up. Over the final eight
    # beats the last leaf sinks to the sill regardless of where it started.
    if s.togo < 8 and s.since > 12:
        w["fall"] = max(w["fall"], 1.-max(0., s.togo)/8)
    elif s.since > .8:
        w["fall"] += dt*(.054 + .08*running) * (.13 if w["hang"] else 1.)
        if w["fall"] >= 1.:
            w["fall"] %= 1.
            w["from_right"] = not w["from_right"]
    reverse = w["from_right"]
    side = 1 if reverse else -1
    u = w["fall"]
    glide = u - .036*np.sin(8*np.pi*u)
    height = 1.-glide
    y, right = w["high"], w["right"]
    here = right == bool(reverse)
    # Lintel. A phrase leaves little perforated tabs at the pitches just heard.
    # One open sash and, only on a backbeat, its reflection on the side walls.
    pane = side*w["pane"]
    sash = (pane > .29 + .24*np.sin(t*.39)) & ~w["latch"]
    ink(rgb, w["window"], sash*(.34+.28*e.air), c["dusk"])
    tabs = w["stamps"][w["slot"]] * w["perf"]
    ink(rgb, w["window"], tabs*(.48+.42*h.level), c["lining"])
    fold = max(0., 1-a/1.22)
    dart = strip(w["depth"] - (1.04 - a*1.15), .21)
    ink(rgb, w["wings"], dart * fold * (.45 + .55*running) *
        np.where(w["east"]==bool(reverse), .65, 1.), c["blush"])

    # Violet paper shadow and two alternately planted feet. As the shadow
    # touches the corner it bends round onto the adjacent floor beam.
    x, z = w["x"], w["z"]
    dist = 1 - side*x + 1 - z
    shadow = np.clip((.48 + .92*glide - dist)*4, 0, 1)
    ink(rgb, w["foot"], shadow*(.43 + .31*glide)*(1-.85*catch), c["ink"])
    foot = (-1 if w["step"] % 2 else 1)
    step = max(0.,1.-k/.84)
    stride = (.34+.39*glide)*side + foot*(.13+.24*step)
    shoes = (z>.75) * (strip(x-stride, .16+.12*step) + .58*strip(x-stride+.43*foot,.115))
    ink(rgb, w["foot"], shoes*(.15+.66*step)*(.48+.52*running), c["blush"])
    # On a drop the crease runs from the catch to the opposite corner, then
    # along the sides. Next time it breaks into two leaves, meeting in front.
    opened = max(catch, (.24+.76*running)*min(1., 1.42*s.storm) if s.drops else 0.)
    if s.drops and s.drops % 2 == 0:
        dist = 1.-abs(x) + 1.-z
    length = min(4.2, .87 + 2.9*s.since)
    crease = abs((dist*(1.17 if act%2 else .83) - .33*bass - .125*t) % 1 - .5)
    page = (crease < .19+.16*bass+.09*catch) & (dist < length)
    paper = page * np.where(w["back"], .54, 1.) * opened
    ink(rgb, w["foot"], paper * (.55+.38*bass), c["rose"])
    ink(rgb, w["foot"], (w["seam"] | (crease<.07)) * paper * (.56+.38*step), c["blush"])
    ink(rgb, w["foot"], strip(dist-length,.24)*catch, c["paper"])
    if catch > 0:
        # The first pair of creases open like a book. After the catch a
        # scalloped margin rolls round the underside of the upper beams too.
        margin = strip(abs(w["depth"]-.5)-.42*bass,.14)
        ink(rgb, w["wings"], margin * catch * .83, c["rose"])
        ink(rgb, w["foot"], (dist < length) * (.17+.4*(crease>.3)) * catch, c["blush"])
    # The bass folds a pleat up from each end of the floor. The snare
    # sharply turns it inside out, leaving the paper edge behind.
    rise = .12 + .64*bass + .16*step
    hinge = np.where(here, rise, (.88-.58*bass) if act%2 else rise*.68)
    panels = strip(y-hinge, .12+.14*bass) * (w["lip"] | (y<hinge))
    if not s.drops:
        panels *= ~here
    ink(rgb, w["post"], panels * (.25 + .45*running + .14*catch), c["rose"])
    if opened > .05:
        pleats = strip(abs(y-.50) - (.075+.32*bass),.092)
        ink(rgb, w["post"], pleats*opened*(.55+.36*step), c["blush"])
    cuff = strip(abs(y-.5) - .48*fold, .10)
    ink(rgb, w["post"], cuff*fold*(.25+.55*running)*np.where(here,.32,1.), c["lining"])
    in_air = strip(y-height-.19, .235) * here
    ink(rgb, w["post"], in_air*(.42+.36*h.shine), c["dusk"])
    rgb *= float(s.light*alive*clear*(.76+.24*catch-.14*h.shine))

    # One bright folded triangle. The two halves see-saw out of alignment
    # on a new pitch. Later catches send a second letter back up in reply.
    tip = (w["lip"] == (np.sin(21*u)>0))
    edge = height + (.036+.063*w["pitch"])*(tip.astype(np.float32)-.5)
    size = .058 + .043*h.level + .028*max(0.,1.-h.since/s.span*3)
    fleck = strip(y-edge,size) * here
    if s.drops and (act%4 >= 2 or s.drops >= 2):
        fleck += strip(y+edge-1., size*.78) * ~here * opened
    ink(rgb, w["post"], fleck * (.81+.46*h.level) * s.hero_light * alive, c["paper"])
