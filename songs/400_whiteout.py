"""A snow squall parts in strips to show a cat crouching lower with each gust.
The growl bares two enormous striped fangs. A kick stamps the snow and a snare
rakes three cuts across it. On the drop the cat bounds from brow to opposite
paw, then hunts from both sides at once on its return."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "01. Spor - Sabretooth", "artist": "", "bpm": 174.0, "seconds": 231}
SWATCHES = {"snow": "#cceaff", "shadow": "#3374b0", "fur": "#ff8a06",
            "ivory": "#fff4b9", "cut": "#ff0615"}


def setup(cube):
    p = Place(cube)
    x, y, z = (cube.xyz / 1.3).T
    # Slant the snow by strip as well as by position so it breaks up on the laces.
    front = z > .78
    jaw = np.flatnonzero(front & (np.abs(x) > .79))
    brow = np.flatnonzero(front & (y > .79))
    paws = [np.linalg.norm(cube.xyz - cube.corner_xyz[j], axis=1) / 1.3 for j in (1, 5)]
    return dict(score=Score(), growl=Hero("bass", 52, 265), phase=0., time=0.,
                drift=(y + .56*z + .19*p.lane).astype(np.float32), x=x, y=y, z=z,
                grain=p.grain, jaw=jaw, brow=brow, paws=paws, ice=np.where(front, 1., .63),
                kick=9., swipe=9., side=1, claw=1, tooth=0., bite=9., wind=0.)


def paint(rgb, tone, amount, idx=None):
    j = np.flatnonzero(amount > .015)
    if len(j):
        where = j if idx is None else idx[j]
        value = amount[j].astype(np.float32)
        for channel in range(3):
            rgb[where, channel] += value * tone[channel]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["growl"]
    s = st["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=9., swipe=9., bite=9., tooth=0., wind=0., time=0., phase=0.)
    if s.drop:
        st.update(time=0., swipe=0., kick=0., side=1 if s.drops % 2 else -1)
    st["time"] += db
    t = st["time"]
    block = int(t/8)
    leap = max(0., min(1., (10-s.since)/2))
    run = max(s.drive, leap)
    alive = min(1., f.energy*4)
    if e.kick:
        st["kick"], st["side"] = 0., -st["side"]
    if e.snap:
        st["swipe"], st["claw"] = 0., -st["claw"]
    if h.note:
        st["bite"] = 0.
    for key in ("kick", "swipe", "bite"):
        st[key] += db
    st["tooth"] += (h.level-st["tooth"])*(1-np.exp(-db/.17))
    growl = st["tooth"]
    x, y, z = st["x"], st["y"], st["z"]
    # Breaks in the snow let amber through. Reverse the crosswind in long arcs.
    st["wind"] += ((.72 if block%4 < 2 else -.72)-st["wind"])*min(1., db*.8)
    st["phase"] += db*(.16+.48*run+.33*e.air)
    gust = .5+.5*np.cos(np.pi*t/4)
    stripe = np.abs(np.sin(3.8*(st["drift"] + x*st["wind"] + st["phase"])))
    fleck = st["grain"]
    drift = (stripe < .16+.105*gust) * (.32+.52*(fleck>.47))
    snow = drift * st["ice"] * (.49+.22*gust+.25*e.air) * (1-.42*growl)
    paint(rgb, c["snow"], snow)
    paint(rgb, c["shadow"], (stripe < .33)*(fleck>.81)*(.46+.24*gust))

    # Low hits throw a scalloped print out of the nearer foot. Bass spreads the toes.
    k = st["kick"]
    for j, r in enumerate(st["paws"]):
        main = j == (st["side"] > 0)
        extent = .27+.46*e.rumble+.13*leap
        pad = (r < extent) & ((r < .26) | (r > .37))
        paint(rgb, c["fur"], pad*(.17+.41*e.rumble+.27*e.thump)*(.32+.68*run)*(1 if main or leap else .25))
        if k < 1.12 and (main or block%2 or leap):
            ring = np.clip(1.3-4.8*np.abs(r-.22-1.48*k), 0, 1)
            paint(rgb, c["snow"], ring*min(1., (1.12-k)*2)*(.36+.55*run))

    # The snare cuts the blizzard into three parallel ribbons. On the downbeat
    # of the chorus they span the full diagonal, from one corner to its opposite.
    hunt = s.since < 8
    age = s.since % 2 if hunt else st["swipe"]
    ink = None
    if hunt or age < 1.32:
        direction = (-1 if int(s.since/2)%2 else 1) if hunt else st["claw"]
        path = x*direction + y + .43*(z-1)
        if s.drops >= 2 and (hunt or block%4 == 3):
            path = y + np.abs(x)*direction + .43*(z-1)
        d = np.abs(path - (1.58-2.12*age if hunt else 1.28-2.28*age))
        slash = (np.minimum(d, np.abs(d-.39)) < (.111 if hunt else .082))
        strength = (.98 if hunt else min(1., (1.32-age)*2)*(.38+.6*run))
        ink = slash * strength * np.clip(.76+.43*z, .25, 1.)

    build = .32+.68*min(1., max(0., s.togo/8))
    rgb *= s.light * build * (1-.22*h.level) * (.88+.25*leap)

    # Two narrowing eyes and three broken amber bands descending into long ivory teeth.
    brow, jaw = st["brow"], st["jaw"]
    near = .5+.5*np.sin(t*np.pi/8)
    eyes = np.abs(np.abs(x[brow]) - (.27+.33*near+.13*h.pitch))
    paint(rgb, c["fur"], (eyes < .085+.1*growl)*(.46+.49*growl)*s.hero_light, brow)
    down = 1-y[jaw]
    reach = .24+.61*growl+.41*run+.29*leap+.22*near
    tip = reach - down + .13*x[jaw]*np.sin(t*np.pi/2)*(block%2)
    amber = (tip>0) & (tip<1.3) & (np.sin(15*tip)>.22)
    shine = (.38+.44*growl+.26*leap)*(1-.32*gust)*s.hero_light
    paint(rgb, c["fur"], amber*shine, jaw)
    fang = (tip > -.04) & (tip < .15+.25*growl)
    paint(rgb, c["ivory"], fang*(.34+.57*h.level+.28*np.exp(-4*st["bite"]))*s.hero_light, jaw)
    if ink is not None:
        rgb *= (1-.98*ink[:, None])
        paint(rgb, c["cut"], ink*1.22*s.light*build)
    rgb *= alive
