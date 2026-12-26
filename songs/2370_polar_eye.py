"""Altair is the piercing blue star seen through Saturn's polar storm. Its notes bend
a tail around the near rim while six flat faces of honey cloud turn behind it.
In the long lull the hexagon sheds its outer layers. The first plunge is straight
into a red eye, the next falls backwards, the third splits into crossing currents."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Altair", "artist": "Kindrid", "bpm": 128.0, "seconds": 408}
SWATCHES = {"honey": "#ff9b27", "eye": "#dc0a01", "cream": "#ffdf88",
            "star": "#b9faff", "wake": "#2685fe"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    near = np.flatnonzero(z > .76)
    return dict(h=Hero("lead", 350, 770), s=Score(), x=x, y=y, z=z,
                angle=np.arctan2(y, x), depth=(1-z)*.5, near=near,
                lit=(.43+.57*(z > .7)).astype(np.float32), ice=cube.diagonals,
                left=np.hypot(x+.97, y-.97)+.62*(1-z),
                right=np.hypot(x-.97, y-.97)+.62*(1-z),
                base=np.hypot(x, .73*(y+.95))+.53*(1-z),
                turn=0., back=0., clock=0., start=0, age=9., clap=9.,
                side=0, notes=[], drift=0., number=0)


def hexagon(x, y, angle):
    a, b = np.cos(angle), np.sin(angle)
    u, v = x*a+y*b, y*a-x*b
    return np.maximum(abs(u), .5*abs(u)+.8660254*abs(v))


def band(d, width):
    return np.clip((width-abs(d))*46+.5, 0, 1)


def add(rgb, tone, level, ids=None):
    i = np.flatnonzero(level > .008)
    dest = i if ids is None else ids[i]
    v = level[i].astype(np.float32)
    for j in range(3):
        rgb[dest, j] += v*tone[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["s"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(notes=[], age=9., clap=9., start=0, number=0)
    if s.drop:
        st.update(start=e.beats, drift=0., turn=0., back=0., notes=[])
    st["clock"] += dt
    t = st["clock"]
    n = e.beats-st["start"]
    block = n//8
    scene = (s.scene+s.drops) % 4
    direction = -1 if (block//2+s.drops)%2 else 1
    surge = max(0., min(1., (10-s.since)*.5))
    run = max(s.drive, surge)
    alive = min(1., f.energy*3.8)
    bass = min(1., e.rumble)
    st["turn"] += dt*direction*(.046+.112*run+.07*e.thump)
    st["back"] -= dt*direction*(.06+.35*bass)
    st["drift"] += dt*(.022+.09*run+.14*surge)
    st["age"] = 0. if e.kick or s.drop else st["age"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    if e.snap:
        st["side"] ^= 1

    # A perspective cone narrows away from the crowd. Each layer is the
    # intersection with six planes, so the long straight flanks move as one.
    z, depth = st["z"], st["depth"]
    tilt = (.08,.19,.26,.13)[scene]
    x = st["x"] - tilt*np.sin(.48*t)*(1-.55*surge)
    y = st["y"] - tilt*np.cos(.33*t)
    r = hexagon(x, y, st["turn"])
    inner = hexagon(x, y, st["back"])
    step = .53 if scene != 2 else .67
    travel = st["drift"] * (-1 if s.drops == 2 else 1)
    if s.drops >= 3:
        travel = travel*np.sign(st["x"]*st["y"])
    layer = r + (.45+.21*(block%2))*depth - travel
    gap = layer-step*np.rint(layer/step)
    width = .027+.015*run+.013*surge
    # Breaks between the six facets leave two or three long dark windows.
    slots = np.cos((st["angle"]-st["turn"])*(2+block%2))
    show = slots > (.22-.47*surge-.18*run+.32*(z<0))
    clouds = band(gap, width)*show
    gain = (.35+.31*run+.28*surge)*st["lit"]
    add(rgb, c["honey"], clouds*gain)
    # Dark gaps between the red countercurrent and the bright outside lip.
    hollow = inner + .71*depth + .19*bass + .22*np.sin(.75*t)
    red = band(hollow-.64*np.rint(hollow/.64), .020+.034*bass)*(slots<-.16)
    add(rgb, c["eye"], red*(1-clouds)*(.36+.55*bass+.23*surge)*(.65+.35*(z>0)))
    if surge:
        add(rgb, c["cream"], band(gap-.134,.021)*show*(.34+.54*surge)*st["lit"])

    # Kick bowls up from the floor. A crack shears off a cap on one side
    # of the storm, the second cap answering on the next eight.
    a = st["age"]
    if a < 1.06:
        arc = st["base"] - (.25+2.34*a)
        add(rgb, c["honey"], band(arc,.145)*(z>-.38)*(.28+.52*run)*(1-.66*a))
    a = st["clap"]
    if a < .93:
        d = st["left"] if st["side"] else st["right"]
        if block%2 or surge:
            d = np.minimum(st["left"],st["right"])
        add(rgb, c["cream"], band(d-.18-2.6*a,.16)*(z>-.2)*(.29+.51*run)*(1-a))
    add(rgb, c["cream"], st["ice"]*(z>0)*(slots>.5)*e.air*(.2+.7*abs(np.sin(np.pi*f.audio.beat))))
    shade = .38+.62*min(1.,max(0.,s.togo/8))
    rgb *= alive*s.light*shade*(1-.32*h.shine)

    # Each onset leaves a star at its pitch on the front rim. Held notes
    # draw a long curved tail. In the middle distance a faint binary remains.
    if h.note:
        st["number"] += 1
        angle = 2.95-2.76*h.pitch + np.pi*((block//2+st["number"]//3)%2)
        st["notes"] = st["notes"][-2:] + [[angle, 0., direction]]
    ids = st["near"]
    phi = st["angle"][ids]
    for note in st["notes"]:
        note[1] += dt
        az, age, way = note
        if age > 1.55:
            continue
        dist = (phi-az-way*.65*age)*way
        dist = np.arctan2(np.sin(dist),np.cos(dist))
        tail = np.clip(1+dist/(.25+.37*h.shine),0,1)*(dist<-.11)
        add(rgb, c["wake"], tail*.87*(1-age/1.55)*alive*s.hero_light,ids)
        add(rgb, c["star"], band(dist,.13+.09*h.level)*min(1.,1.5-age*.96)*alive*s.hero_light,ids)
    if not st["notes"] or st["notes"][-1][1] > 1.2:
        twin = np.cos(phi-st["turn"]-.25*t)
        add(rgb, c["wake"], (abs(twin)>.974)*(.4+.48*h.level)*s.hero_light*alive,ids)
