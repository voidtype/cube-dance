"""Catch My Breath. A voice hangs in the frost as little lilac clouds at the
two front eaves. A brass butterfly net keeps closing just behind them.
The kick stamps two tracks in the snow, bass bends the mesh and the snare
whips the rim. At the chorus one breath stays caught. Its coral balloon
pulls the whole net over the roof. In the returning bridge it turns inside
out and drags a second bag in its wake.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Catch My Breath", "artist": "Fred V & Grafix, Kate Westall", "bpm": 174.0, "seconds": 227}
SWATCHES = {"frost": "#7849e8", "breath": "#ba83ff", "brass": "#ff9219",
            "bag": "#ff233d", "silk": "#ff9876"}
KNOBS = {"Hoop": Knob(1, .65, 1.45), "Drift": Knob(1, .3, 2)}
PADS = {"Exhale": Pad("fire", "breath"), "Scoop": Pad("fire", "bag")}


def setup(cube):
    x, y, z = (cube.xyz / 1.30).T.astype(np.float32)
    # Unroll the proscenium from the top left. Depth is distance into the net.
    u = x / np.maximum(abs(x), abs(y))
    v = y / np.maximum(abs(x), abs(y))
    arc = np.where(abs(u) >= abs(v), np.where(u > 0, 1.5-.5*v, 3.5+.5*v),
                   np.where(v > 0, .5+.5*u, 2.5-.5*u))
    front = np.flatnonzero(z > .68)
    floor = np.flatnonzero(cube.rails & (y < 0))
    roof = np.flatnonzero(cube.rails & (y > 0))
    pole = np.flatnonzero(cube.posts)
    return dict(hero=Hero("voice", 295, 900), score=Score(), x=x, y=y, z=z,
                arc=arc[front], front=front, depth=(1-z)/2, floor=floor, roof=roof, pole=pole,
                along=np.where(abs(x)<abs(z), x, z), fuzz=cube.rng.random(len(front)).astype(np.float32),
                outer=(np.maximum(abs(x), abs(y)) > .98), side=1, air=[], t=0., swing=0.,
                kick=9., whip=9., catch=99., low=0., drift=0., start=0, phrase=None)


def ink(rgb, i, col, light):
    j = np.flatnonzero(light > .008)
    rgb[i[j]] += light[j, None]*col


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice", 295, 900), air=[], kick=9., whip=9., catch=99.,
                  low=0., swing=0., start=0, phrase=None)
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    phrase = f.track.phrase if f.track else None
    bridge = bool(phrase and phrase.kind == "bridge")
    late = bridge and s.since > 96 and s.drops > 0
    if s.drop or f.pad["Scoop"].pressed or (late and st["phrase"] != "bridge"):
        st.update(catch=0., start=e.beats, swing=0.)
    st["phrase"] = phrase.kind if phrase else None
    st["t"] += b
    st["catch"] += b
    age = st["catch"]
    pull = np.clip((12-age)/3, 0, 1)
    drive = max(s.drive, pull)
    n = e.beats-st["start"]
    act = n//32 % 4
    way = (-1 if (n//16)%2 else 1) * (-1 if late else 1)
    caught = max(pull, drive*(.92 if bridge else .61 if age < 90 else 0.))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.18))
    low = st["low"]
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["whip"] = 0. if e.snap else st["whip"]+b
    k, w = st["kick"], st["whip"]
    st["swing"] += b*(.24+.35*drive+.28*low+.55*np.exp(-w/.25))
    st["drift"] += b*f.knob["Drift"]
    if h.note or f.pad["Exhale"].pressed:
        st["side"] *= -1
        st["air"] = st["air"][-1:] + [(st["drift"], st["side"], h.pitch)]
    i = st["front"]
    a = st["arc"]
    # The mouth contracts after the clap. During the catch the handle
    # crosses both uprights, then swings free, towed by the filled mesh.
    centre = .5+way*(.68+.24*(act==2))*np.sin(st["swing"]*.58)
    if age < 4:
        centre = -.7+2.4*(1-(1-age/4)**2)
    elif caught > .5 and act in (1, 3):
        centre = .5+way*st["swing"]*.32
    reach = (.21+.11*low+.23*caught-.14*np.exp(-w/.38))*f.knob["Hoop"]
    gap = ((a-centre+2)%4-2)*way
    ring = abs(abs(gap)-reach)
    handle = -gap-reach
    stem = (handle>.06)&(handle<.83)&st["outer"][i]
    twine = (np.cos(39*gap+st["depth"][i]*32+st["swing"])>.12)
    net = abs(gap)<reach
    ink(rgb, i, c["brass"], stem*(.46+.23*drive))
    ink(rgb, i, c["brass"], (ring<.057+.041*e.crack)*(.81+.19*drive))
    ink(rgb, i, c["frost"], net*twine*(1-caught)*(.32+.24*drive))
    ink(rgb, i, c["bag"], net*caught*(.74+.22*twine))
    ink(rgb, i, c["silk"], net*(ring<.16)*caught*.52)

    # The net bulges down the uprights with the sub. In the second
    # bridge the far pocket follows upside down.
    i = st["pole"]
    x, z, y = st["x"][i], st["z"][i], st["y"][i]
    tilt = np.sin(st["swing"]*.8)*.39*x
    fold = y - tilt - .23*np.cos(st["swing"]*.51)
    if late or act==3:
        fold = abs(fold)-.43
    dist = abs(fold)
    mesh = np.sin(fold*21+st["t"]*2+z*3) > -.14
    pressure = (.16+.35*low+.16*caught)
    open_net = min(1., (.18+s.opened/28)) if not s.drops else 1.
    pocket = (dist<pressure)*np.where(z>0, .82, .09+.31*caught)*drive*open_net
    ink(rgb, i, c["bag"] if caught>.4 else c["frost"], pocket*mesh)
    ink(rgb, i, c["silk"] if caught>.4 else c["breath"], (abs(dist-pressure)<.052)*drive*.59*open_net*np.where(z>0,1.,.13+.68*caught))

    # Twin tracks burst apart underfoot. Snare sweeps the roof strings
    # across them, alternating between a single tug and a double tug.
    i = st["floor"]
    r = abs(st["along"][i])
    tracks = abs(r-min(.88, k*1.58))
    light = np.where(st["z"][i] > 0, 1., .16+.32*caught)*drive
    ink(rgb, i, c["bag"] if caught>.4 else c["frost"], (tracks<.26)*max(0.,1-k/1.2)*light)
    ink(rgb, i, c["brass"], (tracks<.11)*max(0.,1-k)*light)
    i = st["roof"]
    rope = st["along"][i]*way
    if n//8%2:
        rope = 2*abs(rope)-1
    whip = abs(rope+.91-min(1.82, 2.25*w))
    ink(rgb, i, c["brass"], (whip<.32)*np.where(st["z"][i]>0,1.,.12+.65*caught)*drive*max(0.,1-w)*.92)
    if caught > .05:
        tow = np.abs(st["depth"][i]-.5-.39*np.sin(st["swing"]*1.3))
        ink(rgb, i, c["bag"], (tow<.21)*(abs(st["x"][i])>.78)*caught*.93)
    rgb *= s.light*(.18+.82*min(1.,s.togo/9))*(.83+.17*pull)

    # Each syllable makes a new puff. The last one is dense and cold,
    # the older ones disperse along the rail in a crosswind.
    i = st["front"]
    mist = np.zeros_like(a)
    for born, side, pitch in st["air"]:
        t = st["drift"]-born
        if t>2.6:
            continue
        at = .5+side*(.68-.33*t-.19*pitch)
        d = abs((a-at+2)%4-2)
        plume = np.clip(1.5-d/(.125+.045*t)-st["fuzz"]*(.25+.29*t),0,1)
        np.maximum(mist, plume*max(0.,1-t/2.6), out=mist)
    curl = abs((a-centre-.18*np.sin(st["t"])+2)%4-2)
    mist = np.maximum(mist, np.clip((.15+.11*h.level-curl)*9,0,1)*(.23+.41*h.level))
    light = mist*s.hero_light*(1-.66*net*caught)*(1-.82*(ring<.07))
    rgb[i] *= (1-.78*light)[:,None]
    ink(rgb, i, c["breath"], light)
    rgb *= min(1.,.14+3.3*f.energy)
