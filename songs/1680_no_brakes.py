"""Hard Goin. Two spoked wheels grind under a precarious stack of teal and mustard crates.
Kicks turn the crank, sub pulls the chain tight and the break bounces the load on its strap.
Each high call singles out a tin box. Over the crest the strap parts and the boxes fly up
one post, across the roof and down the other. Next hill they spill down both shoulders."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hard Goin", "artist": "Cabin Fever", "bpm": 175.0, "seconds": 275}
SWATCHES = {"crate": "#ffad08", "paint": "#00bda6", "tin": "#defff5", "rust": "#da4803"}
KNOBS = {"gears": Knob(1., .35, 2.), "bounce": Knob(1., 0., 1.8)}
PADS = {"pothole": Pad("fire", "tin"), "freewheel": Pad("hold", "crate")}


def setup(cube):
    x,y,z = cube.xyz01.T
    across = (np.abs(x-.5)<np.abs(z-.5)) & cube.rails
    wheels = np.flatnonzero(cube.corners & (y<.5) & ((z>.5) | cube.diagonals))
    stack = np.flatnonzero(cube.posts | (across & (y>.5)) | (cube.corners & (y>.5)))
    stack = stack[(z[stack]>.5) | ((x[stack]>.5) & (y[stack]>.5) & ~cube.diagonals[stack])]
    # Distance along the two inverted U's framing the rider.
    u = np.where(y>.87, 1+x, np.where(x<.5, y, 3-y))[stack]
    sides = np.flatnonzero(cube.rails & ~across)
    chain = np.flatnonzero(across & (y<.5))
    return dict(score=Score(), hero=Hero("lead",445,1170), stack=stack, u=u,
                front=z[stack]>.5, outer=np.abs(z[stack]-.5)>.47,
                wheels=wheels, angle=np.arctan2(y[wheels]-.058, x[wheels]-.058-.884*(x[wheels]>.5)),
                rim=~cube.diagonals[wheels], near=z[wheels]>.5, x=x, y=y, z=z,
                sides=sides, chain=chain, crank=0., bump=8., tin=9., height=.55,
                count=0, foot=1, turns=0., start=0, hill=0, roll=0., time=0., weight=0.)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",445,1170), bump=8., tin=9., count=0, start=0, hill=0,
                  crank=0., turns=0., time=0., roll=0., weight=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        st.update(start=e.beats, hill=s.drops, roll=0.)
        if f.track and f.track.phrase:
            st["hill"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    n = e.beats-st["start"]
    split = bool(st["hill"]%2==0) ^ bool(n//32%2)
    mirror = -1 if (n//16+st["hill"]//2)%2 else 1
    crest = min(1.,max(0.,(12-s.since)/3))
    loose = max(float(f.pad["freewheel"].held), crest, s.storm if st["hill"] and s.drive>.45 else 0.)
    go = max(s.drive, loose)
    alive = min(1.,.18+3*f.energy)
    st["time"] += b
    st["weight"] += (min(1.,e.rumble)-st["weight"])*(1-np.exp(-b/.14))
    bass = st["weight"]
    if e.kick or s.drop:
        st["crank"] += .5
        st["foot"] *= -1
    stroke = st["crank"]*(1-np.exp(-b/.19))
    st["crank"] -= stroke
    st["turns"] += f.knob["gears"]*(stroke+b*(.035+.09*go+.23*loose))
    st["roll"] += (.44*b+.21*stroke)*loose
    st["bump"] = 0. if e.snap or f.pad["pothole"].pressed or s.drop else st["bump"]+b
    age = min(1.,st["bump"]/.96)
    hop = 4*age*(1-age)*f.knob["bounce"]
    st["tin"] += b
    if h.note or s.drop:
        st.update(tin=0., count=st["count"]+1, height=.26+.6*h.pitch)
    hit = max(np.exp(-st["tin"]/.53), h.level*.76)
    tension = min(1.,max(0.,1-s.togo/16))
    way = -1 if f.reverse else 1
    wheels = st["turns"]*way
    i = st["wheels"]
    spokes = np.cos(2*st["angle"]-6.283*wheels)>.25
    push = ((st["x"][i]>.5)==(st["foot"]>0))
    tyre = st["rim"]*(.32+.28*go+.2*bass)
    wheel = (tyre*np.where(st["near"],1.,.55*go))[:,None]*c["paint"]
    rgb[i] = wheel + (spokes*(.36+.51*e.thump*push+.24*loose)*np.where(st["near"],1.,go*.64))[:,None]*c["crate"]

    # The chain runs in opposite directions on the upper and lower rows.
    i = st["chain"]
    d = st["x"][i]
    link = (d*9 + np.sign(st["y"][i]-.058)*wheels)%1
    pull = np.abs(d-.5-.28*st["foot"]*e.thump)
    gear = ((link<.26+.36*bass)*(.33+.46*bass)*np.where(st["z"][i]>.5,1.,go*.6))[:,None]*c["rust"]
    rgb[i] = gear + ((pull<.08+.16*e.thump)*(.38+.61*e.thump))[:,None]*c["crate"]

    # Deep side rails carry a second sprocket below and loose cargo above.
    i = st["sides"]
    path = np.where(st["y"][i]>.5,st["z"][i],1-st["z"][i])
    slat = (path*3-wheels*.63)%1
    weight = np.where(st["y"][i]>.5,.15+.7*loose+.29*e.crack,.26+.43*bass+.26*e.thump)
    gear = ((slat<.16+.12*go)*weight*go)[:,None]*c["paint"]
    rgb[i] = gear + ((slat>.90)*e.air*go*.76)[:,None]*c["tin"]

    i,u,front = st["stack"],st["u"],st["front"]
    side = np.sign(u-1.5)
    up = 1.5-np.abs(u-1.5)
    sway = (.04+.1*tension)*np.sin(st["time"]*.79)+.065*st["foot"]*e.thump
    deck = up-side*sway-.18*hop*(.48+up*.76)
    reach = .75+.38*go+.24*tension+.12*np.sin(.42*st["time"])
    pitch = .31-.045*bass
    # At the crest the two stacks become a single tumbling load.
    flight = st["roll"]*mirror*way
    route = (up if split else u) + flight + .14*hop*side
    moving = loose>.53
    q = route if moving else deck
    t = (q/pitch + .47*(~front))
    slot = t%1
    show = (up>.12) & ((deck<reach) | moving)
    body = show & (slot<.44+.09*crest) & (slot>.025)
    teal = np.floor(t).astype(int)%2==0
    strength = np.where(front,1.,.12+.44*go+.17*loose)*(.53+.17*go+.27*crest)
    if n//8%2 and moving:
        teal ^= side==mirror
    if split and moving:
        teal ^= up>.89
    load = (body*teal*strength)[:,None]*c["paint"]
    load += (body*~teal*strength)[:,None]*c["crate"]
    band = show & (slot>.392) & (slot<.44+.09*crest)
    load += (band*(.29+.65*e.crack+.19*loose))[:,None]*c["tin"]
    strap = st["outer"] & front & (up<reach+.06) & (up>.12)
    load += (strap*(1-loose)*(.104+.47*tension))[:,None]*c["rust"]
    power = s.light*(1-.68*tension)*alive*(1-.19*hit)
    rgb *= power
    # The tin box kicks free on each call, carrying a pair of dark handles.
    aim = st["height"]+.47*min(1.,st["tin"])*(.55+.45*go)+.16*hop
    gap = np.abs(up-aim)
    glint = front & (gap<.137) & ((side==(-1)**st["count"]) | (loose>.55)) & (np.abs(gap-.071)>.019)
    rgb[i] = load*power + (glint*hit*alive*s.hero_light)[:,None]*c["tin"]
