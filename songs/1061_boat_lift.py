"""A canal lift in two halves. Coral boats ride on flat shelves of bright
water at opposite ends of a steel arm. A sung note sounds a boat's horn,
drawing a white bow wave. The locks shut, then the wheel makes a complete
turn on the drop. On the return trip a cross arm picks up two more boats."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Club Mix", "artist": "Brookes Brothers/Chrom3", "bpm": 175.0, "seconds": 254}
SWATCHES = {"canal": "#0051ee", "water": "#00ffde", "boat": "#ff2650",
            "steel": "#727dbe", "foam": "#d1fff9"}
KNOBS = {"gearing": Knob(1., .4, 2.), "draft": Knob(1., .5, 1.5)}
PADS = {"reverse lift": Pad("toggle", "steel"), "horn": Pad("fire", "boat")}
TAU = np.pi*2


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    front = np.flatnonzero(z>.8)
    return dict(hero=Hero("voice", 355, 1110), score=Score(), front=front,
                x=x[front], y=y[front], angle=np.arctan2(y[front],x[front]),
                rails=np.where(abs(x)<abs(z), x, z), depth=z,
                posts=np.flatnonzero(cube.posts), height=(y+1)*.5,
                top=np.flatnonzero(cube.rails & (y>0) & (z>-.25)),
                floor=np.flatnonzero(cube.rails & (y<0) & (z>-.20)),
                pins=np.flatnonzero(cube.corners & cube.diagonals & (z>0)),
                spin=0., start=0, push=0., kick=5., snap=5., wake=5.,
                low=0., boat=1, pitch=.5, flip=1, lock=0.)


def add(rgb, i, col, a):
    j = np.flatnonzero(a>.009)
    p, w = i[j], a[j].astype(np.float32)
    for k in range(3):
        rgb[p,k] += col[k]*w


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",355,1110), spin=0., start=0, push=0.,
                 kick=5., snap=5., wake=5., low=0., lock=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["kick"] += dt
    v["snap"] += dt
    v["wake"] += dt
    if e.kick or s.drop:
        v["kick"] = 0.
        v["push"] += .095*s.drive
    if e.snap:
        v["snap"], v["flip"] = 0., -v["flip"]
    if h.note or f.pad["horn"].pressed:
        v.update(wake=0., boat=-v["boat"], pitch=h.pitch)
    if s.drop:
        v.update(start=e.beats, spin=0., push=0., wake=0.)
    n = e.beats-v["start"]
    rush = np.clip((10-s.since)/2,0.,1.)
    power = max(s.drive,rush)
    double = s.drops>=2 and (rush or (n//16)%2 and s.storm>.6)
    # The wheel dwells at each quay. Counterweights glide down while
    # the hydraulics take up the slack one impulse at a time.
    v["low"] += (min(1.,e.rumble)-v["low"])*(1-np.exp(-dt/.14))
    low = v["low"]
    turn = (-1 if f.pad["reverse lift"].active else 1)*(-1 if s.drops%2==0 else 1)
    step = v["push"]*(1-np.exp(-dt/.21))
    v["push"] -= step
    pace = (1+2.2*power)/64
    if s.storm>.58:
        pace = (1/12, 1/16, 1/8)[s.scene%3]
    if rush:
        pace = 1/8
    pause = 1-.72*abs(np.cos(2*v["spin"]))**6 if n//8%2 and not rush else 1.
    v["spin"] += turn*(TAU*dt*pace*pause+step*(1-rush))*f.knob["gearing"]
    a = v["spin"]
    v["lock"] += (low*power-v["lock"])*(1-np.exp(-dt/.3))
    # The water between the two bottom gates bulges out with the sub.
    i = v["floor"]
    u = v["rails"][i]
    d = abs(u)-(.11+.43*v["lock"]+.08*rush)
    near = np.where(v["depth"][i]>.75, 1., .48)
    add(rgb,i,c["canal"], (d<0)*(.32+.55*power)*near)
    add(rgb,i,c["water"], (abs(d)<.068)*near*(.46+.54*power))
    # Hydraulic rams slide in opposite directions on each kick.
    k = v["kick"]
    if k<1.25:
        i = v["posts"]
        y = v["height"][i]
        z = v["depth"][i]
        rod = (1-y if n//8%2 else y)-.74*min(1.,k)**.68
        force = min(1.,(1.25-k)*2)*(.23+.77*power)*np.where(z>0,1.,.48*rush)
        add(rgb,i,c["canal"], (abs(rod)<.125)*force)
        add(rgb,i,c["steel"], (abs(rod-.115)<.05)*force)
    # A snare sends the steel pawl across the gantry. Its teeth catch on
    # the offbeat, throwing little bright edges out of the blue metal.
    i = v["top"]
    u = v["rails"][i]*v["flip"]
    if n//16%2:
        u = abs(u)*2-1
    pawl = u+.75-1.56*min(v["snap"],1.)
    teeth = abs(u*3.5-np.rint(u*3.5))<.165
    add(rgb,i,c["steel"], teeth*(.1+power*(.24+.47*e.air)))
    add(rgb,i,c["steel"], (abs(pawl)<.31)*max(0.,1-v["snap"])*(.4+.6*power))
    i = v["pins"]
    add(rgb,i,c["water"], (np.sin(3*v["height"][i]+a*2)>0)*(.30+.46*low)*power*rush)
    # The end of the arm traces the square envelope of the wheel. Leave
    # a blue arc behind it, marked out in short steel gear teeth.
    i = v["front"]
    x, y = v["x"], v["y"]
    behind = ((a-v["angle"])*turn)%np.pi
    arm = (behind<.27+.32*power+.19*rush)
    add(rgb,i,c["canal"], arm*(.36+.45*power))
    add(rgb,i,c["steel"], arm*(np.sin(behind*32)>.42)*(.42+.25*power))
    build = .17+.83*min(1.,max(0.,s.togo/8))
    rgb *= s.light*build*(1-.21*h.shine)
    # Troughs translate but never rotate. As they touch a horizontal
    # beam the hull spreads along it. On a post it sits above the water.
    for axle in range(2 if double else 1):
        theta = a+axle*np.pi/2
        dx, dy = np.cos(theta), np.sin(theta)
        scale = .91/max(abs(dx),abs(dy))
        for side in (-1,1):
            bx, by = dx*scale*side, dy*scale*side
            horn = side==v["boat"] and axle==0
            lift = max(h.level, np.exp(-v["wake"]/.5)) if horn else 0.
            width = (.43+.12*lift+.105*rush)*(.77 if double else 1)
            depth = (.29+.09*low+.09*rush)*f.knob["draft"]
            along, up = abs(x-bx), y-by
            trough = (along<width)&(abs(up)<depth)
            hull = (along<width*.64) & (up>-.03) & (up<depth*.80)
            if abs(by)>.78:
                hull |= (along<width*.58)&(abs(up)<.19)
            edge = (up<-.04) & (up>-.135)
            glow = s.hero_light*(.47+.53*build)*(.72+.22*power+.20*rush)
            surround = (along<width+.135) & (abs(up)<depth+.115)
            rgb[i[surround]] *= .03
            rgb[i[trough]] = c["water"]*glow
            rgb[i[trough & edge]] = c["canal"]*glow
            rgb[i[hull]] = c["boat"]*glow*(1+.35*lift)
            if horn:
                wake = np.maximum(along/width, abs(up)/depth)
                arc = abs(wake-1.12-v["wake"]*(.95+v["pitch"]))
                add(rgb,i,c["foam"], (arc<.19)*max(0.,1-v["wake"])*glow)
                add(rgb,i,c["foam"], hull*lift*(abs(up-.13)<.06)*glow)
    rgb *= min(1.,.12+3.4*f.energy)
