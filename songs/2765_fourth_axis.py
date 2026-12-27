"""Hypercube. Two squares fit one inside the other on the front truss, cobalt outside,
acid lime inside. Every synth note grabs a vertex and pulls a third arm out behind it.
The bass stretches the two frames in opposite directions. On the drop the hidden cube
punches through and becomes the outside. Then the halves turn independently, and
finally all four vertices telescope at once. In the break only the hinged outlines hang."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hypercube - Original Mix", "artist": "EQlizion, Ordure", "bpm": 176.0, "seconds": 265}
SWATCHES = {"blue": "#183aff", "lime": "#b6ff05", "core": "#edffcb", "uv": "#5121ff"}
KNOBS = {"reach": Knob(1., .45, 1.45), "parallax": Knob(1., 0., 2.)}
PADS = {"invert": Pad("toggle", "blue"), "extrude": Pad("fire", "lime")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # Project each corner of the near square down its three incident beams.
    # On the front the inner and outer chords actually lie on different squares.
    depth = cube.rails & (np.abs(z) < np.abs(x))
    upright = cube.posts
    axis = np.where(upright, y, x)
    outer = np.where(upright, abs(x), abs(y)) > .89
    outer = np.where(cube.corners, abs(x)+abs(y)>1.76, outer)
    arm = np.where(cube.corners, .09, 1-abs(axis))
    corner = np.where(y>0, np.where(x>0,1,0), np.where(x>0,2,3))
    return dict(score=Score(), hero=Hero("lead", 300, 785), arm=arm, corner=corner,
                side=np.where(x>0, 1., -1.).astype('f'), outside=outer,
                post=upright, diag=cube.diagonals, front=(z>0)&~depth,
                back=(z<0)&~depth, depth=depth, along=(1-z)*.5,
                top=(y>0), clock=0., note=9., pitch=.5, vertex=0, origin=0,
                kick=9., snap=9., throw=99., step=0, bass=0., flip=1)


def paint(rgb, mask, colour, strength):
    i = np.flatnonzero(mask)
    if np.ndim(strength):
        rgb[i] += colour * strength[i,None]
    else:
        rgb[i] += colour * strength


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",300,785), clock=0., note=9., kick=9., snap=9.,
                 throw=99., step=0, bass=0., origin=0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        a["origin"] = e.beats
    n = e.beats-a["origin"]
    block = n//8
    a["clock"] += dt
    a["throw"] = 0. if s.drop or f.pad["extrude"].pressed else a["throw"]+dt
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+dt
    a["snap"] = 0. if e.snap else a["snap"]+dt
    if e.snap:
        a["flip"] *= -1
    a["note"] += dt
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["note"]>.27):
        a["step"] += 1
        a["pitch"], a["note"] = h.pitch, 0.
        # Pitch chooses the level. The two ends of each register alternate.
        side = (a["step"]+block)%2
        a["vertex"] = side if h.pitch > .39 else 3-side
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.12))
    low = min(1.,a["bass"])
    v, r, front, outer = a["corner"], a["arm"], a["front"], a["outside"]
    top, post, u = a["top"], a["post"], a["along"]
    launch = max(0.,min(1.,(9-a["throw"])/2))
    go = max(s.drive, launch)
    mode = (s.scene+max(0,s.drops-1))%3
    # Inversion travels from the back along the depth chords. On later drops
    # split the hinge horizontally, then along the two diagonals.
    shift = (1-u)*1.55
    if s.drops == 2:
        shift = shift + .85*top
    elif s.drops >= 3:
        shift = shift + .55*(v%2)
    travel = a["throw"]-shift
    flip = (s.drops%2==1) ^ f.pad["invert"].active ^ (travel<0)
    if n//16%2:
        flip ^= top if mode == 1 else post
    inner = outer == flip
    pair = (v%2 == ((n//(2 if mode==0 else 4)+block)%2))
    if mode == 1:
        pair = top ^ bool(n//2%2)
    if mode == 2:
        pair = (a["side"]>0) ^ bool(n//2%2)
    phase = a["clock"]*(.39+go*.46)
    drift = .14*np.sin(phase+v*1.57)
    reach = f.knob["reach"]
    # One square expands from its corners, the other folds in from mid-edge.
    size = (.25+.24*go+.23*low+drift)*reach
    frame = (r<size) & (pair | (launch>.2)) & ~inner & ~a["diag"]
    inset = abs(r-(.64-.31*low+drift*f.knob["parallax"])) < (.09+.095*go)*reach
    inset &= inner & (~pair | post | (launch>.3))
    if not s.drops and not launch:
        inset &= post if block%2 else ~post
    steady = (.39+.34*go+.23*launch)*(1-.22*h.shine)
    paint(rgb,front & frame,c["blue"],steady)
    paint(rgb,front & inset,c["lime"],steady*.85)
    paint(rgb,a["back"] & frame & (pair ^ post) & (s.drops>0),c["uv"],.07+.28*go)
    # Bass opens the fourth axis. A fat moving block connects matching vertices.
    gap = abs(u-(.52+.31*np.sin(phase*.77+a["side"]*1.5)+.12*low))
    paint(rgb,a["depth"] & (gap<.065+.125*low) & (pair | (launch>.2)),c["blue"],.22+.64*go)
    if a["throw"] < 8:
        wave = abs(travel-1.1*(np.floor(np.maximum(travel,0)/1.1)+.18))
        paint(rgb,a["depth"] & (wave<.16) & (travel>-.12),c["lime"],.84*launch)
        paint(rgb,front & a["diag"] & (pair | (travel<.7)),c["blue"] if s.drops%2==0 else c["lime"],.93*launch)
    # Kick folds the bottom rail in two. The snare tears a right angle off
    # the roof and pulls it down one post, switching hands on each hit.
    k, j = a["kick"], a["snap"]
    if k<1.15:
        hit = abs(r-min(1.,1.42*k)) < .34
        paint(rgb,~top & front & hit & (~post | ((block%2==1) & outer)),c["lime"],
              (.16+.46*go)*min(1.,(1.15-k)*3))
    if j<1.3:
        cut = top & (a["side"]==a["flip"]) & (r<.94-.78*j)
        paint(rgb,cut & front,c["core"],(.22+.46*go)*np.exp(-j*2.3))
        paint(rgb,a["depth"] & top & (abs(u-j)<.14) & (a["side"]!=a["flip"]),c["uv"],.85*go)
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,3*e.air)
    paint(rgb,a["diag"] & front & ~pair,c["core"],hat*go*.4)
    build = min(1.,max(0.,s.togo/8))
    rgb *= s.light*(.24+.76*build)
    # A single hot three-armed vertex, a hole behind its tips. A held tone
    # sustains it and its opposite number answers across the second square.
    note = max(h.level, np.exp(-a["note"]/.57))
    vertex = v==a["vertex"]
    d = np.where(a["depth"], 2.4*u, r)
    length = (.30+.43*note+.16*a["pitch"])*reach
    solid = vertex & (front | a["depth"]) & (d<length)
    paint(rgb,solid,c["lime"],(.44+.62*note)*s.hero_light)
    paint(rgb,solid & ((d>length-.18) | a["diag"]),c["core"],note*s.hero_light)
    if s.drops and go>.4:
        paint(rgb,front & (v==(a["vertex"]^2)) & inner & (r<length*.85),
              c["lime"],note*.58*s.hero_light)
    rgb *= (.18+.82*min(1.,3*f.energy))*(.92+.04*launch)
