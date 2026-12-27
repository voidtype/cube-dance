"""Rockin’ at the fair after closing. Two gold riders bob on each syllable inside
a peach swingboat. Bass raises the swing, kicks pump the footboards and a clap
rings the bulbs above them. The chorus takes the boat all the way over the top.
On the return trip its reflection breaks loose and loops the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rockin’", "artist": "The Weeknd", "bpm": 113.0, "seconds": 232}
SWATCHES = {"boat": "#ff713b", "velvet": "#6514d8", "bulb": "#cd69ff",
            "pair": "#ffdc14", "glint": "#fff6ad"}
KNOBS = {"swing": Knob(1, .35, 1.55), "seats": Knob(1, .65, 1.65)}
PADS = {"loop": Pad("fire", "boat"), "twins": Pad("toggle", "bulb")}
TAU = 2*np.pi


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    track = cube.posts | cube.corners | (np.abs(z) > np.abs(x))
    hoops = []
    for side in (1, -1):
        i = np.flatnonzero(track & (z*side > 0))
        a = np.arctan2(x[i], -y[i])
        # Separate the riders from the hull on the two rims of the truss.
        inner = np.maximum(abs(x[i]), abs(y[i])) < .92
        hoops.append((i, a, inner, np.cos(21*a) > .23))
    i = np.flatnonzero(~track)
    return dict(hero=Hero("voice", 300, 935), score=Score(), hoops=hoops,
                rails=(i, z[i], y[i]>0, x[i]>0), swing=0., angle=0., arc=.52,
                kick=8., clap=8., lift=8., turns=0., side=1, seat=1, low=0., lap=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,935), kick=8., clap=8., lift=8., turns=0., lap=0., angle=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    show = max(0., min(1., (12-s.since)/3))
    drive = max(show, s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.24))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    if e.snap:
        v["side"] *= -1
    v["lift"] += dt
    if h.note:
        v["lift"], v["seat"] = 0., -v["seat"]
    voice = max(.65*h.level, np.exp(-v["lift"]/.45))
    if s.drop or f.pad["loop"].pressed:
        v["turns"] = 16. if s.drop else 4.
        v["lap"] = v["angle"]
    twin = (s.drops >= 2) ^ f.pad["twins"].active
    # A pendulum accelerates through bottom dead centre. Release the brake
    # at the chorus, then catch it exactly where the free swing resumes.
    pace = 1 if drive>.48 else .5
    v["swing"] += dt*pace*TAU/(4 if s.scene%3 == 2 else 8)
    amp = .41 + (.52 + .21*(e.beats//16%4) + .61*low)*drive + .65*e.lift
    v["arc"] += (amp-v["arc"])*(1-np.exp(-dt/.7))
    rest = v["arc"]*f.knob["swing"]*np.sin(v["swing"])
    if v["turns"]>0:
        v["turns"] -= dt
        direction = -1 if twin else 1
        v["lap"] += direction*dt*TAU*(.25 + .125*(twin and v["turns"] < 8))
        v["angle"] = v["lap"] + np.arctan2(np.sin(rest-v["lap"]), np.cos(rest-v["lap"]))*max(0.,1-v["turns"])
    else:
        v["angle"] = rest
    build = .25+.75*max(0.,min(1.,s.togo/8))
    alive = min(1.,.18+f.energy*3)
    power = alive*build*s.light
    k, clap = v["kick"], v["clap"]
    i, z, top, right = v["rails"]
    # Two footboards run from the crowd to the axle. The clap races back
    # along the upper stays, one starting a fraction later than the other.
    delay = (right == (v["side"]>0))*.18
    pump = abs(z-.77+2.45*k)<(.18+.15*low)
    bell = abs(z+.76-2.65*(clap-delay))<.24
    lit = i[np.where(top,bell,pump)]
    rgb[lit] += c["bulb"]*((.15+.78*drive)*power)
    for rear,(i,a,inner,bulbs) in enumerate(v["hoops"]):
        angle = v["angle"]
        if rear:
            angle = -angle if twin or e.beats//8%2 else angle+.42*np.sin(v["swing"]-.6)
        u = a - (angle+np.pi)%TAU + np.pi
        u -= TAU*np.rint(u/TAU)
        r = abs(u)
        width = .57+.09*drive+.21*low+.16*show
        if rear:
            width *= .43+.26*show+.09*twin
        scale = (.13+.46*drive+.25*show) if rear else 1.
        # Scalloped violet canopy hangs opposite the hull. The snare
        # splits its centre and sends two lit bulbs to the tips.
        canopy = np.pi-r
        if not rear or show:
            rim = (canopy<.28+.59*low+.23*show) & bulbs
            ring = (abs(canopy-.12-1.52*clap)<.155) & (canopy<1.26)
            rgb[i[rim]] += c["velvet"]*((.54+.46*drive)*power*scale)
            rgb[i[ring]] += c["bulb"]*(power*scale*(.32+.68*drive))
        end = (r>width+.085) & (r<width+.16+.17*e.thump) & (not rear)
        hull = (r<width) & (~inner | (r>.46))
        tone = c["bulb"] if rear else c["boat"]
        rgb[i[hull]] += tone*((.62+.26*drive+.25*show)*power*scale)
        rgb[i[end]] += tone*((.4+.55*e.thump)*power)
        if not rear or (twin and show):
            # A sung syllable rocks the pair on the seat, with a little
            # extra height for the singer's side. Dark space between them.
            d = abs(u-.09*voice*v["seat"])-.26*f.knob["seats"]
            seat = abs(d)<.09+.06*voice
            hot = seat & ((u>0)==(v["seat"]>0))
            rgb[i[seat]] = c["pair"]*(.84+.28*voice)*scale*alive*s.hero_light
            rgb[i[hot]] += c["glint"]*voice*scale*alive*s.hero_light
    f.light("loop",c["boat"],.25+.75*(v["turns"]>0))
