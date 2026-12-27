"""Sunlight spins a Crookes mill. Four vanes show silver edges and a slice of black
glass, turning in little kicks. The voice aims a lemon shaft from the top left
through the spindle. In the lull the mill coasts to a stop under a moving glint.
The shaft forks at the drop and the vanes blur into two luminous hoops. The
second time the two sets of blades counter-rotate and trade their silver faces."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sun is Shining", "artist": "James Hurr, Ika Crossfield", "bpm": 125.0, "seconds": 209}
SWATCHES = {"lemon": "#ffe309", "honey": "#ff7500", "silver": "#c0e7ff", "glass": "#1456bc", "sun": "#fffacd"}
KNOBS = {"inertia": Knob(1., .3, 2.4), "aperture": Knob(1., .5, 1.55)}
PADS = {"split ray": Pad("hold", "lemon"), "spin up": Pad("fire", "silver")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    depth = cube.rails & (abs(z) < np.minimum(abs(x), abs(y)))
    i = np.flatnonzero(~depth)
    j = np.flatnonzero(depth)
    # Zero at noon. Units are quarter turns, so a vane occupies part of one edge.
    angle = (np.arctan2(x[i], y[i]) * (2/np.pi)).astype(np.float32)
    return dict(hero=Hero("voice", 490, 1350), score=Score(), rim=i, angle=angle,
                front=z[i] > 0, outer=np.maximum(abs(x[i]), abs(y[i])) > .93,
                rods=j, depth=(1-z[j])*.5, left=x[j]<0, top=y[j]>0,
                turn=0., speed=0., thrust=0., kick=9., clap=9., side=1,
                ray=-.48, target=-.48, strike=9., age=0., start=0, boost=9., drops=0)


def draw(rgb, i, tone, power):
    k = np.flatnonzero(power > .015)
    rgb[i[k]] += power[k, None] * tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 490, 1350), turn=0., speed=0., thrust=0., kick=9.,
                 clap=9., boost=9., strike=9., start=0, drops=0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=.5, speed=.68, drops=s.drops)
        if f.track and f.track.phrase:
            v["drops"] = sum(p.kind == "chorus" and (not k or f.track.phrases[k-1].kind != "chorus")
                             for k,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    second = v["drops"] >= 2
    act = (s.scene+2*second)%4
    v["age"] += b
    v["boost"] = 0. if f.pad["spin up"].pressed else v["boost"] + b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["side"] *= -1
    v["strike"] += b
    if h.note or (h.on and v["strike"]>.35 and abs(h.pitch-v.get("pitch", .5))>.21):
        v.update(strike=0., pitch=h.pitch)
        v["target"] = (.14 + .82*h.pitch)*(-1 if (n//8)%2 == 0 else 1)
    v["ray"] += (v["target"]-v["ray"])*(1-np.exp(-b/.115))
    sun = max(h.level, np.exp(-v["strike"]/.48))
    blur = max(0., min(1., (10-s.since)/2, s.since*3+.48), min(1., (5-v["boost"])/2))
    load = max(s.drive, blur)
    # Turn by measured impulses. Let the shaft spin freely when a phrase ends.
    if e.kick:
        v["thrust"] += .15*load
    if h.note:
        v["thrust"] += .07+.1*h.pitch
    speed = .014 + .13*load + .08*s.storm + .05*sun + .29*blur
    v["speed"] += (speed-v["speed"])*(1-np.exp(-b/(.74*f.knob["inertia"])))
    step = v["thrust"]*(1-np.exp(-b/.15))
    v["thrust"] -= step
    if not f.freeze:
        v["turn"] += (-1 if f.reverse else 1)*(b*v["speed"]+step)
    a, i, front = v["angle"], v["rim"], v["front"]
    turn = v["turn"]
    if act == 1:
        turn += .23*np.sin(v["age"]*np.pi/2)
    # Separate the two rotors in depth. Later the reflected rotor runs in reverse.
    offset = np.where(front, turn, .5 + turn*(-1 if second or n//16%2 else 1))
    if act == 3:
        offset = offset + np.where(v["outer"], 0., .25*e.rumble)
    d = a-offset
    d -= np.rint(d)
    face = np.where(front, 1., (.17+.30*load)*v["outer"])
    width = .094 + .047*e.rumble + .04*load + .106*blur
    if act == 2:
        width = width + .055*np.cos(a*np.pi)
    panel = np.clip((width-abs(d))*45,0,1)
    # A black half, a cold lip, then the broad silver reflecting face.
    lip = np.clip((.036+.029*e.air-abs(d+width*.72))*55,0,1)
    bright = np.clip((d+.035)*22,0,1)
    shine = (.24+.23*load+.16*blur+.14*e.rumble)*face
    draw(rgb,i,c["glass"], panel*(1-bright)*shine)
    draw(rgb,i,c["silver"], panel*bright*shine)
    draw(rgb,i,c["lemon"], lip*face*(.46+.42*load))
    # The depth struts transmit the kick from the axle. A clap sends
    # a reflection back down the other diagonal through the moving glass.
    j, z = v["rods"], v["depth"]
    pair = v["left"] ^ v["top"]
    k = v["kick"]
    stroke = np.clip(1-abs(z-1.38*k+.04)/.25,0,1)
    draw(rgb,j,c["honey"], stroke*load*np.where(pair == bool(n%2),1.,.14))
    gleam = np.clip(1.5-abs(z-1+v["clap"]*1.9)*5,0,1)
    draw(rgb,j,c["silver"], gleam*load*(pair == (v["side"]>0)))
    # Hats catch on the outer bevel, between the dark and the silver.
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    draw(rgb,i,c["sun"], (abs(d-.26)<.075)*v["outer"]*face*hat*load)
    build = min(1., .22+.78*s.togo/8)
    rgb *= s.light*build
    # Incoming ray and its reflection. The syllable changes the angle,
    # the drop splits the reflection in two.
    angle = v["ray"] + .105*np.sin(.54*v["age"])
    distance = abs(a-angle)
    gap = np.minimum(distance,abs(2-distance))
    if blur or f.pad["split ray"].held or (second and s.storm>.7):
        gap = np.minimum(gap, abs(1-gap)) if not second else np.minimum(gap, abs(1-abs(a+angle)))
    radius = (.11+.085*sun-.042*blur)*f.knob["aperture"]
    halo = np.clip((radius+.059-gap)*21,0,1)*front
    core = np.clip((radius-gap)*32,0,1)*front
    glow = (.52+.58*sun)*s.hero_light*(.52+.48*build)
    rgb[i] *= (1-.92*halo[:,None])
    draw(rgb,i,c["honey"], (halo-core)*glow)
    draw(rgb,i,c["lemon"], core*glow)
    draw(rgb,i,c["sun"], (gap<radius*.36)*front*sun*glow)
    rgb *= min(1., .18+3*f.energy)
