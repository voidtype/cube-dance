"""A sheet of copper curls down the left upright, round the bow and up into a
great purple bell on the right. Each horn attack lifts a separate pearl key.
The kick blows a slug of air round the bend, bass fattens the bore and snare
turns the bell inside out. A dented sound ring peels off at the drop, kicking
the horn back into the cube. Next time two horns honk across each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "iLLpHonics", "artist": "GRiZ", "bpm": 180.0, "seconds": 316}
SWATCHES = {"bell": "#8930ff", "copper": "#ff570e", "lip": "#ffb644",
            "pearl": "#fff2c9", "bore": "#500acb"}
KNOBS = {"flare": Knob(1, .5, 1.5), "dent": Knob(1, 0, 2)}
PADS = {"honk": Pad("fire", "lip"), "duet": Pad("toggle", "bell")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    r = np.maximum(abs(x), abs(y))
    # Angular length on the square, with a seam above the mouthpiece.
    a, b = x/r, y/r
    u = np.where(b >= abs(a), -.5*a, np.where(a <= -abs(b), 1-.5*b,
                 np.where(b <= -abs(a), 2+.5*a, 3+.5*b))) % 4
    # Separate the outside and inside rods of the tubing.
    shapes = []
    for q in (u, (4-u)%4):
        local = np.where(q<2,q-1,3-q)
        slot = np.clip(np.rint(local/.246).astype(int)+1,0,2)
        dist = abs(local-(slot-1)*.246).astype(np.float32)
        keys = np.flatnonzero((dist<.116)&(z>.79))
        shapes.append((q, keys, (slot+3*(q>2))[keys], dist[keys],
                       np.sin(7*q), np.cos(7*q), np.sin(8*q), np.cos(8*q)))
    return dict(shapes=shapes, score=Score(), hero=Hero("lead", 285, 830), u=u, z=z, x=x, y=y,
                rim=r>.932, seam=cube.diagonals, grain=cube.rng.random(cube.n).astype(np.float32),
                keys=np.zeros(6, np.float32), key=0, pitch=.5, age=9., beat=0,
                clock=0., air=9., snap=9., puff=9., pressure=0., flip=1)


def paint(rgb, colour, power):
    power = power.astype(np.float32, copy=False)
    for j in range(3):
        rgb[:, j] += colour[j]*power


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",285,830), air=9., snap=9., puff=9., age=9.,
                 pressure=0., clock=0., beat=0, flip=1)
        v["keys"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v["beat"] = e.beats
    n = e.beats-v["beat"]
    v["age"] += dt
    v["keys"] *= np.exp(-dt/.56)
    if h.note or (h.on and v["age"]>.32 and abs(h.pitch-v["pitch"])>.17):
        key = int(np.clip(5.99*h.pitch,0,5))
        if key == v["key"]:
            key = (key+3)%6
        v.update(key=key, age=0., pitch=h.pitch)
        v["keys"][key] = 1.
    if h.on:
        v["keys"][v["key"]] = max(v["keys"][v["key"]], .7*h.level)
    v["air"] = 0. if e.kick or s.drop else v["air"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["clock"] += dt*(.23+.48*s.drive)
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-dt/.19))
    bass = float(v["pressure"])
    if e.snap:
        v["flip"] *= -1
    echo = s.drops and s.storm>.6 and n%8==0 and e.beat and h.shine>.16
    v["puff"] = 0. if s.drop or f.pad["honk"].pressed or echo else v["puff"]+dt
    puff = v["puff"]
    boost = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive, boost)
    duet = f.pad["duet"].active or (s.drops>0 and s.drops%2==0 and s.storm>.45)
    mirror = (n//16+s.scene+s.drops//2)%2
    x, y, z = v["x"], v["y"], v["z"]
    u, keys, index, d, sine, cosine, dent, dent2 = v["shapes"][mirror]
    front = z>.79
    # The horn recoils a whole edge into the frame. Its front outline stays put.
    recoil = max(0., 1.-abs(1.-puff*1.55))**.7
    back = (abs(z-(.91-1.82*recoil))<.21) & ~front
    pipe = front | back
    reach = 3.58 if s.drops else min(3.58, .7+v["clock"]*.35)
    if s.calm>5:
        reach = min(reach, 2.9+.66*np.sin(v["clock"]))
    air = v["air"]
    wind = np.abs(u-(.39+2.85*air))
    # Sliding gaps show the bend under tension, then close on the downbeat.
    throat_end = .58+.35*float(np.sin(v["clock"]*.67))
    gap = abs(u-2-.45*float(np.sin(v["clock"]*1.3)))
    body = (u>throat_end+.11) & (u<reach) & pipe & ((gap>.46) | (wind<.4) | (boost>.3))
    skin = v["rim"] | (wind < .39) | (np.abs(u-2)<.18+.52*bass)
    gleam = .5+.5*(sine*float(np.cos(3*v["clock"]))-cosine*float(np.sin(3*v["clock"])))
    # A thin unrolled strip at rest. The bass rolls it tight around a dark bore.
    paint(rgb,c["copper"],body*skin*(.24+.21*gleam+.17*go+.21*boost))
    paint(rgb,c["lip"],body*(wind<.36)*(.37+.56*go)*(1-.6*wind.clip(0,1)))
    fold = gap
    paint(rgb,c["bell"],(fold<.08+.31*bass)*(.45+.52*bass)*pipe*~v["rim"])
    # Snare opens the flared end, throwing the rim over the top rails.
    flare = (.14+.13*bass+.31*e.crack+.19*boost)*f.knob["flare"]
    throat = np.abs(u-3.33-.24*float(np.sin(.76*v["clock"])))
    if duet:
        throat = np.minimum(throat,np.abs(u-.52))
    bell = (throat<flare) & (z> .79-.65*recoil) & (reach>2.5)
    rgb[bell] *= .15
    paint(rgb,c["bell"],bell*(.59+.39*h.level+.25*boost))
    paint(rgb,c["lip"],(np.abs(throat-flare)<.065)*pipe*(reach>2.5)*(.59+.4*e.crack))
    slap = np.abs(z-.87+1.8*v["snap"])
    paint(rgb,c["bell"],(slap<.32)*(y>.79)*(.4+.6*go))
    if n//8%2 or duet:
        paint(rgb,c["lip"],(slap<.16)*(y<-.79)*go)
    # Reflections in the distant brass are broken by gaps in the tubing.
    if go>.1 and (n//8%2 or boost):
        q = u+v["flip"]*.26*v["clock"]
        bend = np.abs(q-np.rint(q))
        paint(rgb,c["bore"],(z<-.78)*(bend<.048+.05*bass)*(~v["rim"] | (boost>.1))*go*(.51+.31*s.storm))
    paint(rgb,c["pearl"],v["seam"]*(y>0)*(v["grain"]>.53)*e.air*go)
    # Corrugated front of the sound wave, first one ring, then a folding pair.
    if puff<3.2:
        tilt = (x*(-1 if mirror else 1)+y)*.16
        if duet:
            tilt = abs(x)*.23-y*.15
        lag = z+tilt+.15*f.knob["dent"]*(dent*float(np.cos(3*puff))+dent2*float(np.sin(3*puff)))-(.94-.82*puff)
        band = np.clip((.41-np.abs(lag))*12,0,1)*min(1.,3.2-puff)
        paint(rgb,c["bell"],band*.84)
        paint(rgb,c["lip"],band*(np.abs(lag)<.14)*1.07)
    rgb *= s.light*(.21+.79*min(1.,s.togo/8))*(1-.16*h.shine)
    # Three keys on each upright. Open ones have a pearl rim and purple hole.
    lift = v["keys"][index]
    if duet:
        lift = np.maximum(lift, .83*v["keys"][(index+3)%6])
    key = (d<.047+.067*lift)
    spots = keys[key]
    face = (.24+.62*lift[key])[:,None]*c["bell"]
    face += (((d[key]<.029) | (d[key]>.065))*lift[key]*1.5)[:,None]*c["pearl"]
    rgb[spots] = rgb[spots]*.09+face*s.hero_light
    rgb *= (.18+.82*min(1.,3.4*f.energy))
