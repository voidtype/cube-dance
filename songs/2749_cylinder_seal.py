"""Babylon. A cylinder seal printing in red clay. Every high cry rolls it
forward, cutting a broad wedge or a fork in the clay according to pitch.
The bass prises the cuts open. Kicks press out the excess at the foot,
snares shear it off the lintel. The tablet cools in the quiet passages.
At the first drop the seal breaks in two and prints in both directions.
Four shards run back into one on the return, leaving mirror writing.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Babylon", "artist": "DC Breaks", "bpm": 174.0, "seconds": 322}
SWATCHES = {"clay": "#dd2311", "kiln": "#ff490c", "cut": "#ff9871", "bone": "#fff2d8", "jade": "#00e2aa"}
KNOBS = {"pressure": Knob(1., .45, 1.42), "marks": Knob(1., .4, 1.8)}
PADS = {"split": Pad("fire", "jade"), "mirror": Pad("toggle", "clay")}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    outer = (np.abs(cube.xyz)>1.27).sum(1)
    face = np.flatnonzero((z>.78) & (cube.posts | cube.corners | (abs(x)<.8)))
    # 16 impressions round the front. Project along the square so that the
    # four strips on an edge can print different lengths from the same nib.
    a, b = x[face], y[face]
    r = np.maximum(abs(a), abs(b))
    u = np.where(abs(a)>abs(b), np.where(a>0, 4+b/r, -b/r),
                 np.where(b>0, 6-a/r, 2+a/r))*2
    u = (u+.5)%16
    cell = u.astype(int)
    lane = (outer[face]*.5).astype(np.float32)
    depth = np.flatnonzero(cube.rails & (abs(x)>.8))
    rear = np.flatnonzero((z<-.8) & (cube.posts | cube.corners) & (outer>=1))
    return dict(score=Score(), hero=Hero("lead",385,1210), face=face, cell=cell,
                u=u, local=u-cell.astype(np.float32), lane=lane,
                step=np.arange(16), heat=np.zeros(16,np.float32), fork=np.zeros(16,bool),
                depth=depth, travel=cube.xyz01[depth,2], upper=y[depth]>0,
                right=x[depth]>0, rear=rear, height=cube.xyz01[rear,1],
                trim=cube.diagonals[face], clock=0., kick=9., slap=9., hit=9.,
                split=99., start=0, pitch=.5, low=0., place=4, pos=4., side=1, pair=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",385,1210), kick=9., slap=9., hit=9., split=99.,
                 start=0, place=4, pos=4., clock=0., side=1, pair=False, low=0.)
        v["heat"].fill(0)
        v["fork"].fill(False)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["side"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    v["hit"] += b
    v["split"] += b
    if s.drop or f.pad["split"].pressed:
        v.update(split=0., start=e.beats, place=4, pos=4., hit=0., pair=s.drops>=2)
        if s.drop and f.track and f.track.phrase:
            v["pair"] = any(p.kind=="chorus" and p.time < f.track.phrase.time
                            for p in f.track.phrases)
        v["heat"].fill(.84)
        v["fork"][:] = v["step"]%2 == 0
    k, snap, age = v["kick"], v["slap"], v["split"]
    n, low, t = e.beats-v["start"], v["low"], v["clock"]
    fan = min(1., max(0., (10-age)/2))
    go = max(s.drive, fan)
    turn = (n//8%2) ^ f.pad["mirror"].active
    way = -1 if turn else 1
    style = (s.scene+int(v["pair"]))%3
    both = (n//16%2 or s.storm>.6) and go>.45
    second = v["pair"] and fan>0
    # Each new impression remembers its shape after the roller leaves.
    v["heat"] *= np.exp(-b/((3.2+7*go)*f.knob["marks"]))
    note = h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["hit"]>.28)
    if note:
        v["hit"], v["pitch"] = 0., h.pitch
        v["place"] += way*(1+int(h.pitch>.53)+int(style==2))
    elif e.beat and v["hit"]>1. and go>.4:
        v["place"] += way
    v["pos"] += (v["place"]-v["pos"])*(1-np.exp(-b/.105))
    pos = v["pos"]
    if age<8:
        # Departure from the floor, reunion at the crown. The second pair
        # starts on the crown and meets the first pair at each side.
        roll = 8*(1-(1-age/8)**1.45)
        pos = 4+way*(8-roll if second else roll)
        v["place"], v["pos"] = round(pos), pos
    heads = [pos]
    if both or fan:
        heads.append(8-pos if style!=2 or fan else pos+8)
    if second and age<5:
        heads.extend((pos+8, 16-pos))
    shine = max(np.exp(-v["hit"]/.41), .68*h.level)
    for centre in heads:
        j = int(round(centre))%16
        v["heat"][j] = 1.
        if note or fan:
            v["fork"][j] = v["pitch"]>.42 if not fan else (n+j)%3==0

    # Wedges taper one truss rod at a time. The tail is forked by the
    # higher notes. The sub opens a dark incision down the centre.
    i, cell, u = v["face"], v["cell"], v["u"]
    local = v["local"] if not turn else 1-v["local"]
    hot = v["heat"][cell]
    width = (.24+.36*v["lane"]+.19*low)*f.knob["pressure"]
    slit = v["fork"][cell] & (abs(local-.32)<.06+.07*low)
    mask = (local<width) & ~slit
    baked = (.22+.49*go+.24*low)*(.54+.46*hot)
    # A few untouched impressions remain visible in raking light.
    ridge = (local<.12) & (hot<.32)
    rgb[i] = c["clay"]*(mask*baked*(hot>.13))[:,None]
    rgb[i] += c["kiln"]*(ridge*(.38+.45*go))[:,None]
    rgb[i] += c["cut"]*((local<.105)*hot*(.48+.45*go))[:,None]
    # The snare takes a bite out of one upper corner and tosses a chip away.
    chip = abs(u-(10.5 if v["side"]>0 else 14.5))
    rgb[i] += c["cut"]*((abs(chip-.98*snap)<.45)*max(0.,1.-snap)*go*.78)[:,None]
    # A second, broken relief on the far side catches the bass.
    i = v["rear"]
    notch = (v["height"]*(5+style)+.5*turn)%1
    rgb[i] = c["clay"]*((notch < .2+.39*low)*go*.70)[:,None]

    # Press and chip. The kick squeezes the clay toward the crowd.
    # The snare shears the opposite way across the upper pair of rails.
    i, d, up = v["depth"], v["travel"], v["upper"]
    side = v["right"] == (v["side"]>0)
    down = 1-d if style!=2 else abs(d-.5)*2
    kick = (abs(down-(.87-min(1.,k*1.42))) < .17+.10*low)*max(0.,1-k)
    chip = (abs(d-(.84-1.32*snap)) < .18)*np.where(side, 1., .47)*max(0.,1-snap)
    block = ((d*5+.45*turn)%1 < .19+.22*low) & (d>.31)
    rgb[i] += c["clay"]*(block*(.19+.57*go))[:,None]
    rgb[i] += c["kiln"]*(kick*~up*(.24+.86*go))[:,None]
    rgb[i] += c["cut"]*(chip*up*(.28+.66*go))[:,None]
    hat = max(0., 1-abs(f.audio.beat-.5)*6)*e.air
    rgb[i] += c["bone"]*((d*8%1<.17)*up*hat*.64)[:,None]
    dim = min(1.,.15+.85*max(0.,s.togo/8))
    rgb *= s.light*dim

    # A jade roller, with a dark groove between two ivory rims.
    i, u = v["face"], v["u"]
    distance = np.full_like(u, 9.)
    for centre in heads:
        off = abs(u-(centre+.5)%16)
        np.minimum(distance, np.minimum(off,16-off), out=distance)
    radius = .69+.28*shine+.28*fan
    body = distance<radius
    rims = abs(distance-radius*.78)<.105
    seam = abs(distance-.28*radius)<.065
    light = (.53+.44*shine+.26*fan)*s.hero_light*dim**.45
    rgb[i] *= (distance>radius+.24)[:,None]
    rgb[i] += (c["jade"]*(body & ~seam)[:,None]*.91 +
               c["bone"]*(rims | (distance<.17))[:,None])*light
    rgb[i] += c["bone"]*(v["trim"]*(distance<radius)*shine*.6*s.hero_light)[:,None]
    rgb *= min(1., .18+3*f.energy)
