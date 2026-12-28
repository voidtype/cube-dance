"""Light It Up. A black dashboard lighter with a cherry leak at the lip.
Each vocal attack exposes another hot length of element. The kick punches it
back into the dash, and the snare spits hot filings along the socket. It pops
out at the chorus and winds white gold from the inside turn to the outside.
Stamp it into a corner and watch the brand cool. Two ends race on the last pop."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Light It Up", "artist": "The Offspring", "bpm": 167.0, "seconds": 172}
SWATCHES = {"cherry":"#df0711", "wire":"#ff5100", "hot":"#ffac42", "ash":"#98738e"}
KNOBS = {"winding":Knob(1.,.4,2.), "burn time":Knob(1.,.45,1.6)}
PADS = {"pop":Pad("fire","hot"), "brand":Pad("fire","wire")}


def setup(cube):
    x,y,z = cube.xyz.T
    r = np.maximum(abs(x),abs(y))
    # Unroll the two square paths, from noon clockwise. On the corners,
    # each turn takes the two outside edges that meet its matching rods.
    u, w = x/np.maximum(.01,r), y/np.maximum(.01,r)
    dial = np.where(w>=abs(u),u,np.where(u>=abs(w),2-w,np.where(w<=-abs(u),4-u,6+w)))%8
    i = np.flatnonzero((z>.97) & ~cube.diagonals & (r>.96))
    inner = r[i]<1.15
    face = (i,dial[i],inner, z[i]>1.15)
    j = np.flatnonzero(cube.rails & (abs(z)<.995) & (abs(x)>.99))
    k = np.flatnonzero((z<-.99) & cube.edges & (r>1.16))
    marks = []
    for corner in (7,1,3,5,6,0,2,4):
        d = np.linalg.norm(cube.xyz-cube.corner_xyz[corner],axis=1)
        m = np.flatnonzero(d<1.16)
        marks.append((m,d[m],cube.diagonals[m],cube.rng.random(len(m)).astype("f")))
    return dict(hero=Hero("voice", 525, 1060), score=Score(), face=face, barrel=(j, z[j], np.sign(x[j]*y[j])),
                back=(k,dial[k]), marks=marks, burns=np.full(8,90.), age=99., strike=9., spit=9.,
                step=0, hot=0., turn=0., target=0., start=0, double=False, place=0, bass=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v["burns"][:] = 90.
        v.update(hero=Hero("voice",525,1060),age=99.,strike=9.,spit=9.,step=0,hot=0.,turn=0.,
                 target=0.,start=0,double=False,place=0,bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["burns"] += b/f.knob["burn time"]
    if s.drop:
        v["start"] = e.beats
        v["double"] = s.drops>1 or bool(f.track and f.track.phrase and
            any(p.kind=="chorus" and p.time<f.track.phrase.time for p in f.track.phrases))
    pop = s.drop or f.pad["pop"].pressed
    if pop:
        v.update(age=0.,place=0,step=0,turn=0.,target=0.)
    else:
        v["age"] += b
    age = v["age"]
    n = e.beats-v["start"]
    fan = max(0.,min(1.,(10-age)/2))
    drive = max(s.drive,fan)
    out = fan or (s.drops and s.storm>.66)
    twin = v["double"] and out
    act = s.scene%4
    v["strike"] = 0. if e.kick or pop else v["strike"]+b
    v["spit"] = 0. if e.snap else v["spit"]+b
    v["bass"] += (e.rumble-v["bass"])*(1.-np.exp(-b/.18))
    k, snap, bass = v["strike"],v["spit"],v["bass"]
    direction = -1 if (n//16%2) ^ f.reverse else 1
    v["hot"] *= np.exp(-b/.55)
    if h.note:
        v["step"] += 1
        v["hot"] = 1.
        v["target"] += direction*(1.+round(h.pitch*2))
    v["turn"] += (v["target"]-v["turn"])*(1.-np.exp(-b/.135))
    v["target"] += b*direction*f.knob["winding"]*(.25+drive*(.65+1.55*out))
    heat = max(v["hot"],.7*h.level)
    # The socket is dark except for the impact travelling away from the
    # audience, followed by the spring coming forward on the backbeat.
    i,z,side = v["barrel"]
    kick = abs(z-1+2.36*k)<.21+.14*bass
    push = abs(z+1-2.6*snap)<.21
    pin = np.cos(10*z+side*.8+v["turn"])>.48
    on = (side == (-1 if n//8%2 else 1))
    shell = (kick*(.25+.68*drive))[:,None]*c["cherry"]
    shell += (push*(on | bool(out))*(.21+.48*drive))[:,None]*c["hot"]
    shell += (pin*(~on)*(z>.5-bass)*(.29+.48*drive))[:,None]*c["wire"]
    rgb[i] += shell
    # The bass heats up the back contact, its two terminals spreading apart.
    i,u = v["back"]
    gap = abs((u+v["turn"]*.32)%4-2.)
    rgb[i] += ((gap<.14+.59*bass)*(.16+.43*drive))[:,None]*c["cherry"]
    # Before the pop one turn is almost entirely hidden under the button.
    i,u,inner,outer = v["face"]
    turn = v["turn"]
    if act == 1:
        turn += 1.5*np.sin(.7*turn)
    if act == 2:
        u = np.where(inner,u,8-u)
    arc = (turn-u+1.1*(~inner))%(4 if twin else 8)
    tip = (arc < (.48+.64*heat)) & (inner == bool(v["step"]%2) if not out else True)
    hot = (arc < (1.4+1.8*bass+.85*drive)) & (inner | outer)
    if not out:
        # The missing arc is the thumb. It punches through both windings.
        thumb = abs((u-(n//8%4)*2+4)%8-4)
        leak = (inner ^ bool(n//8%2)) & (thumb>.84+1.78*e.thump)
        if act == 3:
            leak &= np.cos(u*4.712-turn) > -.26
        rim = leak*(.34+.44*drive+.18*bass)
        hot &= (~leak & outer & (thumb>.60+1.42*e.thump))
        hot &= (arc<1.82)
    else:
        # A fresh element unrolls twice round the front, with a black break
        # between the trailing red end and the advancing white tip.
        winding = ((8-u)%8 if direction<0 else u)+8*(~inner)
        if twin:
            winding = 2*abs((u+4)%8-4)+8*(~inner)
        if age < 2.:
            hot = winding < 2.8+8*age
            tip = abs(winding-2.-8*age)<1.75
            rim = ((winding>8*age+3.) & outer)*.15
        else:
            rim = (arc<(2.62 if twin else 4.9))*(.4+.29*drive)
            hot &= (arc < (2. if twin else 3.55)) & (outer | inner)
            if n//8%2:
                rim *= np.cos(4.712*u-turn) > -.53
    plate = rim[:,None]*c["cherry"]
    plate += (hot*(.33+.32*drive+.28*fan))[:,None]*c["wire"]
    plate[tip] = c["hot"]*(.41+.46*heat+.19*fan)
    rgb[i] += plate
    # Jab first into the front, then through to the diagonally opposite
    # socket. Residual heat recedes in rings, leaving a few drifting cinders.
    if pop or f.pad["brand"].pressed or (e.snap and (out or drive>.42)):
        p = (0,2,1,3) if act%2 else (0,1,2,3)
        m = p[v["place"]%4]
        v["place"] += 1
        v["burns"][m] = 0.
        if out or f.pad["brand"].pressed:
            v["burns"][m^5] = 0.
        if twin:
            v["burns"][m^1] = 0.
    for j,age in enumerate(v["burns"]):
        if age>4.5:
            continue
        i,d,cross,seed = v["marks"][j]
        a = .85 if j<4 else .46
        brand = (d<.42+.45*min(1.,age*2)) & (np.cos(15*d-4*age)>.16)
        char = max(0.,1-age/2.7)*a
        rgb[i] += (brand*char)[:,None]*c["wire"]
        rgb[i[cross]] += c["hot"]*(max(0.,1.-age*1.4)*a)
        ash = (abs(d-.21*age)<.22) & (seed>.77) & ~brand
        rgb[i[ash]] += c["ash"]*(a*.48*min(1.,4.5-age))
    rgb *= min(1.,.12+3*f.energy)*s.light*(.14+.86*min(1.,max(0.,s.togo/8)))
