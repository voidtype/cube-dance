"""A scratchboard. A three-pronged steel point carves the sub into blue wax,
cutting deeper and travelling further the louder it growls. The kick curls up
the shavings and the snare sends them flying. The cuts stay behind in the quiet.
At the drop a whole skin peels back to show the yellow negative of the carving.
The next bass surge cuts both ways at once, starting on opposite corners.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Underprint", "artist": "Noisia/Alix Perez", "bpm": 170.0, "seconds": 344}
SWATCHES = {"ink": "#142cff", "cut": "#0062ff", "steel": "#8dcdff", "sulphur": "#ddff10"}
KNOBS = {"gouge": Knob(1,.5,1.6), "wax": Knob(1,.35,2)}
PADS = {"rake": Pad("fire","steel"), "peel": Pad("hold","sulphur")}
N = 640


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    r = np.maximum(abs(x),abs(y))
    # One unbroken surface around the frame. A new stroke can cross a joint.
    p = np.where(abs(x)>abs(y),np.where(x>0,1.5+y/(2*r),3.5-y/(2*r)),
                 np.where(y>0,2.5-x/(2*r),.5+x/(2*r)))
    wall = np.abs(z)>.78
    i, j = np.flatnonzero(wall), np.flatnonzero(~wall)
    cell = np.arange(N,dtype=np.float32)*(4/N)
    return dict(score=Score(), hero=Hero("bass",42,182), i=i, j=j, ring=p[i],
                front=z[i]>0, address=(p[i]*(N/4)).astype(np.int32)%N,
                dust=cube.rng.random(i.size).astype(np.float32),
                cross=cube.diagonals[i], flip=(x[j]*y[j]>0), z=z[j],
                cells=cell, wax=np.zeros(N,np.float32), start=0,
                age=9., kick=9., crack=9., at=.2, sign=1, index=0, low=0.,
                peel=0., weight=0., tip=0., dig=0., lifted=False, passno=0)


def dist(x):
    return abs(x-4*np.rint(x*.25))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",42,182), age=9., kick=9., crack=9., low=0.,
                 dig=0., start=0, peel=0., weight=0., lifted=False, passno=0, index=0)
        v["wax"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    v["low"] += (min(1.,max(e.rumble,.86*h.level))-v["low"])*(1-np.exp(-b/.22))
    v["weight"] += (h.level-v["weight"])*(1-np.exp(-b/2))
    heavy = v["weight"]>(.52 if v["lifted"] else .69) and s.drive>.55
    if heavy and not v["lifted"]:
        v["passno"] += 1
    v["lifted"] = heavy
    if s.drop:
        v["start"] = e.beats
    n = e.beats-v["start"]
    act = (s.scene + s.drops)%4
    rush = np.clip((12-s.since)/4,0,1)
    go,low = max(s.drive,rush), v["low"]
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    # Each new cut begins just before a corner. A duller note drags the
    # tool backwards, and eight beats later the hand changes sides.
    if h.note or (h.on and abs(h.pitch-v["tip"])>.20 and v["age"]>.34) or s.drop or f.pad["rake"].pressed:
        v["index"] += 1
        k = v["index"]%4
        order = ((0,1,3,2),(1,3,0,2),(2,3,1,0),(3,0,2,1))[act]
        sign = 1 if (h.pitch>.28) ^ bool(n//8%2) ^ f.reverse else -1
        v.update(at=order[k]-sign*(.29+.16*h.pitch),sign=sign,age=0.,tip=h.pitch,
                 dig=1.45 if f.pad["rake"].pressed else .77+.4*low)
    age = v["age"]
    length = (1-np.exp(-age/.78))*v["dig"]*f.knob["gouge"]
    loc = v["at"]+v["sign"]*length
    width = .06+.043*low+.03*go
    paired = ((n//16+v["passno"])%2 or heavy or rush or (s.drops and act==2)) and go>.35
    wax = v["wax"]
    wax *= np.exp(-b/((.58 if paired else .93)*f.knob["wax"]))
    pressure = max(np.exp(-age/.86),h.level*.81)
    # The middle tooth cuts a long groove, the shorter teeth nick either side.
    d = dist(v["cells"]-loc)
    if paired:
        d = np.minimum(d,dist(v["cells"]+loc-2))
    cut = np.maximum(np.clip((width-d)*38,0,1),.86*np.clip((.066-abs(d-.30))*52,0,1))
    wax[:] = np.maximum(wax,cut*pressure)
    i, p, front = v["i"],v["ring"],v["front"]
    track = np.clip((wax[v["address"]]-.24)*1.43,0,1)
    edge = dist(p-loc)
    if paired:
        edge = np.minimum(edge,dist(p+loc-2))
    point = np.maximum(edge<.061,abs(edge-.30)<.034)*pressure
    # Blue in the cut, indigo on its lip. On the beat the wax curls over
    # along the four depth beams in two unequal coils.
    k, slap = v["kick"],v["crack"]
    j, z = v["j"], v["z"]
    curl = (z+.24*v["flip"])+min(k,1.25)*1.92-.72
    coil = (abs(curl)<.39) | (abs(curl-.61)<.105)
    rgb[j] = (coil*max(0.,1-k*.73)*go)[:,None]*c["cut"]
    rgb[j] += ((abs(curl)<.115)*go)[:,None]*c["steel"]
    # A snare lifts a broken shell of filings off the scratched corner.
    gap = dist(p-v["at"])-1.86*slap
    dust = (abs(gap)<.24)*(v["dust"]<.53)*(1-.6*v["cross"])*max(0.,1-slap*.91)
    rear = np.where(front,1.,.135 if go>.55 else .04).astype(np.float32)
    # The black coating retreats from the bottom, leaving the cuts black
    # against a yellow field. Slits of unpeeled wax remain between the teeth.
    peel = max(rush, float(f.pad["peel"].held), .65 if s.drops and act==3 and heavy else 0.)
    v["peel"] += (peel-v["peel"])*(1-np.exp(-b/(.38 if peel else 1.1)))
    lip = 2.5*v["peel"]-dist(p-.5)
    bare = np.clip(lip*9,0,1)*front
    grain = p*2 + .25*v["cross"]
    negative = bare*(track<.39)*(abs(grain-np.rint(grain))<.355)
    power = np.clip((.04+s.togo/10),.16,1.)*s.light
    ink = np.maximum(track,.22*(edge<.16))*(.67+.28*go)*rear
    blue = ink*(1-.87*bare)
    # A shallow score remains visible under the point between bass phrases.
    blue = np.maximum(blue, (edge<.35)*front*(1-bare)*.29)
    acid = negative*(.48+.13*low) + (abs(lip)<.09)*front*v["peel"]
    glint = dust*go*rear*.42
    for channel in range(3):
        rgb[i,channel] = (blue*c["ink"][channel]+blue*track*.42*c["cut"][channel]
                          + acid*c["sulphur"][channel]+glint*c["steel"][channel])
    rgb *= power
    hot = (point*front*(.46+.19*h.level)*s.hero_light).astype(np.float32)
    rgb[i] += hot[:,None]*c["steel"]
    rgb *= min(1.,.21+3*f.energy)
