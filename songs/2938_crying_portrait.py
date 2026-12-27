"""The portrait cries upwards. The two sulphur eyes in a violet frame stare at
each new note, then shed luminous tears that defy gravity. In the break only
the eyes and scraps of the gilt remain. At the drop the corners fly off into
the dark, tearing four deep scratches through the canvas. The second time
the eyes slide down to the sill and multiply in the pool below."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Haunting", "artist": "Andy C", "bpm": 174.0, "seconds": 340}
SWATCHES = {"velvet": "#6411ed", "bruise": "#a942ff", "sulphur": "#ceff14", "tear": "#f2ffbb"}
KNOBS = {"stare": Knob(1., .55, 1.45), "gravity": Knob(1., .25, 2.)}
PADS = {"weep": Pad("fire", "tear"), "possess": Pad("hold", "sulphur")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    rail = cube.rails & (abs(z)>abs(x))
    return dict(score=Score(), hero=Hero("lead",310,1080), a=a,
                frame=np.flatnonzero(rail), wood=np.flatnonzero(cube.rails & ~rail),
                post=np.flatnonzero(cube.posts), corner=np.flatnonzero(cube.corners),
                grain=(a.lane-.5).astype(np.float32),
                kick=9., snap=9.,  pitch=.5, gaze=.18, time=0., tears=[],
                note=9., side=1, drop=0, start=0, low=0.)


def paint(rgb,i,hue,power):
    j = np.flatnonzero(power>.008)
    rgb[i[j]] += power[j,None]*hue


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",310,1080),kick=9.,snap=9.,tears=[],time=0.,
                 note=9.,drop=0,start=0,low=0.,pitch=.5,gaze=.18,side=1)
    h,a = v["hero"],v["a"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops, tears=[])
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)) or s.drops
    v["time"] += b
    t,n = v["time"], e.beats-v["start"]
    burst = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,burst)
    second = v["drop"]>=2
    torn = max(burst, s.storm if v["drop"] else 0.,float(f.pad["possess"].held))
    scene = (s.scene+int(second))%4
    tilt = 1-2*(n//8%2)
    split = n//16%2
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    k,r,low = v["kick"],v["snap"],v["low"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.28) or f.pad["weep"].pressed or s.drop:
        v.update(note=0.,pitch=h.pitch,side=-v["side"])
        v["tears"] = v["tears"][-4:]+[[0.,v["gaze"],0 if torn>.5 or f.pad["weep"].pressed else v["side"]]]
    flare = max(h.level*.68,np.exp(-v["note"]/.43))
    target = .05+.78*(v["pitch"]-.32)+.13*np.sin(t*.31)
    if second:
        target -= .59*burst
    v["gaze"] += (np.clip(target,-.61,.53)-v["gaze"])*(1-np.exp(-b/.16))
    # Carved frame. Bass pushes the two halves of the arch apart.
    i = v["frame"]
    x,y,z = a.x[i],a.y[i],a.z[i]
    d = abs(x)
    gap = .15+.33*low+.25*torn
    cut = d-gap
    scallop = np.cos(28*cut+2*y+1.1*np.sin(.5*t))>.42
    mould = ((cut>0)&scallop) | (abs(cut)<.07)
    deep = np.where(z>0,1.,.03*go)
    paint(rgb,i,c["velvet"],mould*deep*(.48+.36*low+.33*burst))
    # The kick splits the sill, snare peels a strip off the crown.
    foot = abs(d-.83*min(1.,k*1.35))
    top = abs((x*tilt if not split else d*2-1)+.85-min(1.,r*1.55)*1.7)
    paint(rgb,i,c["bruise"],((foot<.19)&(y<0))*deep*max(0.,1.26-k)*(.46+.58*go))
    paint(rgb,i,c["tear"],((top<.25)&(y>0))*deep*max(0.,1-r)*(.4+.56*go))
    if second or scene==3:
        # Eyes open in pairs in the pool below.
        iris = abs(d-(.32+.16*np.sin(t*1.3)+.18*low))
        paint(rgb,i,c["sulphur"],((iris>.054)&(iris<.24)&(y<0))*deep*torn*(.55+.42*flare))
    i = v["corner"]
    alive = (a.z[i]>0) & (s.since>1.55)
    gild = f.cube.diagonals[i] ^ (a.y[i]*tilt>0)
    paint(rgb,i,c["velvet"],alive*gild*(.58+.4*low+.33*burst))
    paint(rgb,i,c["bruise"],alive*(~gild)*(a.x[i]*a.y[i]*tilt>0)*max(e.thump,e.crack)**2*go)
    # Scratches in the depth beams. First the corners shoot back like
    # projectiles, then each snare drags three nails back towards the room.
    i = v["wood"]
    u = .5-.5*a.z[i]
    top = a.y[i]>0
    diag = a.x[i]*a.y[i]*tilt>0
    age = np.where(top,r,k)
    if scene==2:
        u = np.where(diag,1-u,u)
    front = (u-.17*v["grain"][i])-(.03+age*1.14)
    scratch = np.clip(1-abs(front)/(.15+.17*low),0,1)
    paint(rgb,i,c["bruise"],scratch*(.24+.72*go)*np.where(diag | (torn>.65),1.,.04))
    if torn>.06:
        climb = u if not second else 1-u
        stroke = climb-.14*v["grain"][i]-.10*np.sin(5*u-t)
        rake = abs(stroke-(s.since*.66 if s.since<1.6 else (.5+.29*np.sin(t*(1.3 if scene else .65)+a.x[i]*tilt))))
        paint(rgb,i,c["velvet"],(rake<.13+.06*burst)*(diag | (burst>.5))*torn)
        paint(rgb,i,c["sulphur"],(rake<.065)*torn*(.46+.51*burst))
    # Black sockets with two sharply cut lids, opening from the bass.
    i = v["post"]
    x,y,z = a.x[i],a.y[i],a.z[i]
    near = z>0
    mid = v["gaze"]+.09*x*tilt*np.sin(.54*t)
    if split and scene in (1,3):
        mid = mid*np.sign(x)
    dy = y-mid
    width = (.16+.095*low+.06*torn+.044*flare)*f.knob["stare"]
    lid = abs(dy)-width
    power = np.where(near,1.,.02+.025*torn)
    paint(rgb,i,c["velvet"],((lid>0)&(lid<.09+.13*low))*power*(.54+.56*go))
    # Pupil jumps within the iris. A fleck of light always sits on its top rim.
    pupil = dy-.34*width*v["side"]
    iris = (lid<0)&(abs(pupil)>.32*width)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.16*flare)
    paint(rgb,i,c["sulphur"],iris*power*(.55+.44*flare+.22*burst)*s.hero_light)
    paint(rgb,i,c["tear"],(abs(pupil-.36*width)<.055)*power*flare*s.hero_light)
    for drop in v["tears"]:
        drop[0] += b*f.knob["gravity"]*(.28+.36*go)
        age,origin,side = drop
        delta = (y-origin)*(-1 if second else 1)
        trail = age-delta
        white = np.clip(1-abs(trail)/.085,0,1)
        thin = (trail>.12)&(trail<.39)&(delta>0)&(v["grain"][i]>-.14)
        paint(rgb,i,c["tear"],(white+.28*thin)*(abs(pupil)>.25*width)*near*((x*side)>=0)*s.hero_light)
    v["tears"] = [q for q in v["tears"] if q[0]<2.]
    rgb *= min(1.,.23+3*f.energy)
