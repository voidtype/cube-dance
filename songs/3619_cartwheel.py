"""Aguila. Two sea eagles climb opposite front posts on the singer's calls.
Cream masks, dark blue flight feathers and saffron feet. One rolls belly up,
then the talons meet on the lintel. Four wing tips wheel about a falling point
and tear apart just above the canyon. The second dive rolls the other way,
splits early and has a second catch at the bottom, climbing against gravity."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Aguila (feat. Cumbiafrica)", "artist": "HUGEL, Westend, Cumbiafrica", "bpm": 125.0, "seconds": 168}
SWATCHES = {"canyon": "#c52208", "clay": "#ff480d", "wing": "#244abf",
            "head": "#fff1c2", "talon": "#ffb000"}
KNOBS = {"span": Knob(1.,.62,1.4), "roll": Knob(1.,.4,1.8)}
PADS = {"dive": Pad("fire","talon"), "soar": Pad("hold","head")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    rail = cube.rails & (np.abs(z)<np.abs(x))
    near = ~rail & (z>0)
    i = np.flatnonzero(near)
    # Signed distance around the proscenium from centre top.
    path = np.where(cube.posts,np.sign(x)*(2-y),np.where(y>0,x,np.sign(x)*4-x))
    j = np.flatnonzero(rail)
    b = np.flatnonzero((y<-.85) & ~near & ~rail)
    return dict(hero=Hero("voice",392,1170),score=Score(),front=i,u=path[i],
                floor=(y[i]<-.82),x=x[i],side=j,reach=1-z[j],high=y[j]>0,sign=np.sign(x[j]),
                bed=b,bedx=x[b],ridge=(y[b]<-.965),t=0.,start=0,catch=99.,second=False,
                angle=0.,thrust=0.,climb=0.,wing=1,cry=9.,k=9.,snap=9.,low=0.,height=.5,
                rays=np.arange(4)*np.pi/2)


def patch(d,w):
    return np.clip((w-np.abs(d))*40+.5,0,1)


def tips(v,y):
    # Intersect four rays from the tumbling pair with the square. As the
    # pivot drops, the lower wings bunch up and the upper two open wide.
    theta = v["rays"]+v["angle"]
    xdir,ydir = np.sin(theta),np.cos(theta)
    wall = 1/np.maximum(.0001,np.abs(xdir))
    end = (1-y*np.sign(ydir))/np.maximum(.0001,np.abs(ydir))
    x = end*xdir
    return np.where(wall<end,np.sign(xdir)*(2-y-wall*ydir),
                    np.where(ydir>0,x,4-x))


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",392,1170),t=0.,start=0,catch=99.,second=False,
                 angle=0.,thrust=0.,climb=0.,wing=1,cry=9.,k=9.,snap=9.,low=0.,height=.5)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    t = v["t"]
    if s.drop or f.pad["dive"].pressed:
        second = s.drops>1 or v["second"]
        if s.drop and f.track and f.track.phrase:
            second = any(ph.kind=="chorus" and ph.time<(f.track.elapsed or 0)-16*s.span
                         for ph in f.track.phrases)
        v.update(catch=0.,angle=0.,thrust=0.,start=e.beats,second=second,climb=0.)
    else:
        v["catch"] += dt
    n = e.beats-v["start"]
    age,second = v["catch"],v["second"]
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.17))
    low,k,snap = v["low"],v["k"],v["snap"]
    v["cry"] += dt
    if h.note or (h.on and abs(h.pitch-v["height"])>.23 and v["cry"]>.34):
        v.update(wing=-v["wing"],cry=0.,height=h.pitch)
        v["thrust"] += .17+.28*h.pitch
        v["climb"] = min(1.,v["climb"]+.12)
    v["climb"] *= np.exp(-dt/5)
    cry = max(.79*h.level,np.exp(-v["cry"]/.48))
    fan = max(0.,min(1.,(10-age)/2))
    drive = max(s.drive,fan)
    cycle = 16 if not second else 8
    diving = age<cycle or (s.storm>.62 and s.drive>.4 and (n//16+s.scene)%3!=1)
    if f.pad["soar"].held:
        diving = False
    roll = (-1 if second else 1)*(-1 if n//32%2 else 1)
    push = v["thrust"]*(1-np.exp(-dt/.16))
    v["thrust"] -= push
    # The scraper nudges the wings around between the bigger foot strokes.
    speed = .54+.31*e.air+.31*e.thump+.17*second
    v["angle"] += roll*f.knob["roll"]*(speed*dt+push)
    i,u = v["front"],v["u"]
    # Canyon strata peel away from the kick. A second, more distant
    # rim rocks in the opposite direction as the sub moves underneath.
    d = np.abs(v["x"])-.12-1.3*min(.83,k)
    rock = v["floor"]*(patch(d,.22+.24*low)*max(0.,1-k)*drive
                       +patch(np.abs(v["x"])-.71+.2*np.sin(t),.22)*.63)
    light = c["clay"]*rock[:,None]
    b = v["bed"]
    ridge = patch(np.abs(v["bedx"])-.78+.53*low,.17+.17*low)
    rgb[b] = c["canyon"]*(ridge*(.28+.54*drive)*v["ridge"])[:,None]
    span = f.knob["span"]
    if diving:
        p = (age%cycle)/cycle
        back = second and int(age/cycle)%2
        fall = min(1.,(p*1.14)**1.48)
        pivot = (.85-1.7*fall)*(-1 if back else 1)
        if p<.88:
            for j,pos in enumerate(tips(v,pivot)):
                off = u-pos
                off -= 8*np.rint(off/8)
                off *= roll
                w = (.46+.23*low+.17*fan+.11*e.crack)*span
                wing = patch(off+.24*w,.56*w)
                quill = patch(off+.96*w,.088*span)+patch(off+1.21*w,.064*span)
                # Two opposed cream heads. The other arms are yellow claws.
                strong = j%2==int(v["wing"]>0)
                crown = patch(off-.17*w,.121+.118*cry*strong)
                light += c["wing"]*((wing+.79*quill)*(.82+.26*fan))[:,None]
                hue = c["head"] if j%2==0 else c["talon"]
                light += crown[:,None]*(hue*(.72+.32*cry*strong)-light)
            if age<1.45 or back and p<.14:
                grip = np.abs(u) if not back else 4-np.abs(u)
                # A black notch either side of the joined claws keeps the
                # bright heads distinct even when all four rays overlap.
                lock = max(0.,1-age*.78) if not back else 1-6*p
                gap = .63+.22*lock
                hook = patch(grip,gap-.21)+patch(grip-gap+.06,.062)
                light *= (1-patch(grip,gap+.045))[:,None]
                light += c["talon"]*hook[:,None]
                light += c["head"]*patch(grip,.086)[:,None]
        else:
            # Unhook and spring apart a hand above the rocks.
            opening = (p-.88)/.12
            far = np.abs(u) if back else 4-np.abs(u)
            gap = far-.34-2.5*opening
            light += c["wing"]*patch(gap,.83*span)[:,None]
            light += c["head"]*patch(gap-.48,.24)[:,None]
            light += c["talon"]*patch(gap+.58,.18)[:,None]
    else:
        # Two birds working up to the catch. In a quiet stretch the
        # singer alone can lift them. A kick folds and fans the primaries.
        build = max(0.,1-s.togo/20)
        perch = 1.98+.63*np.cos(t*np.pi/8)-.79*v["climb"]
        perch = perch*(1-build)+.43*build
        if f.pad["soar"].held:
            perch = .75
        for sign in (-1,1):
            call = cry if v["wing"]==sign else .16*h.shine
            reach = perch+.24*sign*np.sin(.91*t)*(1-build)-.36*call
            off = u*sign-max(.27,reach)
            if sign>0 and (build>.68 or n//8%2 and not build):
                off = -off
            width = (.49+.35*low+.23*e.thump+.16*call)*span
            wing = patch(off-.14,width*.63)
            toes = patch(off-.68*width,.14)+patch(off-.93*width,.066)
            quills = patch(off-width*1.24,.105)+patch(off-width*1.51,.071)
            light += c["wing"]*((wing+quills)*(.68+.32*drive))[:,None]
            light += c["talon"]*(toes*(.62+.38*drive))[:,None]
            mask = patch(off+.34,.16+.17*call)
            light += mask[:,None]*(c["head"]*(.48+.53*call)-light)
            light += c["talon"]*patch(off+.59+.21*call,.083)[:,None]
    # The clap sends long paired feather markings back from the wing tips.
    j,z,high = v["side"],v["reach"],v["high"]
    motion = z-.19-.41*low-.27*np.sin(v["angle"]+v["sign"]*1.31+high*2.7)
    fill = patch(motion,.136+.079*low+.068*fan)*drive
    if not diving:
        fill *= high==(v["sign"]==v["wing"])
    flick = patch(z-2.35*snap,.23)*max(0.,1-snap)*drive
    rgb[j] = c["wing"]*fill[:,None]+c["talon"]*flick[:,None]
    if snap<.82:
        split = patch(np.abs(u)-.24-snap*3.47,.245)
        light += c["clay"]*(split*drive*(1-snap))[:,None]
    # In the first two bars of the dive the red canyon catches the
    # tips. Light creeps up the two front walls as the birds lose height.
    if fan:
        altitude = min(1.,age/8)
        ledge = np.abs(u)-(2.97-.87*altitude)
        rim = patch(ledge,.24+.08*low)
        light += c["canyon"]*(rim*fan)[:,None]
        light += c["wing"]*(.22*fan)*(light[:,2]>.4)[:,None]
    else:
        # Hold back the climb and leave the masks visible on the calls.
        if not diving:
            light *= .73+.12*drive
    rgb[i] = np.minimum(light,1.)
    rgb *= min(1.,.17+3*f.energy)*s.hero_light*(.21+.79*min(1.,max(0.,s.togo/11)))
