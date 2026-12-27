"""A gold wedding band slips off the left front post, leaving a pale line of skin.
It rolls along the claret lintel, then falls on the drop. The rim rattles flatter
and faster on the floor. Each syllable burns the line a little deeper, sending
two blushes up and down the post. Later the reflection slips free of the floor,
falls upwards, and finally spins against the original across the whole room.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Mistress", "artist": "SpectraSoul, Dan Moss", "bpm": 170.0, "seconds": 306}
SWATCHES = {"wine":"#b00031", "blush":"#ff1852", "band":"#ffb00a", "skin":"#fff1b7"}
KNOBS = {"wobble": Knob(1., .15, 1.6), "weight": Knob(1., .55, 1.65)}
PADS = {"let go": Pad("fire","band"), "confess": Pad("hold","blush")}
TAU = np.pi*2


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # The long way from the left hand over the lintel to the other hand.
    front = np.flatnonzero(z>.78)
    u = np.where(abs(x)>abs(y),np.where(x<0,1+y,5-y),
                 np.where(y>0,3+x,7-x))
    # The ring's low point runs on a square path. Its high side lifts
    # off the rails and cuts across the vertical trusses instead.
    floor = np.arctan2(x,z)
    # Only the outer string catches reflections in the far half of the room.
    mirror = (z>.72) | ((np.abs(cube.xyz)>1.27).sum(axis=1)>=2)
    post = np.flatnonzero(cube.posts & mirror)
    rim = np.flatnonzero(~cube.posts & mirror)
    depth = np.where(z>.74,1.,np.where(z<-.74,.34,.62)).astype(np.float32)
    return dict(hero=Hero("voice",360,1090), score=Score(), x=x,y=y,z=z,
                front=front, u=u[front], post=post, rim=rim, depth=depth,
                ca=np.cos(floor), sa=np.sin(floor), corner=cube.corners,
                tick=0., age=99., kick=9., snap=9., word=9., mark=-.28,
                yaw=0., roll=0., start=0, act=0, kiss=1, pitch=.5,
                low=0., veil=0., side=1, crease=np.where(abs(x)<abs(z),x,z))


def ink(rgb,i,c,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        rgb[i[j]] += a[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1090), tick=0.,age=99.,kick=9.,snap=9.,
                 word=9.,start=0,act=0,low=0.,veil=0.,roll=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for k in ("tick","word","age","kick","snap"):
        v[k] += b
    if s.drop or f.pad["let go"].pressed:
        v.update(age=0.,yaw=0.,start=e.beats,act=max(1,s.drops),kick=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span) or 1
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["snap"], v["side"] = 0., -v["side"]
    if h.note:
        v.update(word=0.,pitch=h.pitch,kiss=-v["kiss"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.24))
    low,t,age = v["low"],v["tick"],v["age"]
    first = min(1., max(0.,(10-age)/2))
    go = max(first,s.drive)
    count = e.beats-v["start"]
    act = (v["act"]-1+max(0,count-1)//32)%4
    up = act==1
    both = act==3
    reverse = -1 if up else 1
    kick = np.exp(-v["kick"]/.55)
    slap = np.exp(-v["snap"]/.43)
    rush = max(0.,min(1.,1-s.togo/10))
    flying = age<10 or (v["act"] and s.calm<6 and s.togo>16)
    v["veil"] += ((.35+.5*go+.15*low)-v["veil"])*(1-np.exp(-b/2))
    x,y,z = v["x"],v["y"],v["z"]
    depth = v["depth"]
    i = v["post"]
    # Heavy velvet pleats. The bass pulls them down, kick lifts the hem,
    # the two halves are tied back alternately every eight beats.
    a = y[i]*reverse
    side = np.sign(x[i])*(-1 if count//8%2 else 1)
    edge = -.43+.57*low+.45*kick+.34*side*np.sin(t*.38+z[i])
    hem = edge-a
    pleat = np.cos(7*hem+side*1.5+.7*np.sin(t))
    cloth = (hem>0)*(.06+.88*(pleat>-.08))*(hem<1.15+.35*go)
    ink(rgb,i,c["wine"], cloth*v["veil"]*depth[i])
    ink(rgb,i,c["blush"], (abs(hem)<.095+.12*kick)*go*depth[i]*(.46+.35*kick))
    # Satin folds along the base. Pulling on one end opens a V on the snare.
    i = v["rim"]
    q = v["crease"][i]
    lower = y[i]*reverse<0
    fold = np.cos(6*q+2.6*np.sin(.32*t)+3*low*np.sign(z[i]))
    ink(rgb,i,c["wine"], (fold>.43)*lower*depth[i]*(.32+.42*low)*(.25+.75*go))
    sweep = abs(q-v["side"]*.32)-1.46*v["snap"]
    ink(rgb,i,c["blush"], (~lower)*(abs(sweep)<.30)*depth[i]*go*min(1.,slap*3.4))
    ink(rgb,i,c["wine"], (~lower)*(fold<-.61)*(z[i]>.5)*(.27+.49*go))

    width = f.knob["weight"]
    if not flying:
        # Sliding up one finger, then rolling uneasily back and forth.
        # The last sixteen beats catch it at the lip of the drop.
        v["roll"] += b*(.8+.4*h.level)
        lift = min(1.,v["roll"]/42)
        pos = .72+1.35*lift**2 + .07*np.sin(t*.76)
        if lift>=1:
            pos = 3.-.93*np.cos((v["roll"]-42)*.16)+.13*np.sin(t*1.7)
        if s.togo<16:
            p = 1-max(0.,s.togo/16)
            pos += (4.-pos)*p
        i = v["front"]
        d = abs(v["u"]-pos)
        ink(rgb,i,c["band"], np.clip((.27*width-d)*27,0,1)*.92)
        ink(rgb,i,c["skin"], (d<.065*width)*(.58+.39*h.level))
        ink(rgb,i,c["band"], (abs(d-.37*width)<.042)*(.44+.37*kick))
        v["yaw"] = 0.
    else:
        v["roll"] = 0.
        # A gravity fall, then repeated smaller bounces on the kick.
        fall = min(1.,age/1.65)
        cycle = (age-1.65)%8 if age>=9.65 else max(0.,age-1.65)
        flat = np.exp(-cycle/3.)
        v["yaw"] += b*(.85+1.9*(1-flat)+.6*low)*(-1 if count//16%2 else 1)
        tilt = (.22+.73*flat+.36*kick)*f.knob["wobble"]
        wobble = v["ca"]*np.cos(v["yaw"])+v["sa"]*np.sin(v["yaw"])
        if fall<1:
            # The original drops down the right post. A second, inverted
            # image rises up the left after the first chorus.
            i = v["front"]
            d = abs(v["u"]-(4+2*fall**2))
            if up or both:
                d = np.minimum(d,abs(v["u"]-2*fall**2))
            ink(rgb,i,c["band"],(d<.46*width)*1.15)
            ink(rgb,i,c["skin"],(d<.155*width)*.89)
        for sign in ((1,-1) if both else (reverse,)):
            i = v["rim"]
            # Broad arcs at contact. Accents skid around the contact point.
            face = y[i]*sign<0
            contact = wobble[i]*sign
            if act==2:
                contact = 2*contact**2-1
            bright = depth[i]*face*(.55+.25*go+.32*first)*min(1.,max(0.,(fall-.8)*5))
            arc = (contact>.43-.23*(1-flat)-.17*low)
            ink(rgb,i,c["band"],arc*bright)
            ink(rgb,i,c["skin"],(contact>.89)*bright*.65)
            if fall<1:
                continue
            i = v["post"]
            floor = 1.-1.94*fall**2
            rebound = .42*np.sin(np.pi*min(1.,v["kick"]*1.35))*go
            level = floor+fall*(rebound+.62*tilt*(1-sign*wobble[i]))
            d = abs(y[i]*sign-level)
            w = (.115+.10*first+.07*low)*width
            ink(rgb,i,c["band"],(d<w)*depth[i]*(.79+.24*first))
            ink(rgb,i,c["skin"],(d<.055)*depth[i]*.64)
            ink(rgb,i,c["wine"],(abs(d-w-.13)<.05)*go*depth[i])
    if first:
        # The pale line burns through the silk in the wake of the fall.
        i = v["front"]
        run = abs(v["u"]-4.)
        if both or up:
            run = np.minimum(run,abs(v["u"]-2.))
        trail = (2.2*min(1.,age/1.65)**2-run)
        ink(rgb,i,c["blush"],(trail>0)*(trail<.83)*first*.82)
        # A glint off the bevel of the fallen ring crosses the ceiling.
        glint = np.abs(x[i]-.77*np.cos(v["yaw"]))
        ink(rgb,i,c["band"],(y[i]>.84)*(glint<.24)*first*.92)
    rgb *= s.light*(1-.78*rush)
    # The mark is always left on the hand. Each word sends a pair of
    # rose-red edges out of it. In the last chorus both hands are marked.
    i = v["post"]
    pulse = max(np.exp(-v["word"]/.61),h.level*.83,float(f.pad["confess"].held))
    hand = (z[i]>0) & ((x[i]<0) | (both and flying) | f.pad["confess"].held)
    d = abs(y[i]-v["mark"])
    wave = abs(d-(.12+v["word"]*(.64+.53*v["pitch"])))
    ink(rgb,i,c["blush"],(wave<.17)*hand*max(0.,1-v["word"]*.66)*s.hero_light)
    scar = (d<.065+.11*pulse)*hand
    rgb[i[scar]] = c["skin"]*(.45+.55*pulse)*s.hero_light
    rgb *= min(1.,.33+3*f.energy)
    np.minimum(rgb,.84,out=rgb)
