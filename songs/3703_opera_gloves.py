"""A disco duet in elbow-length satin gloves. The cerise hand conducts each
syllable and the jade hand sings the exact same gesture back one beat late.
Pearl bracelets slide at the wrists. In a break they conduct in miniature,
the kick lifting the velvet hem beneath. On the chorus fingertips finally meet
overhead. The next reunion is underfoot, followed by a turning handstand."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sing It Back", "artist": "Moloko", "bpm": 122.98, "seconds": 264}
SWATCHES = {"rose": "#ff0874", "jade": "#00f5a7", "pearl": "#fff1cd", "velvet": "#97004f"}
KNOBS = {"Delay": Knob(1., .25, 3.), "Reach": Knob(1., .68, 1.32)}
PADS = {"Clap": Pad("fire", "pearl"), "Swap": Pad("toggle", "jade")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # From centre floor up either side and back to centre ceiling.
    p = np.where(abs(y)>abs(x), np.where(y>0,4-abs(x),abs(x)), 2+y)
    loop = np.where(x<0,p,8-p)
    rims = np.flatnonzero(abs(z)>.77)
    folds = np.flatnonzero(abs(z)<=.77)
    return dict(score=Score(), hero=Hero("voice",305,885), i=rims, loop=loop[rims],
                lane=np.maximum(abs(x[rims]),abs(y[rims]))>.936, front=z[rims]>0,
                j=folds, side=x[folds]>0, top=y[folds]>0, depth=z[folds],
                clock=0., beat=9., slap=9., clap=99., age=9., note=.4, wrist=2.,
                tape=np.zeros((192,3),np.float32), write=0, start=0, second=False,
                heel=1, low=0., swing=0., direction=1)


def mark(rgb,i,col,amount):
    j = np.flatnonzero(amount>.008)
    ids,g = i[j],amount[j].astype(np.float32)
    for k in range(3):
        rgb[ids,k] += col[k]*g


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,885),beat=9.,slap=9.,age=9.,clap=99.,wrist=2.,
                 write=0,start=0,second=False,low=0.,swing=0.)
        v["tape"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["clock"] += dt
    v["age"] += dt
    v["clap"] += dt
    if s.drop:
        v.update(start=e.beats, second=s.drops>1)
        if f.track and f.track.phrase:
            v["second"] = v["second"] or any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-16*s.span
                                             for p in f.track.phrases)
    if e.kick or s.drop:
        v["heel"] *= -1
        v["beat"] = 0.
    else:
        v["beat"] += dt
    v["slap"] = 0. if e.snap else v["slap"]+dt
    n,t = e.beats-v["start"],v["clock"]
    flip,arm,act = n//8%2,n//16%2,n//32%3
    fan = min(1.,max(0.,(11-s.since)/3))
    go = max(fan,s.drive)
    stage = s.storm>.58 and s.drops>0
    if s.drop or f.pad["Clap"].pressed or (stage and e.snap and v["clap"]>3.5):
        v["clap"] = 0.
    v["low"] += (min(1.,e.rumble)-v["low"])*(1.-np.exp(-dt/.16))
    bass = v["low"]
    # Store just the gesture, sampled in beats. A short note pokes a finger
    # forward, a held note bends at the wrist, pitch sets the height.
    if h.note or (h.on and abs(v["note"]-h.pitch)>.19 and v["age"]>.31):
        v.update(age=0.,note=h.pitch,direction=-v["direction"])
    point = np.exp(-v["age"]/.36)
    bend = .36*np.sin(t*(.72+.22*act))+.48*v["direction"]*point
    goal = 2.42+f.knob["Reach"]*((v["note"]-.42)*1.48+bend+.27*h.level)
    v["wrist"] += (np.clip(goal,1.55,3.56)-v["wrist"])*(1.-np.exp(-dt/.105))
    pose = (v["wrist"],max(point,.62*h.level),h.shine)
    tick = int(t*32)
    tape = v["tape"]
    for slot in range(v["write"],tick+1):
        tape[slot%len(tape)] = pose
    v["write"] = tick+1
    delay = round(32*f.knob["Delay"]*(.5 if stage and arm else 1.))
    reply = tape[(tick-delay)%len(tape)]
    if reply[0] == 0:
        reply = (1.9,.1,.2)
    # Velvet scallops. Each kick tugs one hem inward. The clap sends a trim
    # of pearls out to the corners. The bass opens the folds behind the hands.
    k = min(1.,v["beat"]*1.54)
    punch = np.exp(-v["beat"]/.37)
    tap = v["slap"]
    i,u,near = v["i"],v["loop"],v["front"]
    floor = abs((u+4)%8-4)
    ceiling = 4-floor
    second = v["second"] and stage
    hem,arch = (ceiling,floor) if second else (floor,ceiling)
    side = u>4
    pull = np.where(side==(v["heel"]>0),k,1.-k)
    gap = abs(hem-(.24+.77*pull))
    edge = near
    mark(rgb,i,c["rose"],(gap<.12+.21*bass)*edge*(.24+.60*go))
    mark(rgb,i,c["pearl"],(gap<.066)*near*punch*go)
    scallop = np.cos(hem*11+.95*np.sin(t*1.56)+side*flip*3.14)
    mark(rgb,i,c["velvet"],(hem<1.04)*(scallop>.43)*edge*(.49+.43*bass))
    if tap<1.:
        halo = abs(arch-1.58*tap)
        mark(rgb,i,c["jade"],(halo<.26)*near*(1.-tap)*(.36+.64*go))
        mark(rgb,i,c["pearl"],(halo<.095)*near*(1.-tap)*go)
    j,z = v["j"],v["depth"]
    fold = abs(z-.29*np.sin(t*1.47+v["side"]*3.14))
    mark(rgb,j,c["velvet"],(fold<.075+.29*bass)*(.43+.54*go))
    mark(rgb,j,c["jade"],(abs(fold-.59)<.075)*(v["top"]==bool(flip))*go*(.46+.42*e.air))
    dim = .23+.77*max(0.,min(1.,s.togo/8))
    rgb *= s.light*dim
    # The first clap stretches two whole sleeves up to the roof. At the
    # second chorus the same hands meet below and cartwheel about the face.
    age = v["clap"]
    meet = max(0.,min(1.,(1.92-age)/1.12))
    meet = meet*meet*(3.-2.*meet)
    if second:
        v["swing"] = 8*min(1.,max(0.,(s.since-1.6)/8)) + (1.32*np.sin(.78*(s.since-10))*(1-meet) if s.since>10 else 0.)
    else:
        v["swing"] = .46*np.sin(.83*t)*go*arm*(1-meet)
    exchange = (bool(flip) if stage else act==2) ^ f.pad["Swap"].active
    for right,(height,accent,held) in enumerate((pose,reply)):
        colour = c["jade" if bool(right)^exchange else "rose"]
        x = -u if right else u
        x = (x+4*second+(1-2*right)*v["swing"])%8
        head = (1-meet)*height+4.*meet
        d = head-x
        length = .83+.16*held+.34*go+.59*fan
        body = (d>.66)*(d<length)
        hand = (d>=0)*(d<.32)
        pearls = ((d>.38)&(d<.49)) | ((d>.56)&(d<.61))
        fingers = (d<.19)*(d>=0)
        light = np.where(near,1.,.085*go+.23*fan*v["lane"])
        satin = body*(.40+.27*v["lane"]+.23*accent)+hand*(.72+.37*accent)
        mark(rgb,i,colour,satin*light)
        mark(rgb,i,c["pearl"],pearls*light*(.74+.29*accent))
        mark(rgb,i,c["pearl"],fingers*near*max(accent,meet))
    if fan:
        # The seam of each glove unravels to the back as hands touch.
        mark(rgb,j,c["jade"],(np.cos(9*z+4*t)>.43)*fan*.72)
    rgb *= s.hero_light*(.47+.53*dim)*min(1.,.2+3*f.energy)
