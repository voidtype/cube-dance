"""Corrupt Cops. The body camera is rolling. A red tally lamp, four blue
focus brackets jolted inward by footsteps, a cyan time code made from the
high squeal. Snares tear the picture sideways. In the break the viewfinder
hunts for focus. At the drop the tally light spills across the picture,
erasing the tape. Later the evidence plays backwards between the red bars
and the two halves of the recording fall out of sync."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Corrupt Cops (Evol Intent remix)", "artist": "Pish Posh", "bpm": 175.0, "seconds": 403}
SWATCHES = {"rec": "#ff0022", "focus": "#124dff", "video": "#00c6ff", "glitch": "#c4ffff"}
KNOBS = {"zoom": Knob(1, .45, 1.55), "tracking": Knob(1, .25, 1.8)}
PADS = {"erase": Pad("fire", "rec"), "rewind": Pad("hold", "video")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    frame = np.flatnonzero(abs(z)>.79)
    m = np.maximum(abs(x[frame]),abs(y[frame]))
    u, w = x[frame]/m, y[frame]/m
    # Tape distance clockwise from the recording lamp, in edge lengths.
    d = np.where(abs(u)>=abs(w), np.where(u>0,1-w,5+w), np.where(w>0,7+u,3-u))*.5
    near = z[frame]>0
    local = d-np.rint(d)
    # The wipe takes the shortest path from the lamp to the far corner.
    rails = np.flatnonzero(abs(z)<=.79)
    return dict(score=Score(), hero=Hero("lead", 770, 1320), frame=frame, near=near,
                d=d, corner=abs(local), side=np.sign(local), top=w>0, right=u>0,
                lamp=(g.near[frame]==7)&g.corner[frame], grain=g.grain[frame],
                line=g.lane[frame].astype('f'), rails=rails, z=z[rails], railtop=y[rails]>0,
                archive=np.zeros(32,'f'), reel=np.zeros(32,'f'), cursor=0,
                kick=9., tear=9., note=9., t=0., erase=99., flip=1, target=0,
                start=0, take=0, running=0., focus=0.)


def ink(rgb, i, col, amount):
    j = np.flatnonzero(amount>.01)
    loc, a = i[j], amount[j].astype('f')
    for k in range(3):
        rgb[loc,k] += col[k]*a


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9., tear=9., note=9., erase=99., target=0, cursor=0,
                 start=0, running=0., t=0., take=0, hero=Hero("lead",770,1320))
        v["archive"].fill(0)
        v["reel"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["erase"] += b
    if s.drop or f.pad["erase"].pressed:
        v.update(erase=0., start=e.beats, take=s.drops)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["take"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                           for j,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)+.3*s.span))
        v["reel"][:] = np.roll(v["archive"], -v["cursor"])
    t, age = v["t"], v["erase"]
    n = e.beats-v["start"]
    punch = min(1.,max(0.,(10-age)/2))
    go = max(punch,s.drive)
    rewind = f.pad["rewind"].held or (s.drops>0 and (age<10 or n//8%2) and go>.4)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["tear"] = 0. if e.snap else v["tear"]+b
    v["note"] += b
    if e.snap:
        v["flip"] *= -1
    # Write one cell per eighth of a beat. A held tone and a new attack
    # have different heights on the tape. Freeze a copy just before erasure.
    cell = int(t*8)%32
    if cell != v["cursor"]:
        v["cursor"] = cell
        v["archive"][cell] = .38*h.level + .36*e.crack
    if h.note or (h.on and abs(h.pitch-v["focus"])>.21 and v["note"]>.27):
        v.update(note=0., focus=h.pitch, target=(v["target"]+1)%4)
        v["archive"][cell] = 1.
    hit = np.exp(-v["note"]/.49)
    v["running"] += b*(-1 if rewind else 1)
    i, d, near = v["frame"], v["d"], v["near"]
    weight = np.where(near,1.,.06+.20*go).astype('f')
    # Optical zoom. A kick pushes the brackets towards mid-edge, the
    # bass stretches the first arm and shortens the arm across from it.
    kick = max(0.,1-v["kick"]/1.1)**2
    hunt = (.5+.5*np.sin(.82*t))*(1-go)
    inset = (.018+.16*kick+.1*hunt+.058*hit)*f.knob["zoom"]
    radius = v["corner"]-inset
    width = .108+.041*go+.064*e.rumble+.047*v["side"]*v["flip"]+.045*punch
    bracket = (radius>=0)&(radius<width)&(near | (v["top"]==bool(n//8%2)))
    # One corner is always the recording light until the footage is wiped.
    edge = bracket & (radius>width-.035)
    blue = (.52+.38*go)*weight
    ink(rgb,i,c["focus"],bracket*blue)
    ink(rgb,i,c["video"],edge*weight*(.46+.25*hit))
    if age>8:
        rgb[i[v["lamp"]]] = c["rec"]*(.68+.29*e.rumble)

    # Time code on the outside strips. A snare offsets the two fields.
    snap = max(0.,1-v["tear"]/.85)
    shift = snap*v["flip"]*f.knob["tracking"]
    track = d + shift*np.where(v["line"]>.48,.21,-.12).astype('f')
    if v["take"]>=2 and rewind:
        track = np.where(v["right"],track,4-track+.5*v["running"])
    pos = track*8 - 2*v["running"]
    slots = np.floor(pos).astype(int)
    replay = v["reel"] if rewind and v["take"] else v["archive"]
    signal = replay[slots%32]
    marks = (pos-slots < .49)&(signal>.15)&(~bracket | (v["line"]>.58))
    ink(rgb,i,c["video"],marks*weight*(.21+.47*signal)*(.65+.35*go))
    tear = abs(v["corner"]-.46*snap) < (.045+.062*snap)
    ink(rgb,i,c["glitch"],tear*weight*snap*(.26+.23*go)*(v["top"]==(v["flip"]>0)))

    # Lost sync rolls into the four depth rails. Kick drives the lower
    # fields into the distance, snare pulls the upper ones forward.
    j, z = v["rails"], v["z"]
    loop = np.where(v["railtop"],z+ .8-2*v["tear"],.8-z-2*v["kick"])
    ink(rgb,j,c["focus"],(abs(loop)<.41)*go*.79)
    ink(rgb,j,c["video"],(abs(loop)<.11)*go*.57)

    # Evidence wipe. First a single red tongue in two directions, then
    # four dropouts chewing through the picture from the corners. Later
    # takes have one or two independent damaged splices on each edge.
    if age<10 or (s.drops and go>.4):
        if age<3:
            travel = np.minimum(d,4-d)
            if v["take"]%2==0:
                # The cut starts at both bottom corners and eats up the posts.
                travel = abs(travel-1.5)
            elif v["take"]>1:
                travel = 2-travel
            behind = .18+age*.88-travel
            bad = (behind>0)&(behind<.83)
            rim = abs(behind)<.055
        else:
            count = 1 if (v["take"]+n//16)%2 else 2
            phase = d*count + .24*v["running"] + .085*v["line"]*shift
            if n//8%2:
                phase += .31*v["top"]
            cut = abs(phase-np.rint(phase))
            bad = cut < .086+.064*punch+.043*e.rumble
            rim = (cut<.03)&(v["grain"]>.5)
        bad &= near | (v["right"]!=v["top"])
        damaged = i[bad]
        rgb[damaged] = c["rec"]*(weight[bad]*(.65+.32*go))[:,None]
        ink(rgb,i,c["glitch"],rim*weight*.6)
        ink(rgb,j,c["rec"],(abs(z-.37*np.sin(3*t))<.28)*punch*.81)
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))

    # Each pitched squeal grabs a new pair of opposing focus locks. The
    # pitch sets their separation. Hold on the image until the note ends.
    centre = v["target"]*.5+.12+.66*v["focus"]
    delta = d-centre
    lock = abs(delta-2*np.rint(delta/2))
    strength = max(hit,.74*h.level)
    box = (lock<.105+.09*strength)&near
    ink(rgb,i,c["video"],box*(.27+.54*strength)*s.hero_light)
    ink(rgb,i,c["glitch"],(lock<.068)*near*strength*s.hero_light*.67)
    rgb *= min(1.,.22+3*f.energy)
