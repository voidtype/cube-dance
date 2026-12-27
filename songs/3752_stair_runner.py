"""A loose stair runner. Two ends of the same piece of garnet cloth hang
from the top landing, moving down a brass rod with each breath of the voice.
One drummer kicks pleats into the slack, the other rattles the fittings.
The rods fall out at the chorus. Cloth tumbles to the floor, spills under
the audience and finally catches by the fringe and whips back upstairs."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Staircase", "artist": "Radiohead", "bpm": 128.65, "seconds": 271}
SWATCHES = {"pile":"#b10822", "silk":"#ff3d21", "rod":"#f99b32", "linen":"#ffe6ae"}
KNOBS = {"slack": Knob(1,.3,1.8), "fringe": Knob(1,.25,2)}
PADS = {"unpin": Pad("fire","rod"), "haul": Pad("hold","linen")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T.astype(np.float32)
    # Down each side, bending under the bottom landing and over the top.
    side = cube.rails & (abs(x)>abs(z))
    face = (z>0)&~side
    i = np.flatnonzero(face)
    d = np.where(cube.posts|cube.corners,1-y,np.where(y>0,abs(x)-1,3-abs(x)))
    d[cube.corners] += np.sign(y[cube.corners])*(abs(x[cube.corners])-1)
    lane = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.uniform(-1,1)
    j = np.flatnonzero(side)
    return dict(score=Score(),hero=Hero("voice",305,805),
                curtain=(i,d[i],np.sign(x[i]),lane[i],cube.diagonals[i],cube.corners[i]),
                landing=(j,1-z[j],y[j]>0,np.sign(x[j])),
                slip=0.,clasp=.52,next=.52,age=9.,tap=9.,thud=9.,turn=-1,
                rolls=0.,t=0.,low=0.,fall=90.,act=0,side=1,notes=0,old=False)


def add(rgb,i,tone,a):
    lit = np.flatnonzero(a>.008)
    idx = i[lit]
    v = a[lit].astype(np.float32)
    for k in range(3):
        rgb[idx,k] += tone[k]*v


def render(f,rgb):
    m,c = f.state,f.colour
    if f.discontinuity:
        m.update(hero=Hero("voice",305,805),age=9.,tap=9.,thud=9.,fall=90.,act=0,old=False,
                 slip=0.,clasp=.52,next=.52,t=0.,notes=0,rolls=0.,low=0.)
    h = m["hero"]
    s = m["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    m["t"] += b
    t = m["t"]
    chorus = bool(f.track and f.track.phrase and f.track.phrase.kind=="chorus")
    if s.drop or (chorus and not m["old"] and f.energy>.16):
        m.update(act=max(1,s.drops),fall=0.,rolls=0.,slip=0.,age=0.)
        if chorus:
            m["act"] = max(1,sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                                 for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    m["old"] = chorus
    if f.pad["unpin"].pressed:
        m["fall"] = 0.
    m["fall"] += b
    m["age"] += b
    m["thud"] = 0. if e.kick else m["thud"]+b
    m["tap"] = 0. if e.snap else m["tap"]+b
    if e.snap:
        m["turn"] *= -1
    if h.note:
        m["age"] = 0.
        m["notes"] += 1
        m["side"] *= -1
        m["next"] = .24+.29*(m["notes"]%6)
        m["slip"] += .29
    m["clasp"] += (m["next"]-m["clasp"])*(1-np.exp(-b/.19))
    m["low"] += (e.rumble-m["low"])*(1-np.exp(-b/.16))
    fall,act = m["fall"],m["act"]
    up = (act>=3 and s.storm>.5) or f.pad["haul"].held
    loose = min(1.,max(0.,(10-fall)/2))
    weight = max(s.drive,loose)
    loud = min(1.,f.energy*2.8+.18)
    voice = max(h.level,np.exp(-m["age"]/.48))
    section = s.scene%3
    slack = f.knob["slack"]
    kick,snap,low = m["thud"],m["tap"],m["low"]
    power = max(s.light,loose)*(.34+.66*max(0.,min(1.,s.togo/8)))
    m["rolls"] += b*((.64+low*.46)*loose+.15*s.storm+.03)
    # Hook over the upper rail. The two free ends lag independently, then
    # the brass rod crossing them is pulled clear in one stroke.
    i,d,side,lane,cross,corner = m["curtain"]
    if up:
        d = 2-d
    sway = .19*np.sin(t*.36)+.1*np.cos(t*.93)
    sag = .16*slack*low*np.sin(4*d-.94*t+side*(1+section))
    slip = m["slip"]-max(0.,m["next"]-m["clasp"])
    if section==1:
        sway += .23*np.sin(t*.81)
    fold = d+sag+side*sway-.09*lane
    # A kick sends one ridge back up the hanging cloth, bass gathers more.
    hump = 2.42-2.85*kick
    ridge = np.clip((.35-abs(fold-hump))*10,0,1)*max(0.,1-kick)*weight
    drape = fold-.19*ridge*slack
    length = .48+.80*weight+.38*s.storm+side*(.38*np.sin(t*.31)+.20*m["side"])+.23*voice
    if loose:
        length = (1-loose)*length + loose*(1.24+1.4*min(1.,fall*.88)+.33*np.sin(t*1.8+side))
    edge = drape-length
    pattern = drape-m["rolls"]-.33*slip
    wave = np.cos((5.35,3.9,6.8)[section]*pattern+side*(section==2))
    pleat = np.clip((wave+.08)*2,0,1)
    cloth = (edge<0)&(d>-.88+.14*np.sin(.4*t+side))
    lit = cloth*(~corner|(~cross & (side==m["side"]))| (loose>.5))
    pile = (.34+.43*weight+.24*loose)*(.085+.915*pleat)
    add(rgb,i,c["pile"],lit*pile*power)
    add(rgb,i,c["silk"],lit*(wave>.63)*(.21+.35*low+.35*loose)*power)
    add(rgb,i,c["silk"],ridge*power*(~corner|cross))
    # Brass at rest. Unpinned rods separate in free fall, then rebound.
    travel = (.17*slip+.08*np.sin(t*.58)) if not loose else .39*m["rolls"]**1.5
    rod = (d-travel)/(.37 if act!=2 else .46)
    bar = (abs(rod-np.rint(rod))<.105)&(d>.14)&(d<1.86)
    bar &= (side==m["side"]) | (loose>.1) | (section==2)
    add(rgb,i,c["rod"],bar*(.32+.38*weight+.28*loose)*power)
    bang = np.clip((.41-abs(d+1-3.9*snap))*13,0,1)*(side==m["turn"])
    add(rgb,i,c["linen"],bang*weight*max(0.,1-snap)*power)
    # A thick, torn hem and its fine pale leading fringe follow the singer.
    fringe = (edge>-.055)&(edge<(.11+.082*lane)*f.knob["fringe"])
    add(rgb,i,c["rod"],(abs(edge+.14)<.115)*(.58+.44*voice)*power)
    add(rgb,i,c["linen"],fringe*(.42+.63*voice)*s.hero_light)
    hook = abs(d-m["clasp"]-.06*side)
    add(rgb,i,c["linen"],(hook<.13+.055*voice)*(side==m["side"])*(.32+voice)*s.hero_light)
    # The pleat nearest the audience doubles back on itself on the kick.
    # Seen head on, a copper V runs from the middle out to both feet.
    foot = abs(3-d-1.78*kick)
    front = (d>2.12)&(foot<.27)&~corner
    add(rgb,i,c["silk"],front*max(0.,1-kick)*weight*power*1.12)
    add(rgb,i,c["rod"],front*(foot<.085)*max(0.,1-kick)*weight*power)
    # A heap on the landing. The snare pulls a fold out across the other one.
    j,run,top,which = m["landing"]
    if up:
        top = ~top
    rumple = run+.15*which*np.sin(t*.75)+.3*low
    heap = (np.cos(7*rumple-4*m["rolls"])>.36)&~top
    add(rgb,j,c["pile"],heap*power*(.16+.68*weight))
    tug = abs(run-2.5*np.where(top,snap,kick))
    add(rgb,j,c["rod"],(tug<.27)*power*weight*.78)
    if loose:
        add(rgb,j,c["silk"],(np.sin(5*rumple-5*m["rolls"])>.18)*loose*.86)
    rgb *= loud
