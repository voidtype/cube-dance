"""Waxomole. Soft avocado heads keep poking out of a whack-a-mole cabinet.
The bass chooses the hole. A butter mallet falls a beat too late and splats wax
along the rail, losing a little of its head with every blow. The clap releases
a decoy on the opposite side. At the drop every mole pops up and the mallet
is a puddle. The second time the game is upside down and the puddle drips."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"Waxomole", "artist":"OPIUO", "bpm":176.0, "seconds":297}
SWATCHES = {"pear":"#b5ff17", "skin":"#00b33e", "wax":"#fff2b6", "pool":"#ffb017",
            "pip":"#ff3650"}
KNOBS = {"bounce":Knob(1,.55,1.45), "melt":Knob(1,.2,2)}
PADS = {"whack":Pad("fire","wax"), "escape":Pad("hold","pear")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    i = np.flatnonzero((z>.76)&(cube.posts|cube.rails))
    # Distance from a hole out along each of the three paths it feeds.
    arm = np.maximum(0.,(g.arm.astype(np.float32)-.17)*1.2)
    front = z>0
    rim = (np.abs(x)+np.abs(z)>1.88)
    return dict(score=Score(),hero=Hero("bass",73,285), croak=Hero("stab",405,970),
                arm=arm, near=g.near, corner=cube.corners, cross=cube.diagonals,
                front=front, pipe=cube.posts, rail=cube.rails, top=y>0,
                field=i, x=x[i], y=y[i], post=cube.posts[i], shaft=rim[i],
                holes=np.arange(8), age=np.full(8,12.), height=np.zeros(8),
                squish=np.full(8,12.), pitch=.3, clock=0., tick=9., snap=9.,
                kick=9., side=-1, aim=1, blows=[], dents=0, start=0,
                low=0., drop=99., inverted=False, turn=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",73,285), croak=Hero("stab",405,970), clock=0.,
                 tick=9., snap=9., kick=9., blows=[], dents=0, start=0, low=0.,
                 drop=99., inverted=False, turn=0, aim=1, side=-1)
        v["age"].fill(12.)
        v["squish"].fill(12.)
        v["height"].fill(0.)
    h,voice = v["hero"],v["croak"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    voice.hear(f.audio,e,f.dt,s.span)
    v["clock"] += b
    v["age"] += b
    v["squish"] += b
    v["tick"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (min(1.,max(e.rumble,h.level)) - v["low"])*(1-np.exp(-b/.13))
    if s.drop:
        v.update(drop=0., start=e.beats, inverted=s.drops%2==0, blows=[], dents=0)
        if f.track and f.track.phrases:
            v["inverted"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)%2==0
        v["age"].fill(0.)
        v["squish"].fill(12.)
    else:
        v["drop"] += b
    d,t = v["drop"],v["clock"]
    n = e.beats-v["start"]
    swap,twin,act = n//8%2,n//16%2,n//32%4
    upside = v["inverted"]
    burst = max(0.,min(1.,(10-d)/2))
    go = max(s.drive,burst)
    k,snap,low = v["kick"],v["snap"],v["low"]
    hit = np.exp(-k/.44)
    build = min(1.,max(0.,1-s.togo/16))
    power = s.light*(1-.82*build**2)
    # The bass launches the real target. A high squeak pops a second
    # head at a different height, so even a quick double has two attacks.
    if h.note or (e.kick and v["tick"]>.36) or f.pad["whack"].pressed:
        v["turn"] += 1
        v.update(tick=0., pitch=h.pitch)
        side = (v["turn"]+swap)%2
        high = (h.pitch>.49) if act in (0,3) else (v["turn"]//2%2==1)
        hole = 1+4*side+2*int(high!=upside)
        if hole==v["aim"]:
            hole ^= 4
        v["aim"] = hole
        v["age"][hole] = 0.
        if twin and go>.52 and v["turn"]%3==1:
            v["age"][hole^6] = 0.
        if d>8 or f.pad["whack"].pressed:
            v["blows"] = v["blows"][-2:]+[[hole,.68 if f.pad["whack"].pressed else 0.]]
    if voice.note and v["tick"]>.22:
        v["age"][v["aim"]^2] = 0.
    if e.snap:
        v["side"] *= -1
        v["age"][v["aim"]^(4 if v["side"]==1 else 6)] = .31
        if go>.45:
            v["age"][v["aim"]^5] = 0.
    for blow in v["blows"]:
        old = blow[1]
        blow[1] += b
        if old<1<=blow[1]:
            v["squish"][blow[0]] = 0.
            v["dents"] += 1
    v["blows"] = [q for q in v["blows"] if q[1]<1.42]
    melt = min(1.,v["dents"]*f.knob["melt"]/44)
    if d<10:
        melt = 1.
    # Elastic heads. Each corner has its own spring and return time.
    ids = v["holes"]
    age,flat = v["age"],v["squish"]
    active = np.clip(1-age/(1.48+.105*ids),0,1)
    spring = np.clip(age*5+.32,0,1)*(1+.22*np.sin(age*(5+.31*ids))*np.exp(-age))
    jump = active*spring*(.84+.35*low)*np.minimum(1.,flat*1.94)
    if d<9 or f.pad["escape"].held:
        ripple = .5+.5*np.cos(t*2.1+ids*1.6)
        jump = np.maximum(jump,.48+.38*ripple+.12*hit)
    v["height"] += (jump-v["height"])*(1-np.exp(-b/.081))
    if s.drop:
        v["height"].fill(.91)
    r,near = v["arm"],v["near"]
    size = v["height"][near].astype(np.float32)*f.knob["bounce"]
    edge = .055+size*.64
    cap = (r<edge)&(size>.12)
    cut = (r>edge-.13)&cap
    front,pipe,rail = v["front"],v["pipe"],v["rail"]
    # Rear holes show through the cabinet as small green crosses.
    visible = front | v["cross"] | ((~v["corner"]) & (burst>.3))
    strength = np.where(front,1.,.49)
    solid = cap & visible & (~v["corner"] | v["cross"] | (size>.43))
    skin = solid*(.49+.27*go+.17*low)*strength
    lime = ((cut & ~v["corner"])|((near==v["aim"]) & cap & v["cross"]))*visible*(.47+.32*low)*strength
    # The crown opens on the kick. A pip under each dome bobs on the squelch.
    pulse = (abs(r-.87*min(1.,k*1.35))<.16)*max(0.,1-k)*go
    lime += pulse*rail*(v["top"]==upside)
    pip = (abs(r-edge+.18)<.082)&solid&pipe
    pit = pip*(.56+.5*voice.level)
    skin *= 1.-pip*.84
    # Clap sends a double spurt along the two upper side rails.
    spray = (abs(r-min(.98,snap*1.85))<.19)*max(0.,1-snap)*go
    pink = spray*rail*(v["top"]!=upside)
    # Whacked domes flatten sideways into an expanding ring of butter.
    behind = 1.48*flat[near]-r
    spat = (behind>0)&(behind<.52)&front&(~v["corner"])
    splash = spat*np.clip(1-behind/.52,0,1)*.93
    for j in range(3):
        rgb[:,j] = (skin*c["skin"][j]+lime*c["pear"][j]+(pit+pink)*c["pip"][j]
                    +splash*c["pool"][j])*power
    # The cream hammer falls down the front. Its handle is only one rod.
    i,x,y,post = v["field"],v["x"],v["y"],v["post"]
    head = np.zeros_like(y)
    for hole,age in v["blows"]:
        high = 1 if hole&2 else -1
        on = (x>0)==bool(hole&4)
        loc = -.66+1.46*min(1.,age)**2-.86*max(0.,age-1.)
        gap = loc-high*y
        half = .19-.096*melt+.052*hit
        tool = (abs(gap)<half)*.92+((gap>half+.045)&(gap<.85)&v["shaft"])*.63
        head = np.maximum(head,tool*on*post*min(1.,(1.42-age)*3))
    # A rocking puddle left behind. The inverted one leaks in strings.
    tilt = .34*np.sin(t*.73)+.14*v["side"]
    spread = .11+.21*melt+.36*burst+.14*hit
    wet = (y>0)==upside
    puddle = (~post)&wet&(abs(x-tilt)<spread)
    wax = puddle*(.35+.38*melt+.23*burst)
    # Ripples travel in from the edges of the melted hammer head.
    crest = abs(abs(x-tilt)-spread+.075)<.058
    head = np.maximum(head,crest*puddle*burst*.66)
    if upside:
        fall = (y+.43*t+.24*np.sign(x))*.92
        wax += post*(abs(fall-np.rint(fall))<.093)*(.23+.58*burst)
    for j in range(3):
        rgb[i,j] = (rgb[i,j]*(1-.8*head) + head*c["wax"][j]*s.hero_light*(1-.64*build)
                    + wax*c["pool"][j]*power)
    rgb *= min(1.,.15+3*f.energy)
