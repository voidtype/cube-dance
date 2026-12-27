"""By a thread. The skylight is a slit of silver above the crowd. A thief
descends on a single filament folded over its edge. A bead swells on each
chord, slips and lands in a glove. The next one misses. On the drop the floor
shatters into lilac ripples and the cable winds him back up. The second leak
hits both sides and the two sets of cracks run into one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"By A Thread (Hybrid Minds Remix)", "artist":"Mediks", "bpm":174.0, "seconds":306}
SWATCHES = {"glass":"#985aff", "silver":"#c5e0ff", "bead":"#01ffeb", "fault":"#4118e3"}
KNOBS = {"winch":Knob(1.,.4,1.7), "ripples":Knob(1.,.5,1.6)}
PADS = {"slip":Pad("fire","bead"), "catch":Pad("hold","silver")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    u = (1-y)*.5
    floor = np.flatnonzero((y<0)&~cube.posts)
    roof = np.flatnonzero((y>0)&~cube.posts & (z>-.32))
    posts = np.flatnonzero(cube.posts)
    # One outside chord continues the thread around the elbow.
    string = (z>.96)&((abs(x)>.96)|((y>.96)&~cube.posts))
    paths = []
    for side in (-1,1):
        lead = np.flatnonzero((z>.73)&(x*side>0)&(cube.posts|(y>.74)))
        hand = np.flatnonzero((z>.73)&(x*side>.74)&(cube.posts|cube.corners))
        across = np.hypot(x[floor]-side*.91,z[floor]-.91)*.52
        along = np.maximum(0,.92-z[roof])+1-side*x[roof]
        paths.append((lead,np.where(cube.posts[lead],u[lead],0.),string[lead],
                      hand,u[hand],across,along))
    return dict(score=Score(),hero=Hero("lead",395,965),paths=paths, tick=0., kick=9., crack=9.,
                spin=0., start=0, act=0, low=.0, chord=9., tune=.45, leak=99., hoist=.22,
                floor=floor, ripple=np.hypot(x[floor],1-z[floor]), lace=cube.diagonals[floor],
                glint=cube.rng.random(len(floor)).astype(np.float32), roof=roof,
                posts=posts, rise=1-u[posts], depth=(z[posts]<0).astype(np.float32),
                sign=np.sign(x[posts]), lane=(abs(x[posts])>.96).astype(np.float32))


def light(rgb,i,tone,value):
    j = np.flatnonzero(value>.012)
    rgb[i[j]] += value[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",395,965),kick=9.,crack=9.,chord=9.,act=0,start=0,
                 leak=99.,hoist=.22,spin=0.,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,act=s.drops,spin=0.)
        if f.track and f.track.phrase:
            v["act"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+s.span*.45))
    n = e.beats-v["start"]
    scene, swap, back = s.scene%4,n//16%2,n//8%2
    double = v["act"]>=2
    side = (swap+int(double))%2 if s.since>8 else int(double)
    # A mix-in halfway through a quiet passage still has a previous
    # skylight if the deck has already played its first chorus.
    if s.togo<32:
        side = int(v["act"]>0 or bool(f.track and any(
            p.kind=="chorus" and p.time<(f.track.elapsed or 0) for p in f.track.phrases)))
    v["tick"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["leak"] = 0. if s.drop or f.pad["slip"].pressed else v["leak"]+b
    v["chord"] += b
    if h.note or (h.on and abs(h.pitch-v["tune"])>.14 and v["chord"]>.25):
        v.update(chord=0.,tune=h.pitch)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low,t,k,r = v["low"],v["tick"],v["kick"],v["crack"]
    burst = max(0.,min(1.,(12-v["leak"])/3))
    go = max(s.drive,burst)
    v["spin"] += b*(.15+go*(.43+.74*low)+.52*burst)*f.knob["winch"]
    spin = v["spin"]
    # Descend by inches until the second bead gets away. Ratchet back
    # hard, then pay out the cable in short dives between snares.
    if s.togo<32:
        want = .35+.31*(1-s.togo/32)
    elif v["leak"]<5:
        want = .66-.53*min(1.,v["leak"]*.57*f.knob["winch"])**2
    else:
        want = .37+.21*np.sin(spin*.63)+.12*go*low
    v["hoist"] += (want-v["hoist"])*(1-np.exp(-b/(.12 if burst else 1.2)))
    led,down,cable,hand,u,d,skylight = v["paths"][side]
    # The fragile floor. Lilac shards radiate from the landing point of
    # the bead. Bass bends their spacing, the kick drives a second front.
    i = v["floor"]
    coord = np.minimum(d,v["paths"][1-side][5]) if double else d
    if scene==2 and not burst:
        coord = v["ripple"]*.66
    radial = coord*(2.6+.55*low+back*.43)-spin
    radius = abs(radial-np.rint(radial))
    shards = np.clip((.15+.044*low-radius)*13,0,1)
    if go<.42:
        shards *= .20+.80*(v["glint"]>.42)
    light(rgb,i,c["glass"],shards*(.39+.34*go+.17*burst))
    light(rgb,i,c["fault"],v["lace"]*(.18+.36*low))
    front = np.clip((.18-abs(coord-1.28*k))*8,0,1)
    light(rgb,i,c["bead"],front*(.15+.34*go))
    if burst:
        hot = np.clip((.36-abs(coord-1.33*v["leak"]))*7,0,1)
        light(rgb,i,c["silver"],(.85*hot+.26*(radius<.06))*burst)
    # Each crack climbs all four uprights. In the return, the other
    # side answers from above and the two packets pass through one another.
    i,y,delay,sign = v["posts"],v["rise"],v["depth"],v["sign"]
    offset = .18*delay+.12*(sign==(2*side-1))*(1-burst)
    height = 1-y if scene==3 and not burst else y
    q = (height+offset)*(.98+.64*go+.37*back)+v["lane"]*.07-spin
    band = abs(q-np.rint(q))
    shell = np.clip((.105+.059*low+.045*burst-band)*14,0,1)
    weight = (.27+.48*go)*(.98-.62*delay)
    light(rgb,i,c["glass"],shell*weight*f.knob["ripples"])
    launch = np.clip(1-abs(y+offset-.04-.95*k)*6.7,0,1)
    light(rgb,i,c["bead"],launch*go*(.53-.27*delay))
    if double or burst:
        cut = np.clip(1-abs(1-y+offset-1.05*r)*8,0,1)
        light(rgb,i,c["silver"],cut*go*(.25+.10*burst)*(1-.69*delay))
    # The take-up reel whips one end of the line over the roof.
    i = v["roof"]
    coil = abs(skylight-2.28*r)
    tail = np.clip(1-coil/.41,0,1)
    light(rgb,i,c["silver"],tail*(.19+.35*go))
    if go>.2:
        groove = skylight*(1+scene*.3)+spin
        light(rgb,i,c["fault"],(abs(groove-np.rint(groove))<.115)*go*(.57+.23*burst))
    rgb *= s.light*(.17+.83*max(0.,min(1.,s.togo/8)))
    # Cut the dark figure out of the rings. The glove closes just before
    # the bead would hit. A longer fall in the last two beats misses it.
    waist = v["hoist"]
    gap = u-waist
    rgb[hand[abs(gap)<.107]] *= .08
    light(rgb,led,c["silver"],cable*(down<waist-.06)*(.53+.43*h.level)*s.hero_light)
    light(rgb,hand,c["glass"],(abs(gap+.06)<.018)*s.hero_light)
    loose = s.togo<1.8 and not f.pad["catch"].held
    hold = .18+.09*v["tune"]
    fall = min(1.,max(0.,(v["chord"]-.12)/.87))
    bead = waist+.014+hold*fall**2
    if loose:
        bead = waist+(1-waist)*(1-s.togo/1.8)**2
    glove = waist+.014+hold
    light(rgb,hand,c["silver"],(abs(u-glove)<.023)*(.39+.55*fall)*s.hero_light)
    size = .036+.033*h.level+.014*e.thump
    shine = max(.44,h.level,np.exp(-v["chord"]/.43))
    light(rgb,hand,c["bead"],(abs(u-bead)<size)*shine*(1. if loose else s.hero_light))
    light(rgb,hand,c["silver"],(abs(u-bead)<.017)*shine)
    rgb *= min(1.,.17+3*f.energy)
