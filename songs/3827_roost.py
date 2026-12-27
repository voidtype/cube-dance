"""Waterfront. Four cormorants on pilings in gunmetal water.
The lead sends one hooked neck diving, then a string of bubbles climbs a
different post. Back on the roost, wet green flight feathers unfold and
hold. The snare shakes them dry. All four open against the sun at the drop,
black crosses cut into its light. Later they fish in pairs, and the last
tide turns their reflections into a second flock.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Waterfront", "artist": "Vorso", "bpm": 128.0, "seconds": 277}
SWATCHES = {"oil": "#00ec84", "sea": "#366285", "pearl": "#caefe7", "weed": "#068767"}
KNOBS = {"wings": Knob(1., .52, 1.42), "tide": Knob(1., .48, 1.45)}
PADS = {"dive": Pad("fire", "oil"), "sun": Pad("hold", "pearl")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    bird = ((x>0).astype(int)+2*(z<0))
    dist = np.minimum(abs(x),abs(z))
    # Two arms of each roost at a right angle. Feathers are cut across
    # the edge, one flight feather longer than its two neighbours.
    arm = np.where(abs(x)<abs(z),abs(y)+abs(z),abs(y)+abs(x))
    wing = np.flatnonzero((~cube.posts) & (y>0))
    post = np.flatnonzero(cube.posts)
    sea = np.flatnonzero((~cube.posts) & (y<0))
    outer = (abs(x)+abs(z)>1.85)
    ripple = (5*x+3.7*z+1.5*np.sin(5*z-2*x)).astype(np.float32)
    return dict(hero=Hero("lead",315,840),score=Score(),
                wings=(wing,bird[wing],1-dist[wing],arm[wing],cube.diagonals[wing],z[wing]>.76),
                posts=(post,bird[post],y[post],outer[post],np.sign(x[post]),z[post]>0),
                sea=(sea,bird[sea],1-dist[sea],ripple[sea],z[sea]>.76,cube.diagonals[sea]),
                age=np.full(4,10.),eye=np.zeros(4),spread=np.array([.72,.25,.08,.08]),
                clock=0.,kick=9.,shake=9.,call=9.,sub=0.,at=0,start=0,drop=0,roll=0.)


def paint(rgb,i,colours):
    for k in range(3):
        rgb[i,k] = sum(tone[k]*light for tone,light in colours)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,840),kick=9.,shake=9.,call=9.,sub=0.,at=0,start=0,drop=0)
        v["age"][:] = 10.
        v["eye"][:] = v["spread"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,drop=s.drops,roll=0.)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["age"][:] = 10.
        v["spread"][:] = v["eye"][:] = 1.
    n = e.beats-v["start"]
    act = v["drop"]
    sun = max(float(f.pad["sun"].held),min(1.,max(0.,(10-s.since)*.5)))
    go = max(s.drive,sun)
    quiet = (f.track and f.track.phrase and f.track.phrase.kind in ("intro","outro"))
    if quiet or (not act and n<48):
        go *= .24
    v["sub"] += (e.rumble-v["sub"])*(1-np.exp(-b/.15))
    low = v["sub"]
    v["clock"] += b
    v["roll"] += b*(.32+1.55*low)*(-1 if (n//16%2) != f.reverse else 1)*(not f.freeze)
    t,roll = v["clock"],v["roll"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["shake"] = 0. if e.snap else v["shake"]+b
    v["call"] += b
    v["age"] += b
    v["eye"] *= np.exp(-b/.55)
    # One call turns a head, the next available bird takes the plunge.
    manual = f.pad["dive"].pressed
    if h.note or manual or (e.beat and go>.55 and v["call"]>3.9):
        order = (0,1,3,0,1,2) if n//8%2 else (1,0,2,1,0,3)
        j = order[v["at"]%6]
        v["eye"][j] = 1.
        if manual or (v["call"]>1.25 and s.since>3 and v["age"][j]>4):
            v["at"] += 1
            v["age"][j] = v["call"] = 0.
            if act==2 and go>.5:
                v["age"][j^3] = 0.
    age = v["age"]
    fold = (.34+.49*go+.17*sun)*(.88+.12*np.cos(t*.64+np.arange(4)*2))
    fold[2:] *= .42+.58*sun
    target = np.where(age<3.1,.06,fold)
    v["spread"] += (target-v["spread"])*(1-np.exp(-b/.32))
    k,slap = v["kick"],v["shake"]
    # Overhead silhouette. Each wing ends in a broken comb, with moving
    # tips and daylight showing through the lacing behind the black X.
    i,j,d,strand,lace,front = v["wings"]
    shiver = np.exp(-slap*2.9)
    span = v["spread"][j]*f.knob["wings"]+.095*shiver*np.cos(12*slap+4*j)
    reach = np.clip((span-d)*26,0,1)
    phase = d*(7 if n//32%2 else 5)+.7*(strand-1.8)+shiver*.4
    barb = phase-np.floor(phase)
    rim = (barb<.22) | (d<.145)
    body = reach*~lace*(barb<.63)*np.where(front,1.,.41+.26*sun)
    body *= np.where((j>=2)&(sun<.2)&(age[j]>6),.16,1.)
    eye = v["eye"][j]*(d<.18)*(~lace)
    shake = (abs(d-1.48*slap)<.117)*(slap<.78)*(barb>.33)*go
    glint = np.clip(1-abs(d-span)*14,0,1)*e.air*go*~lace
    paint(rgb,i,[(c["oil"],body*(.42+.42*rim)+glint),
                 (c["pearl"],body*sun*(.48+.25*rim)+eye*.67+shake*.54*~lace)])
    # The waterline jumps on the kick, then breaks into individual drips.
    i,j,y,out,side,front = v["posts"]
    a = age[j]
    tide = -.76+(.13*np.sin(roll+side)+.29*low+.58*e.thump)*f.knob["tide"]
    band = abs(y-tide)
    water = (band<.082+.10*low)*(.31+.58*go)
    piling = (y<tide)&out
    # Neck, hook and small bright bill. On re-entry the neck stretches
    # straight up. Small bubbles precede it on the other post.
    fall = np.clip(a/1.32,0,1)**2
    rise = np.clip((a-2.4)/.94,0,1)
    head = .73-1.63*(fall-rise)+.06*np.sin(t*1.27+j*1.5)
    neck = head-y
    bird = (neck>-.1)&(neck<.46+.15*h.level)&(out | (neck<.11))
    hook = (abs(neck)<.09)&~out
    stream = age[j^1]-1.08
    bubbles = y+.88-1.21*stream
    foam = (bubbles<0)&(bubbles>-.88)&(abs(np.sin(10*bubbles))<.56)&(stream>0)
    drip = .82-y-1.84*slap
    rain = (abs(drip)<.18)*go*(~out)
    glow = np.where(front,1.,np.where((a<3.5)|(sun>.5),.45,.125))
    paint(rgb,i,[(c["sea"],(water+piling*.28)*glow),
                 (c["weed"],bird*(.8+.95*(a<3.4))*glow),
                 (c["oil"],((band<.09)*e.thump+rain*.75)*glow),
                 (c["pearl"],(foam*.72+hook*(.42+.46*v["eye"][j]+.45*(a<3.4))+sun*(y>.52)*.56)*glow)])
    # Chopped reflections. The bass stretches the oily patches. At the
    # last drop a mirror flock forms in the patches under each piling.
    i,j,d,r,front,lace = v["sea"]
    surf = np.sin(r-roll+.8*np.sin(roll*.41+r*.65))
    patch = surf > (.80-.34*low)*1./f.knob["tide"]
    reflection = (d<v["spread"][j]) & (surf>0) & ~lace
    weight = np.where(front,1.,.24+.23*sun)*(.43+.57*go)
    ring = abs(d-1.36*k)
    moon = sun*.21
    # At the third opening the reflected wings stretch across the entire
    # foot of the arch. The reflected crosses go dark with the real ones.
    if act>=3 and s.storm>.5:
        mirror = (d<v["spread"][j]) & ((d*5+.08*surf)%1<.64) & ~lace
        reflection = mirror
        weight *= (~lace)
        moon = .38+.37*sun
    paint(rgb,i,[(c["sea"],patch*weight),
                 (c["oil"],((ring<.135)*go*.93+reflection*(.16+.35*low))*weight),
                 (c["pearl"],((ring<.062)*go*.55+reflection*moon)*weight)])
    rgb *= (.33+.67*min(1.,f.energy*3.5))*s.hero_light*(.15+.85*min(1.,max(0.,s.togo/8)))
