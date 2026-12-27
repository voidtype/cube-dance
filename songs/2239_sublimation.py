"""Sublime. Black iodine chips tick on the hot plate. On each kick a
patch vanishes and a band of violet vapour tears up a post. High notes
nucleate cold lilac points on the front lintel. At the drop the whole plume
crystallises overhead. Later the needles grow in opposing ranks, crack
off on the snare and evaporate before they can hit the plate."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sublime", "artist": "BVNQUET", "bpm": 130.0, "seconds": 151}
SWATCHES = {"chip":"#44249b", "gas":"#8810ff", "ice":"#646adf",
            "lilac":"#bf86ff","point":"#eef1ff"}
KNOBS = {"buoyancy":Knob(1.,.5,1.9), "needles":Knob(1.,.3,1.45)}
PADS = {"boil":Pad("fire","gas"), "freeze":Pad("fire","lilac")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    # Thin and thick facets meet along the diagonal strips of the truss.
    i = np.flatnonzero(cube.posts)
    u = np.where(abs(x)<abs(z),x,z)
    rails = []
    for side in (-1,1):
        j = np.flatnonzero(~cube.posts & (y*side>0))
        front = z[j]>.74
        cell = np.clip(((u[j]+1)*4).astype(int),0,7)
        rails.append((j,u[j],front,cell,lane[j],cube.diagonals[j],z[j]))
    return dict(score=Score(),hero=Hero("lead",385,1180),rails=rails,
                posts=(i,(y[i]+1)*.5,x[i]>0,z[i]>0,lane[i],cube.rng.random(len(i)).astype(np.float32)),
                clock=0.,hot=0.,kick=9.,crack=9.,hit=9.,freeze=99.,pitch=.5,
                fumes=[],order=0,side=1,origin=0,drop=0,seed=3,points=np.zeros(8,np.float32))


def add(rgb,i,col,power):
    take = np.flatnonzero(power>.008)
    if take.size:
        rgb[i[take]] += power[take,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",385,1180),clock=0.,hot=0.,kick=9.,crack=9.,
                 hit=9.,freeze=99.,fumes=[],order=0,origin=0,drop=0)
        v["points"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span))
    if s.drop or f.pad["freeze"].pressed:
        v["freeze"] = 0.
        v["points"][:] = .82
        v["fumes"].clear()
    else:
        v["freeze"] += b
    v["clock"] += b
    t,age = v["clock"],v["freeze"]
    n = e.beats-v["origin"]
    scene = (s.scene+max(0,v["drop"]-1))%3
    answer = n//8%2
    twin = n//16%2
    ice = min(1.,max(0.,(11-age)/3))
    run = max(s.drive,ice)
    ready = min(1.,max(0.,1-s.togo/12))
    v["hot"] += (e.rumble-v["hot"])*(1-np.exp(-b/.16))
    heat = v["hot"]
    v["kick"] += b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["hit"] += b
    if e.kick or f.pad["boil"].pressed or s.drop:
        v["order"] += 1
        which = (v["order"]%2 if scene==0 else (v["order"]%4 in (1,2))) ^ answer
        v.update(kick=0.,side=which)
        v["fumes"] = v["fumes"][-2:]+[[0.,which,bool(twin or ice or f.pad["boil"].pressed)]]
    k,a = v["kick"],v["crack"]
    thump,shatter = max(0.,1-k/.78),max(0.,1-a/.85)
    v["points"] *= np.exp(-b/(.55+.38*ice))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["hit"]>.26) or s.drop:
        j = min(7,int(8*h.pitch))
        if j==v["seed"]:
            j = 7-j
        v.update(hit=0.,pitch=h.pitch,seed=j)
        v["points"][j] = 1.
    power = (.59+.36*run+.16*ice)*(1-.78*ready)*s.light
    frost = max(ice,s.storm*.8 if s.drops else 0.)
    # Flakes on the lower rails. The bite cuts *out* of the solid,
    # leaving the hot violet rim where that flake just was.
    i,u,front,cell,lane,lace,z = v["rails"][0]
    d = u*4+.14*lane
    chip = abs(d-np.rint(d))<(.19+.06*heat)
    off = u-(1 if v["side"] else -1)*(.89-1.52*thump)
    cut = abs(off)<.44
    weight = power*np.where(front,1.,np.where(z<-.75,.04,.37*run))
    add(rgb,i,c["chip"],chip*~cut*weight*(.74+.53*heat))
    add(rgb,i,c["gas"],(abs(abs(off)-.43)<.102)*weight*(.39+.78*thump))
    add(rgb,i,c["lilac"],lace*weight*thump)
    # The gas has a knife edge underneath, with turbulent light above.
    i,y,right,front,lane,grain = v["posts"]
    boiling = .24+heat*.48+.12*np.sin(2.6*t+lane*2.8)
    vapour = np.zeros_like(y)
    for puff in v["fumes"]:
        puff[0] += b*f.knob["buoyancy"]
        tail = puff[0]*(.56+.24*run)-.24
        gap = y-tail-.056*lane
        cloud = np.clip(1-gap/(.18+.19*heat),0,1)*(gap>=0)
        if not puff[2]:
            cloud *= np.where(right==puff[1],1.,.08)
        np.maximum(vapour,cloud,out=vapour)
    v["fumes"] = [q for q in v["fumes"] if q[0]<2.5]
    fog = (abs(y-boiling)<.07+.066*heat)*(.34+.41*heat)
    swirl = .64+.18*np.sin(17*y-4*t+lane*4)+.18*grain
    w = power*np.where(front,1.,.05+.44*ice*(right==bool(answer)))
    add(rgb,i,c["gas"],np.maximum(fog,vapour*1.36)*swirl*w)
    # Rising vapour stops dead at the roof. Inner facets grow shorter
    # than the outer ones, so the point can split off intact on a clap.
    rank = (right==bool(answer))
    beat = .5+.5*np.cos(t*np.pi*.5+lane)
    if scene==0:
        length = .23+.33*beat+.24*heat
    elif scene==1:
        length = .19+.47*np.where(rank,beat,1-beat)+.2*heat
    else:
        length = .19+.16*beat+.46*rank+.16*thump
    length = (length+.18*lane)*f.knob["needles"]
    length = np.clip(length,.08,.93)*max(frost,.28*run)
    notch = 1-y-length
    cold = (notch<0)*(notch>-.14-.075*ice)*(1-.69*shatter)
    add(rgb,i,c["ice"],cold*w*(.51+.66*frost))
    add(rgb,i,c["point"],(abs(notch)<.044)*w*frost)
    fragment = abs(notch-.54*a)
    add(rgb,i,c["lilac"],(fragment<.084)*shatter*w)
    # Each pitch occupies a distinct cell across the front lintel.
    # The answering teeth run down the two side rails on the offbeat.
    i,u,front,cell,lane,lace,z = v["rails"][1]
    tooth = abs(u*4-cell+3.5)
    hat = min(1.,e.air*3.5)*max(0.,1-abs(f.audio.beat-.52)*5)
    crest = (tooth<.15+.06*heat+.09*lane)
    hard = power*np.where(front,1.,np.where(z<-.75,.04,.14+.36*ice))
    add(rgb,i,c["ice"],crest*hard*(.21+.39*run+.53*frost))
    add(rgb,i,c["lilac"],~front*~crest*hat*hard*(lane>0))
    add(rgb,i,c["gas"],lace*(.08+.82*shatter)*hard)
    crack = abs(abs(u)-min(1.,1.67*a))<.136
    add(rgb,i,c["lilac"],crack*shatter*hard)
    note = v["points"][cell]*front*s.hero_light*(tooth<.35)
    add(rgb,i,c["lilac"],note*(.64+.26*crest))
    add(rgb,i,c["point"],(tooth<.175)*note)
    rgb *= min(1.,.08+3.4*f.energy)
