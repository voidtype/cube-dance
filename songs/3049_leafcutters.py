"""Komorebi. Violet leafcutters shoulder scraps of noon. A note cuts a sunlit
piece from the canopy and sends it down one of the two trails. The bass opens
the nest wider, kicks roll seeds into it and the snare shears a fresh leaf.
At the drop the nest splits and the ants march in ranks. On the last drop
they carry the sun back up and stitch it into the canopy before evening.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Komorebi", "artist": "Jade Cicada", "bpm": 180.0, "seconds": 181}
SWATCHES = {"moss": "#92c600", "noon": "#ffdc12", "sun": "#fffbc1",
            "ant": "#7231ff", "feet": "#bb84ff"}
KNOBS = {"stride": Knob(1,.5,1.7), "scraps": Knob(1,.45,1.6)}
PADS = {"cut leaf": Pad("fire","noon"), "uphill": Pad("toggle","ant")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.30).T
    cross = cube.rails & (abs(x)<abs(z))
    i = np.flatnonzero((cross | cube.posts | cube.corners) & (z>0))
    # Two continuous trails. Zero at the centre of the canopy, three at
    # the nest. Each side gets its own strides, snips and carried scraps.
    path = np.where(cross,np.where(y>0,abs(x),3-abs(x)),1.5-y*.5)
    side = np.flatnonzero(cube.rails & ~cross)
    rear = np.flatnonzero(cube.posts & (z<0))
    lane = np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1,1)
    roads = {}
    for flip in (False,True):
        for hand in (-1,1):
            pix = i[np.sign(x[i])==hand]
            dist = 3-path[pix] if flip else path[pix]
            order = np.argsort(dist)
            roads[flip,hand] = pix[order],dist[order],lane[pix[order]]
    return dict(roads=roads,score=Score(), hero=Hero("lead",295,725), i=i, p=path[i],
                sign=np.sign(x[i]), lane=lane[i], side=side, z=z[side], top=y[side]>0,
                rear=rear, back=y[rear], cut=9., clap=9., kick=9., pitch=.5, hand=1,
                walk=0., time=0., pieces=[], low=0., trip=0, age=99., latch=False,
                trail=np.zeros((cube.n,3),np.float32))


def draw(rgb, idx, colour, a):
    j = np.flatnonzero(a>.008)
    pix, strength = idx[j], a[j].astype(np.float32)
    for ch in range(3):
        rgb[pix,ch] += colour[ch]*strength


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",295,725), cut=9., clap=9., kick=9., hand=1,
                 walk=0., time=0., pieces=[], low=0., trip=0, age=99., latch=False)
        v["trail"].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    phrase = f.track.phrase if f.track else None
    chorus = phrase and phrase.kind=="chorus"
    if not chorus:
        v["latch"] = False
    start = (not v["latch"] and (s.drop or e.beat or e.kick) and f.energy>.08) if chorus else (not phrase and s.drop)
    if start:
        v.update(latch=True,trip=v["trip"]+1,age=0.,walk=0.,pieces=[])
        if phrase:
            v["trip"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15)
    else:
        v["age"] += b
    age = v["age"]
    march = np.clip((11-age)/3,0,1)
    go = max(march,s.drive)
    reverse = (v["trip"]>=2) != f.pad["uphill"].active
    v["kick"] = 0. if e.kick or start else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["cut"] += b
    v["time"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low,t,k,clap = v["low"],v["time"],v["kick"],v["clap"]
    block, act = e.beats//8, (s.scene+v["trip"])%3
    stride = (.10+.18*go+.19*low+.15*np.exp(-k/.29))*f.knob["stride"]
    v["walk"] += stride*b
    walk = v["walk"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["cut"]>.28) or f.pad["cut leaf"].pressed:
        v.update(hand=-v["hand"],pitch=h.pitch,cut=0.)
        v["pieces"] = v["pieces"][-3:]+[[.19+.47*h.pitch,v["hand"],h.pitch,0.]]
    i,sign,lane = v["i"],v["sign"],v["lane"]
    p = 3-v["p"] if reverse else v["p"]
    # Dapple. Each leaf has an unlit nick in the middle. The snare cuts
    # clear across the canopy, turning the edges briefly pale.
    sway = .09*np.sin(.64*t+sign*1.6)+.053*lane
    leaf = np.sin((p+sway)*(16 if block%2 else 12))
    canopy = (p<.98)&(leaf>.23-.22*low)
    notch = (sign==v["hand"]) & (abs(p-.19-.47*v["pitch"])<.19) & (v["cut"]<.78)
    canopy &= ~notch
    draw(rgb,i,c["moss"],canopy*(.54+.30*go))
    draw(rgb,i,c["noon"],canopy*(leaf>.76)*(.31+.48*h.level))
    shear = abs(p-.07-clap*1.65-.06*lane)
    draw(rgb,i,c["sun"],(shear<.105)*max(0.,1-clap)*(.45+.55*go))
    j,z = v["side"],v["z"]
    above = v["top"] != reverse
    flick = np.sin(z*7+.82*t+np.sin(z*3+t*.3))
    draw(rgb,j,c["moss"],above*(flick>.66)*(z>-.38)*(.32+.36*go))
    draw(rgb,j,c["sun"],above*(abs(z-.92+2.4*clap)<.14)*go*max(0.,1-clap))
    # The nest is hollow. Low notes prise the two lips apart and leave a
    # black chamber between them. A kick sends a seed skidding into it.
    r = 3-p
    lip = .17+.37*low+.16*march
    shell = abs(r-lip)
    draw(rgb,i,c["ant"],(shell<.112+.053*go)*(.66+.31*go))
    draw(rgb,i,c["feet"],(shell<.056)*(.37+.51*low))
    seed = abs(r-1.05+min(1.,k*1.49))
    draw(rgb,i,c["noon"],(seed<.13)*go*max(0.,1-k))
    draw(rgb,j,c["ant"],(~above)*(abs(z+.91-2.1*k)<.21)*go*max(0.,1-k))
    # Marching ranks. At speed the ants high-step on the kicks. After
    # eight beats they fall out of step, then one line starts coming home.
    single = (block%2==1 and not march)
    offset = (.36 if single else 0.)*(sign<0)
    counter = act==2 and block%4>=2 and not march
    dirn = sign if counter else 1.
    spacing = .75 if march or act==1 else 1.
    step = (p-dirn*walk+offset)/spacing
    foot = (step-np.rint(step))*spacing
    trail = (p>.98)&(p<2.04)
    body = trail & ((abs(foot)<.066)|(abs(foot-.144)<.029))
    draw(rgb,i,c["ant"],body*(.42+.59*go))
    legs = abs(foot+.06*lane*np.sin(6*t))
    draw(rgb,i,c["feet"],trail*(legs<.027)*(.29+.5*go))
    if march:
        # The entire file shoulders sunlight together. At the second
        # opening the procession pours out of the nest in reverse.
        cargo = abs(foot+.21+.042*lane)
        draw(rgb,i,c["noon"],(cargo<.111)*march)
        draw(rgb,i,c["sun"],(cargo<.046)*march)
        draw(rgb,j,c["noon"],(abs(flick)<.26)*march*.67)
    if go>.4:
        back = np.sin(v["back"]*(7+act)-walk*6)
        draw(rgb,v["rear"],c["ant"],(back>.75)*go*.6)
    dim = np.clip(s.togo/8,0,1)
    rgb *= max(march,s.light*(.19+.81*dim))*(1-.24*h.shine)
    # Every pitched cut opens a fresh hole above one worker. Keep the
    # old pieces in flight, with the most recent bite at full brightness.
    for a in v["pieces"]:
        a[0] += b*stride*(1.05+.26*a[2])
        a[3] += b
        pix,dist,strip = v["roads"][reverse,a[1]]
        left,right = np.searchsorted(dist,(a[0]-.33,a[0]+.46))
        px = pix[left:right]
        d = dist[left:right]-a[0]-.044*strip[left:right]*np.sin(t*3+a[2]*4)
        width = (.072+.079*a[2])*f.knob["scraps"]
        bright = max(.64,np.exp(-a[3]/.76))*s.hero_light
        draw(rgb,px,c["noon"],(abs(d)<width)*bright)
        draw(rgb,px,c["sun"],(abs(d+.028)<width*.45)*bright)
        draw(rgb,px,c["ant"],(abs(d-width-.078)<.048)*bright)
    v["pieces"] = [a for a in v["pieces"] if a[0]<3.13]
    rgb *= min(1.,.21+3.5*f.energy)
    v["trail"] *= np.exp(-b/.11)
    np.maximum(rgb,v["trail"],out=rgb)
    v["trail"][:] = rgb
