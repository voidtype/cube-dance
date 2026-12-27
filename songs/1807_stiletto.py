"""Boy I Might. A patent cherry pump teeters on one toe over a mirrored
bar. A syllable catches the buckle. The kick nudges it loose, the snare
snaps the heel back, and its reflection stretches with the bass.
The singer lets go at the drop. A thin spike punches into the floor,
sending cracks of rose light along the tiles. Heel and toe trade places
in the first chorus. The second shoe joins for the last dance."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Boy I Might", "artist":"Mitekiss;Jessica Wilde", "bpm":132.02, "seconds":218}
SWATCHES = {"cherry":"#ed001e","rose":"#ff228c","patent":"#ffe4ed","wine":"#a00048","glass":"#00bbad"}
KNOBS = {"swing":Knob(1,.25,1.6),"heel":Knob(1,.45,1.55)}
PADS = {"slip":Pad("fire","cherry"),"pair":Pad("toggle","rose")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Each foot follows one continuous path. Zero is the upper corner,
    # two is the floor. The toe is broad, the spike uses one outer rail.
    feet = []
    for side in (-1,1):
        i = np.flatnonzero((z>.77)&(x*side>-.53))
        u = np.where(y[i]>np.abs(x[i]),side*x[i]-1,
                     np.where(-y[i]>np.abs(x[i]),3-side*x[i],1-y[i]))
        outer = (np.abs(x[i])+z[i]>1.87)|(np.abs(y[i])+z[i]>1.87)
        feet.append((i,u,outer,cube.diagonals[i]))
    floor = np.flatnonzero(y<-.78)
    top = np.flatnonzero(y>.78)
    post = np.flatnonzero(cube.posts)
    # Three cracks from the impact point, two across the floor, one back
    # up the reflected leg. A dark fault separates the two bright rims.
    fractures = []
    for side in (-1,1):
        r = np.hypot(x-side*.94,z-.94)+np.maximum(0.,y+.94)
        j = np.flatnonzero((y<-.76)|((x*side>.79)&(z>.78)))
        fractures.append((j,r[j]+.07*np.sin(16*r[j]+x[j]*4),cube.diagonals[j]))
    return dict(score=Score(),hero=Hero("voice",265,980),feet=feet,fractures=fractures,
                low=floor,high=top,post=post,y=y[post],side=x[post]>0,near=z[post]>.78,
                tile=np.where(np.abs(x[floor])>np.abs(z[floor]),z[floor],x[floor]),
                lip=np.where(np.abs(x[top])>np.abs(z[top]),z[top],x[top]),
                front=z[floor]>.72,bar=z[top]>.72, t=0.,beat=0.,k=9.,clap=9.,
                drop=99.,note=9.,pitch=.5,heel=0.,base=0,leg=0,tap=0,lowpass=0.,
                slip=0.,buckle=0,rounds=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",265,980),t=0.,beat=0.,k=9.,clap=9.,drop=99.,
                 note=9.,pitch=.5,heel=0.,base=0,leg=0,tap=0,lowpass=0.,slip=0.,
                 buckle=0,rounds=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["note"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.beat:
        v["beat"] = round(v["beat"])
    v["beat"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.14 and v["note"]>.31):
        v.update(note=0.,pitch=h.pitch,buckle=1-v["buckle"])
    if s.drop:
        # A cue straight into the second chorus still gets both shoes.
        rounds = s.drops
        if f.track and f.track.phrase:
            rounds = max(rounds,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                       for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12))
        v.update(base=e.beats,leg=(rounds-1)%2,rounds=rounds,tap=0)
    v["drop"] = 0. if s.drop or f.pad["slip"].pressed else v["drop"]+b
    n = e.beats-v["base"]
    t,k,clap,age = v["beat"],v["k"],v["clap"],v["drop"]
    impact = np.clip((10-age)/2,0.,1.)
    go = max(impact,s.drive)
    second = v["rounds"]>=2
    dance = age<9 or (s.drops and s.storm>.56 and s.togo>12)
    if e.beat and age>8 and n and n%8==0:
        v["leg"] = 1-v["leg"]
    pair = (second and dance and (age<12 or n//16%2==0)) ^ f.pad["pair"].active
    if e.kick:
        v["tap"] += 1
        v["slip"] = min(.74,v["slip"]+.33+.16*e.rumble)
    if e.snap:
        v["slip"] *= .25
    v["slip"] *= np.exp(-b/.82)
    v["heel"] += (v["slip"]-v["heel"])*(1-np.exp(-b/.19))
    v["lowpass"] += (e.rumble-v["lowpass"])*(1-np.exp(-b/.13))
    bass = v["lowpass"]
    close = min(1.,max(0.,s.togo/8))
    # The turquoise mirror is inlaid in black. Its squares tip up on
    # the bass and slide out from under the toe on each kick.
    i,u = v["low"],v["tile"]
    stride = (-1 if v["tap"]%2 else 1)*np.exp(-k/.51)
    gap = np.abs((u*(2 if s.scene%2 else 2.6)+stride*.56+.5)%1-.5)
    tile = (gap<.065+.105*bass)&(v["front"]|((go>.6)&(n//8%2==1)))
    rgb[i[tile]] = c["glass"]*(.31+.46*bass)
    if k<.79:
        mark = (np.abs(np.abs(u)-min(.96,1.29*k))<.13)&(v["front"]|(u*stride>0))
        rgb[i[mark]] = c["rose"]*(.29+.7*go)
    # A snare snaps the bar light shut like a clasp, leaving a single
    # glint in the ceiling between hits.
    i,u = v["high"],v["lip"]
    clasp = np.abs(np.abs(u)-.91*max(0.,1-clap*1.57))
    shine = (clasp<.098+.054*e.crack)&(v["bar"]|(clap<.69))
    rgb[i[shine]] = c["rose"]*(.43+.56*e.crack)
    rgb[i[shine&(clasp<.052)]] = c["patent"]*(.37+.61*e.crack)
    # A long red reflection scalloped by the edge of the glass.
    j,y = v["post"],v["y"]
    forward = v["side"]==v["leg"]
    lilt = np.cos(np.pi*t/2)*f.knob["swing"]
    stretch = y*np.where(forward,1.,-1.)+.25*lilt
    mark = (np.abs(stretch+.29-.4*bass)<.13+.27*bass)&(v["near"]|forward)
    rgb[j[mark]] = c["wine"]*(.36+.64*go)
    echo = (np.abs(stretch-.45+.59*e.thump)<.089+.13*go)&v["near"]
    rgb[j[echo]] = c["glass"]*(.28+.49*go)
    # Heel strike. A rose fracture races out, then the fine cracks
    # contract towards the point of impact on the next backbeat.
    if dance:
        for leg,(i,d,cross) in enumerate(v["fractures"]):
            if leg!=v["leg"] and not pair and not impact:
                continue
            a = age-.58 if age<2.5 else k
            if a<0:
                continue
            wave = np.abs(d-min(2.7,2.17*a))
            fissure = (wave<.33+.19*impact)|(cross&(d<1.25))
            rgb[i[fissure]] = c["rose"]*(.62+.43*impact)
            rgb[i[wave<.073]] = c["patent"]*.9
            if impact:
                shard = (np.sin(10*d-3*t)>.32)&(d<1.96)
                rgb[i[shard]] = c["cherry"]*(.59+.41*impact)
    rgb *= (.22+.78*close)*s.light*(.35 if age<.58 else 1.)
    # A pendulum around the top corner, then free fall. The shoe turns
    # toe first on landing and rocks on the spike with each bass hit.
    call = max(h.level,np.exp(-v["note"]/.46))
    for leg,(i,u,outer,cross) in enumerate(v["feet"]):
        if leg!=v["leg"] and not pair:
            continue
        offset = .51 if leg!=v["leg"] else 0.
        fall = min(1.,max(0.,(age-offset)/.71))
        swing = lilt if not offset else -lilt
        center = -.19+.36*swing+v["heel"]+.18*(1-close)
        if dance:
            center = center*(1-fall**2)+(2.23+.16*swing-.41*v["heel"])*fall**2
        d = u-center
        if dance and fall>=1:
            d = -d
        # The cutout under the arch is black even over the reflection.
        toe = (d>-.58)&(d<-.045)
        instep = (d>=-.045)&(d<.35)&outer
        cap = (d>=.35)&(d<.5)
        spike = (d>=.5)&(d<.5+.47*f.knob["heel"])&outer
        shoe = toe|instep|cap|spike
        rgb[i[(d>-.72)&(d<1.09)]] *= .04
        bright = s.hero_light*(.72+.25*go+.19*impact)
        rgb[i[shoe]] = c["cherry"]*bright
        rgb[i[spike|cross&shoe]] = c["rose"]*bright
        # A moving highlight on the toe, a separate hard buckle on the
        # heel for the answer. Held vowels draw the highlight out.
        at = -.49+.32*v["pitch"] if not v["buckle"] else .42
        glint = np.abs(d-at)<.045+.094*call
        rgb[i[glint]] = c["patent"]*(.44+.79*call)*s.hero_light
        tip = (np.abs(d-.5-.47*f.knob["heel"])<.045)&outer
        rgb[i[tip]] = c["patent"]*bright
    # A hard specular streak marks the fall on the very first beat.
    # The mirror catches it from below and the two collide at the heel.
    if age<1.35:
        fall = min(1.,age/.71)
        foot = 1.-1.91*fall**2
        j = v["post"]
        active = v["near"]&((v["side"]==v["leg"])|pair)
        tail = v["y"]-foot
        gain = min(1.,(1.35-age)*1.8)*s.hero_light
        rgb[j[active&(tail>0)&(tail<.83)]] = c["rose"]*gain
        rgb[j[active&(np.abs(tail)<.17)]] = c["patent"]*gain
        spark = np.abs(v["y"]+.91-.74*(1-fall))
        rgb[j[v["near"]&(spark<.26)]] = c["rose"]*gain
        shot = np.abs(np.abs(v["tile"])-(.16+.78*fall))
        rgb[v["low"][shot<.22]] = c["rose"]*gain
        rgb[v["low"][shot<.095]] = c["patent"]*gain
    rgb *= min(1.,.18+3.2*f.energy)
