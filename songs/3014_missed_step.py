"""Falling asleep. Two voices pull the two ends of a lavender sheet down
through blue. A warm weight slips from the middle to the end of the bed.
The drop tears the sheet away and the weight falls a storey in one beat.
It catches just above the floor. Every kick shakes out another fold and
a double heartbeat climbs out of the catch. The next fall is on the other
side, and on the last one the reflection hangs on for half a beat longer."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Falling Out of Consciousness feat. Georgia Yates & Bev Lee Harling", "artist": "Etherwood", "bpm": 177.0, "seconds": 290}
SWATCHES = {"linen":"#9168ff", "dusk":"#4731ce", "ink":"#23218c", "breath":"#dfdcff",
            "pulse":"#ff3411", "warm":"#ff9b32"}
KNOBS = {"sag":Knob(1.,.25,1.55), "echo":Knob(1.,.4,1.6)}
PADS = {"slip":Pad("fire","warm"), "suspend":Pad("hold","linen")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    # Thin layers of the moving fabric intercept different rods of each post.
    crease = (abs(x[post])+abs(z[post])-1.84)*.67
    rail = np.flatnonzero(~cube.posts)
    along = np.where(abs(z)>abs(x), x,z)
    front = ~cube.posts & (z>.76)
    # Continuous distance from the centre of the roof down to the floor.
    paths = []
    for sign in (1,-1):
        i = np.flatnonzero((z>.77) & (sign*x>=0))
        d = np.where(cube.posts[i],2-y[i],np.where(y[i]>0,abs(x[i]),4-abs(x[i])))
        paths.append((i,d))
    return dict(hero=Hero("voice",275,555), high=Hero("voice",572,1060), score=Score(),
                post=post,y=y[post],x=np.sign(x[post]),z=np.sign(z[post]),crease=crease,
                rail=rail,u=along[rail],top=y[rail]>0,front=front[rail],depth=abs(z[rail])<abs(x[rail]),
                paths=paths,beat=0.,age=99.,foot=9.,start=0,slap=9.,low=0.,fall=0,
                breath=np.zeros(2), sag=.03, step=0., heart=9.,swing=0.,side=0)


def add(rgb,ids,col,a):
    j = np.flatnonzero(a>.012)
    if j.size:
        k, hot = ids[j], a[j].astype(np.float32,copy=False)
        for ch in range(3):
            rgb[k,ch] += col[ch]*hot


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",275,555),high=Hero("voice",572,1060),beat=0.,
                 age=99.,foot=9.,start=0,slap=9.,low=0.,fall=0,sag=.03,step=0.,heart=9.,swing=0.,side=0)
        v["breath"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    high = v["high"].hear(f.audio,e,f.dt,s.span)
    v["beat"] += b
    v["age"] += b
    v["foot"] = 0. if e.kick else v["foot"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["heart"] += b
    if s.drop or f.pad["slip"].pressed:
        turn = s.drops
        if s.drop and f.track and f.track.phrases:
            seq = f.track.phrases
            turn = max(turn,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                          for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.33*s.span))
        v.update(age=0.,start=e.beats,fall=turn,side=int(turn%2==0),foot=0.,slap=0.,heart=0.,sag=0.)
    t,a = v["beat"],v["age"]
    n = e.beats-v["start"]
    act,answer = (n//32+v["fall"])%4,n//8%2
    jump = max(0.,min(1.,(12-a)/3))
    phrase = f.track.phrase if f.track else None
    sleep = bool(phrase and phrase.kind in ("intro","bridge","outro") and not v["fall"])
    go = max(jump,s.drive*(.24 if sleep else 1.))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.2))
    low,heel,snap = v["low"],v["foot"],v["slap"]
    if e.kick and v["heart"]>.8:
        v["heart"] = 0.
    v["breath"] *= np.exp(-b/.83)
    for j,voice in enumerate((h,high)):
        if voice.note:
            v["breath"][j] = 1.
            v["step"] += .034+.036*voice.pitch
        v["breath"][j] = max(v["breath"][j],.65*voice.level)
    # In still air the middle sinks a little on every syllable. The cloth
    # comes up with the bass and folds over on the next group of eight.
    lifted = f.pad["suspend"].active
    want = 0. if lifted else min(1.,.07+v["step"]%1.16)
    v["sag"] += (want-v["sag"])*(1-np.exp(-b/2.7))
    v["swing"] += b*(.19+.46*go)*(.15 if lifted else 1.)
    sag = min(1.,v["sag"]*f.knob["sag"])
    i,x,y,z = v["post"],v["x"],v["y"],v["z"]
    face = z>0
    voice = np.where(x>0,v["breath"][0],v["breath"][1]).astype(np.float32)
    if act==0:
        sway = np.sin(v["swing"]+.91*x+.7*z)
    elif act==1:
        sway = x*np.sin(v["swing"]+.4*z)
    elif act==2:
        sway = np.cos(v["swing"]*1.5+1.6*z)
    else:
        sway = np.sin(v["swing"]+1.72*x*z)
    centre = (.69-1.19*sag)*(1-.76*go)+(.11+.38*go)*sway
    centre -= (.09+.15*go)*voice+.19*low
    centre += .34*np.exp(-heel/.45)*go
    gap = y-centre-v["crease"]*(1+low)
    edge = abs(gap)
    sheet = min(1.,max(0.,(a-1.)/1.7))*(1-.42*jump)
    scale = sheet*(.26+.74*face)
    hem = np.clip((.135+.085*go+.071*low-edge)*19,0,1)
    add(rgb,i,c["linen"],hem*scale*(.52+.33*voice+.13*go))
    add(rgb,i,c["breath"],(edge<.066)*voice*scale*.65)
    fold = abs(gap+(.47+.21*low)*(1 if answer else -1))
    add(rgb,i,c["dusk"],(fold<.104+.085*go)*face*scale*(.43+.39*low))
    # The kick sends the mattress up hard, with a reflected wave on the snare.
    kick = abs(y+.89-heel*2.36+.16*x*(1 if answer else -1))
    add(rgb,i,c["dusk"],(kick<.244)*go*(.39+.49*face))
    add(rgb,i,c["breath"],(abs(y-.91+snap*2.7)<.127)*face*go*.61)

    # The ceiling recedes, a corner at a time. Two inhalations touch
    # different parts of the front hem, then a crack travels out from centre.
    i,u,top,F,D = v["rail"],v["u"],v["top"],v["front"],v["depth"]
    voice = np.where(u>0,v["breath"][0],v["breath"][1]).astype(np.float32)
    distance = abs(u)
    corner = top & (distance>.81) & F
    add(rgb,i,c["ink"],corner*(sag<np.where(u>0,.38,.77))*.83*sheet)
    crest = abs(distance-(.2+.49*voice+.14*np.sin(.43*t)))
    add(rgb,i,c["linen"],top*F*(crest<.097+.051*voice)*(.42+.38*voice)*sheet)
    crack = abs(distance-1.86*snap)
    add(rgb,i,c["breath"],top*(crack<.19)*(.24+.41*F)*go)
    # At floor level the bass opens a deep, breathing pocket. On each
    # landing a second pulse comes close on the heels of the first.
    hollow = abs(distance-.72+.46*low)
    add(rgb,i,c["dusk"],~top*(hollow<.101+.135*low)*(.24+.51*go)*(.13+.87*F))
    add(rgb,i,c["linen"],~top*D*(abs(u-.82+1.97*heel)<.29)*go*.72)
    pulse = v["heart"]
    double = min(abs(pulse-.04),abs(pulse-.46))
    add(rgb,i,c["pulse"],~top*F*(distance<.17+.34*np.exp(-double/.15))*go*.86)
    build = max(0.,1-s.togo/8) if a>12 else 0.
    rgb *= s.light*(1-.78*build)*(.45 if a<1.08 else 1.)

    # The flinch splits each edge in two.
    if jump:
        pos = .18+.51*abs(np.sin(2.1*a))
        split = abs(distance-pos)
        add(rgb,i,c["linen"],(split<.113)*jump*(.27+.24*F))
        add(rgb,i,c["breath"],(split<.056)*jump*np.exp(-a/1.9)*.66)
        ripple = abs(abs(y)-pos)
        add(rgb,v["post"],(c["pulse"] if a>1 else c["breath"]),(ripple<.095)*jump*(.24+.18*face))
    # The weight. Gravity for one beat, a damped rebound and a long
    # afterimage of the plunge. Each voice can wake its own side again.
    for j,(ids,d) in enumerate(v["paths"]):
        delay = .5 if j!=v["side"] else 0.
        q = max(0.,a-delay)
        call = v["breath"][j]
        if a<12:
            if delay and v["fall"]<3 and a<1.15:
                continue
            pos = 1+1.7*q*q if q<1 else 2.70-.87*abs(np.sin((q-1)*3.4))*np.exp(-(q-1)/2.65)
            if q>1:
                pos -= .24*np.exp(-double/.18)
            weight = 1. if not delay or v["fall"]>=3 else .58
        elif go<.46 or build:
            pos = min(1.,.08+sag*.63+.18*np.sin(.29*t)+build)
            weight = 1. if j==v["fall"]%2 else .24*call
        else:
            pos = 2+.45*sag-.82*call
            weight = .45+.55*call
        trail = pos-d
        light = s.hero_light*weight*(1-.43*build)
        # The room goes dark immediately around the sleeper.
        if weight>.4:
            rgb[ids[abs(trail)<.27+.09*jump]] *= .09
        add(rgb,ids,c["pulse"],(trail>0)*np.clip(1-trail/((.34+.94*jump)*f.knob["echo"]),0,1)*light*.82)
        add(rgb,ids,c["warm"],(abs(trail)<.128+.077*call+.08*jump)*light)
    np.minimum(rgb,.94,out=rgb)
    rgb *= min(1.,.32+3.3*f.energy)
