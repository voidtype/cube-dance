"""Five fingers on a bar top. The knife waits above the gap it has picked.
On each stab it skips down the nearer post, strikes between two fingers and
springs back. Each kick makes all five flinch. The snare showers chips back
up the posts while the sub rattles the mahogany. At the drop the tip ricochets
from gap to gap, clips a knuckle and draws a cherry line all the way up.
The hand never moves away. On the second drop two knives play opposite gaps.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Fingers", "artist": "No Concept", "bpm": 174.0, "seconds": 224}
SWATCHES = {"peach": "#ff8048", "oak": "#b54212", "edge": "#56bce4",
            "ice": "#e0fcff", "cherry": "#fa0026"}
KNOBS = {"spread": Knob(1.,.79,1.08), "rebound": Knob(1.,.45,1.48)}
PADS = {"nick": Pad("fire","cherry"), "duel": Pad("toggle","ice")}
ORDER = (0,1,2,3,2,1,0,3,1,3,0,2)


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    hand = np.flatnonzero(cube.rails & (z>.78) & (y<0) & (abs(x)<abs(z)))
    rack = np.flatnonzero(cube.rails & (z>.78) & (y>0) & (abs(x)<abs(z)))
    board = np.flatnonzero(cube.rails & (y<0) & (z<.78))
    uprights = np.flatnonzero(cube.posts | cube.corners)
    return dict(score=Score(),hero=Hero("stab",310,1150), x=x,y=y,z=z,hand=hand,rack=rack,
                posts=uprights,board=board,wood=np.where(abs(x[board])>abs(z[board]),z[board],x[board]),
                front=(z[uprights]>0),h=(y[uprights]+1)*.5,side=np.sign(x[uprights]),
                lace=cube.diagonals[uprights],grain=cube.rng.random(len(uprights)).astype(np.float32),
                clock=0.,low=0.,kick=9.,snare=9.,cut=99.,age=9.,pace=1.,moves=0,
                gap=1,prev=0,begin=0,drop=0,knuckle=-1,flip=1,sting=0.,clipped=False)


def stroke(rgb,i,tone,level):
    lit = np.flatnonzero(level>.006)
    if lit.size:
        q = i[lit]
        power = level[lit]
        for j in range(3):
            rgb[q,j] += tone[j]*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",310,1150),low=0.,kick=9.,snare=9.,age=9.,cut=99.,
                 moves=0,begin=0,drop=0,sting=0.,clipped=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["cut"] += b
    v["age"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    if s.drop:
        v.update(drop=s.drops,begin=e.beats,clipped=False,moves=0,age=9.,cut=99.)
        if f.track and f.track.phrase:
            v["drop"] = max(1,sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                        for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.10))
    n = e.beats-v["begin"]
    act = n//32%4
    frenzy = min(1.,max(0.,(12-s.since)/3))
    go = max(s.drive,frenzy)
    pair = (v["drop"]>=2 and (frenzy or n//16%2) and go>.4) or f.pad["duel"].active
    if e.snap:
        v["flip"] *= -1
    # The broad midrange attacks pick a gap. Quicker drum answers fill
    # the rests once the players are up to speed.
    if s.drop or h.note or ((e.kick or e.snap) and go>.4 and v["age"]>(.22 if frenzy else .56)):
        v["prev"] = v["gap"]
        loc = ORDER[v["moves"]%len(ORDER)]
        if act==2:
            loc = (loc+2)%4
        v["gap"] = 3-loc if n//8%2 else loc
        v["moves"] += 1
        v["age"] = 0.
        v["pace"] = 1.12+.85*go+.64*frenzy+.12*(n//4%4)
        v["sting"] = 1. if h.note or s.drop else .7
    mistake = not v["clipped"] and 5<s.since<16 and (e.snap or h.note or e.kick)
    if f.pad["nick"].pressed or mistake or (go>.6 and n%32==31 and e.snap and v["cut"]>20):
        v.update(cut=0.,knuckle=-1 if v["gap"]<2 else 1,clipped=True)
    low,k,a,cut = v["low"],v["kick"],v["snare"],v["cut"]
    kick,snap = np.exp(-k/.4),np.exp(-a/.46)
    step = v["age"]*v["pace"]
    # The first instant is contact. Spring to the top and wait over
    # the next gap. The point skates across the bar on its way out.
    spring = min(1.,step*f.knob["rebound"])
    rise = 1-(1-spring)**2
    space = .306*f.knob["spread"]
    gap = space*(v["gap"]-1.5)
    hit = max(0.,1-step*1.95)
    slide = min(1.,3.1*step)
    tip = gap + (1-slide)*(v["prev"]-v["gap"])*space*.34
    tilt = np.sin(.27*v["clock"])*.048
    brace = .22+.78*min(1.,s.togo/8)
    # Thick fingers separated by four hard gaps. A pale half-moon at
    # each nail, and one finger flexing away from the approaching tip.
    i = v["hand"]
    x = v["x"][i]
    digit = np.clip(np.rint(x/space),-2,2)
    near = (abs(digit-v["gap"]+1.5)<.67)
    joint = abs(x-digit*space)
    width = space*(.318+.038*kick-.062*hit*near)
    finger = np.clip((width-joint)*96,0,1)
    nail = (joint<.053)&(v["z"][i]>.92)
    flinch = np.clip(1.3-abs(digit+2-9*k)*.88,0,1)
    stroke(rgb,i,c["peach"],finger*(.51+.23*go+.19*flinch+.18*kick))
    stroke(rgb,i,c["ice"],nail*(.18+.21*flinch+.22*low))
    # The bass rattles the table boards under the wrist, travelling
    # across the grain away from the point of impact.
    j = v["board"]
    wood = v["wood"]
    groove = wood*(1.8+.31*(act==1))+.41*low+.08*np.sin(v["clock"]*1.3)
    grain = abs(groove-np.rint(groove))
    stroke(rgb,j,c["oak"],(grain<.091+.15*low)*(.43+.53*go+.31*low))
    recoil = abs(wood-.78+2.65*k)
    stroke(rgb,j,c["peach"],(recoil<.29)*go*.64)
    # The knife and its return stroke. On the opposite side a fainter
    # reflection in the bar mirror moves the other way.
    p = v["posts"]
    y,side,front = v["h"],v["side"],v["front"]
    hand = 1 if gap>0 else -1
    edge = side==hand
    which = np.where(edge,1.,.79 if pair else 0.)
    length = .21+.08*go+.08*frenzy
    # The other player is still coming down when the first rebounds.
    blade = y-np.where(edge,rise,1-rise) if pair else y-rise
    weight = (.36+.21*go+.06*frenzy)*max(.38,1.-.32*step)
    stroke(rgb,p,c["edge"],(abs(blade)<length)*which*front*weight)
    stroke(rgb,p,c["ice"],(abs(blade)<.055)*which*front*weight*.65)
    echo = (abs(y+rise-1)<.15)&~front&~edge
    stroke(rgb,p,c["edge"],echo*go*.36)
    # Chips spring up on the snare. Cherry line over them, full height
    # for a bar, then dripping back into the same corner.
    flight = y-(2.26*a-1.04*a*a)+.28*v["grain"]
    splinter = (abs(flight)<.29)&(v["grain"]<.68)&(side==v["flip"])
    stroke(rgb,p,c["peach"],splinter*(.28+.36*go)*max(0.,min(1.,2.2-a)))
    if cut<14:
        line = min(1.1,3.8*cut,1.1-.10*max(0.,cut-4))
        wound = (side==v["knuckle"])&front&(y<line)
        stroke(rgb,p,c["cherry"],wound*(.75+.36*low))
        stroke(rgb,i,c["cherry"],(abs(x-.54*v["knuckle"])<.12)*finger*.76)
    # The kick strikes the heels of both hands. Short bright chips
    # hang in the bracing on the offbeats.
    heel = (y<.12+.26*kick)&front
    stroke(rgb,p,c["oak"],heel*(.5+.36*go+.45*kick))
    stroke(rgb,p,c["edge"],v["lace"]*front*min(.48,e.air)*max(0.,1-abs(f.audio.beat-.5)*4))
    if frenzy:
        spark = (y<.22+.72*rise)&(v["grain"]<.41)&front
        stroke(rgb,p,c["edge"],spark*frenzy*(.36+.19*snap))
    rgb *= brace*s.light
    # The grip is black with three bright rivets, the blade ice white.
    j = v["rack"]
    pos = v["x"][j]
    for sign in ((1,-1) if pair else (1,)):
        d = sign*(pos-sign*tip)-tilt*(1-go)
        grip = (abs(d)<.225)&(np.cos(d*47)>.22)
        stroke(rgb,j,c["peach"],grip*(.38+.29*rise)*s.hero_light)
        stroke(rgb,j,c["edge"],(abs(d)<.086)*(.45+.27*rise)*s.hero_light)
        strike = abs(x-sign*tip)
        strike_time = hit if sign==1 else max(0.,1-abs(step-.77)*3.4)
        stroke(rgb,i,c["ice"],(strike<.048)*strike_time*v["sting"]*1.02*s.hero_light)
    rgb *= min(1.,.20+3*f.energy)
