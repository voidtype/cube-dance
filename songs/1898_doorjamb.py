"""Way Down The Line. Three generations pencil their heights on the doorjamb.
The son copies the father's sloping blue marks, right down to the little
flick of light at the end. Boots stamp the sill and the pencil skips along
the lintel. Each chorus races back through the marks, then hands the pencil
across the door. The youngest leaves one straight gold stroke of his own."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Way Down The Line", "artist":"The Offspring", "bpm":170.48, "seconds":156}
SWATCHES = {"ink":"#123cff", "denim":"#0079ff", "chalk":"#b3ebff", "new":"#ffb237", "grain":"#3742a6"}
KNOBS = {"slant":Knob(1.,0.,1.7), "flame":Knob(1.,.35,1.7)}
PADS = {"grow":Pad("fire","chalk"), "straight":Pad("toggle","new")}


def setup(cube):
    x,y,z = cube.xyz.T
    i = np.flatnonzero(cube.posts)
    # Heights are in hands. Each of four rods is a little further up the
    # sloped pencil stroke. A separate, straight coordinate is kept for the son.
    hand = (y[i]+1.)*4.
    rod = (abs(x[i])-1.)/.3
    lane = rod+.32*(abs(z[i])>1.15)
    j = np.flatnonzero(cube.rails)
    side = (abs(x[j])>.999)
    along = np.where(side,z[j],x[j])
    corner = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("voice",365,1010),
                jamb=(i,hand,lane,x[i]>0,z[i]>0,rod>.5),
                wood=(j,along,side,y[j]>0,(z[j]>.99) & ~side,abs(y[j])>1.16,x[j]>0),
                blocks=(corner,cube.diagonals[corner],x[corner]>0,y[corner]>0),
                time=0.,passage=0,begin=0,age=99.,low=0.,kick=9.,tap=9.,foot=False,
                year=0,mark=0,prev=0,voice=9.,height=.6,written=np.zeros(8),flip=False)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",365,1010),passage=0,begin=0,age=99.,low=0.,kick=9.,tap=9.,
                 year=0,mark=0,prev=0,voice=9.,height=.6,flip=False)
        v["written"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    if s.drop:
        v.update(passage=s.drops,age=0.,begin=e.beats,mark=0,prev=7,year=0)
        if f.track and f.track.phrase:
            v["passage"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                               for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["written"][:] = 1.
    else:
        v["age"] += b
    t,age,gen = v["time"],v["age"],v["passage"]
    n = e.beats-v["begin"]
    flash = min(1.,max(0.,(10-age)/2))
    drive = max(flash,s.drive)
    free = (gen>=3) ^ f.pad["straight"].active
    if e.kick or s.drop:
        v["kick"],v["foot"] = 0.,not v["foot"]
    else:
        v["kick"] += b
    v["tap"] = 0. if e.snap else v["tap"]+b
    v["low"] += (e.rumble-v["low"])*(1.-np.exp(-b/.22))
    v["voice"] += b
    if h.note or f.pad["grow"].pressed:
        v["prev"] = v["mark"]
        v["year"] += 1
        v["mark"] = v["year"]%8
        v["voice"] = 0.
        v["height"] = .72+1.03*h.pitch
        if v["mark"] == 0:
            v["flip"] = not v["flip"]
            v["written"] *= .42
        v["written"][v["mark"]] = 1.
    k,tap,low = v["kick"],v["tap"],v["low"]
    voice = max(h.level,np.exp(-v["voice"]/.55))
    lead = v["flip"] ^ (gen==2)
    family = (c["ink"],c["denim"],c["chalk"])
    # The threshold. A heel hits the wood then rolls forward onto the toe.
    # The two impressions part as the bass grows. Upstairs the pencil flies
    # lengthways, ferrule first, trailing a line on alternate rods.
    j,u,side,top,front,outer,right = v["wood"]
    foot = 1. if v["foot"] else -1.
    heel = u*foot-.19-.46*low+.27*min(1.,k*2)
    if n//8%2:
        heel = abs(u)-.23-.42*low+.19*min(1.,k*2)
    sole = (abs(heel)<.30) & (abs(heel+.1)>.044)
    hit = max(0.,1.-k/1.27)
    strength = np.where(front,1.,np.where(side,.48,.18)).astype("f")
    wood = ((~top & sole)*strength*(.32+.66*hit)*(.45+.55*drive))[:,None]*c["denim"]
    toe = (~top & (abs(heel-.23)<.12) & (k<.86))
    wood += (toe*strength*drive)[:,None]*c["new"]
    pencil = u*(-1 if lead else 1)
    pencil = np.where(side,-u,pencil)
    d = 2.22*min(tap,1.25)-1.05-pencil
    shaft = top & (d>0) & (d<.94) & (front | (side & (right==lead)))
    wood += (shaft*strength*(.36+.6*drive))[:,None]*c["new"]
    wood += ((shaft & (d<.18))*strength)[:,None]*c["chalk"]
    # Tape rolled out from the parent's side. The long mark is every fourth.
    reach = (v["mark"]+1)/4
    ticks = (np.cos(25*pencil)>.31) | (np.cos(6.25*pencil)>.84)
    tape = top & ticks & (pencil+1<reach) & (front | (side & outer))
    wood += (tape*strength*(.36+.44*voice))[:,None]*c["ink"]
    if flash:
        spring = abs(pencil-1.+min(1.,age/3)*2.)<.48
        wood += (spring*(front | (side & (right==lead)))*strength*flash)[:,None]*c["chalk"]
        wood += ((side & ticks & outer)*flash*.75)[:,None]*c["denim"]
    rgb[j] += wood
    # In each verse the other jamb carries a rubbing, one mark behind.
    i,y,lane,right,near,outer = v["jamb"]
    own = right==lead
    slant = .39*f.knob["slant"]*lane
    ruler = y-slant+.15
    row = np.clip(np.floor(ruler).astype(int),0,7)
    off = ruler-row-.39
    tick = abs(off)<(.088+.102*low+.052*flash)
    shade = np.where(near,1.,.32).astype("f")
    pressure = np.where(own,1.,.64)
    visible = own | (drive>.42) | (gen>0)
    old = np.maximum(v["written"][row],(.32+.44*low)*(row<7))
    marks = tick & visible & (near | ((outer | bool(flash)) & (row%2==n//8%2)))
    picture = (marks*pressure*old*shade*(.6+.38*drive))[:,None]*family[gen%2]
    # The bass pushes a thick blue ruler up from the floor, then the kick
    # knocks a stop up it. A snare sends the shavings skittering back down.
    limit = 1.1+5.9*low
    body = (y<limit) & ~outer & near & (off>.01)
    picture += (body*shade*(.27+.52*drive))[:,None]*c["grain"]
    stop = abs(y-8.6*k)<.97
    picture += (stop*shade*(.28+.55*drive))[:,None]*c["denim"]
    chips = (abs(y-8.+9*tap)<1.18) & outer & (off<.16)
    picture += (chips*shade*drive*.68)[:,None]*c["chalk"]
    # One, two, then all the years together. In the second chorus the older
    # man's marks run down as the child's rise. The last pass takes three beats.
    if flash:
        rate = 2.72 if gen>=3 else 1.9
        line = (age*rate)%9
        way = np.where(own | (gen!=2),ruler,8.-ruler)
        ribbon = abs(way-line)<1.17
        picture += (ribbon*shade*flash*(near | outer))[:,None]*c["chalk"]
        picture += ((tick & near)*flash*.72)[:,None]*c["denim"]
    # At the newest pencil line a little crooked flame leans into the room.
    at = np.where(own,v["mark"],v["prev"])+.39
    flame = (ruler-at)/f.knob["flame"]
    size = v["height"]*(.54+.59*voice)+.18*np.sin(4*t+lane)
    lit = near & visible & (flame>-.13) & (flame<size)
    picture[lit] = family[1]*(.55+.4*voice)
    core = lit & (flame<.28+.18*voice)
    picture[core] = c["chalk"]*(.58+.5*voice)
    flare = lit & own & (outer | core)
    picture[flare] = c["new"]*(.72+.39*voice)
    picture[lit & ~own] *= .65
    if free and (age>2.75 or f.pad["straight"].active):
        # No slope and no flicker, even as the inherited marks pass it.
        child = near & ~right & (y<3.18)
        picture[child] = 0.
        picture[child & (y<.74)] = c["chalk"]
        picture[child & (y<2.86) & (outer | (y<1.48))] = c["new"]
    rgb[i] += picture
    a,cross,right,high = v["blocks"]
    chosen = (right==lead) ^ high
    rgb[a[chosen & ~cross]] += c["ink"]*(.25+.56*low)
    rgb[a[~chosen & cross]] += (c["new"] if free else c["denim"])*(.18+.57*e.crack+.22*flash)
    rgb *= min(1.,.14+3*f.energy)*s.light*(.15+.85*min(1.,max(0.,s.togo/8)))
