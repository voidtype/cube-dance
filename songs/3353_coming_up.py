"""DARE. Four asparagus spears push up through the soil, a purple bud nodding on
every syllable. The bass ratchets them higher. The clap snaps open their scales.
At the drop the four race for the roof and the winner bends it across the sky.
A knife skims along the ground, takes the crop, and one violet nose comes up again.
Second time a rival leans over the roof from the other end."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "DARE (feat. Shaun Ryder & Roses Gabor)", "artist": "Gorillaz/Shaun Ryder/Roses Gabor",
        "bpm": 120.14, "seconds": 244}
SWATCHES = {"soil": "#bd4615", "stalk": "#54e310", "pea": "#cdff59", "tip": "#bc16ff",
            "flower": "#ff8bef", "blade": "#cbfff3"}
KNOBS = {"growth": Knob(1., .45, 1.65), "bud size": Knob(1., .6, 1.55)}
PADS = {"harvest": Pad("fire","blade"), "fertiliser": Pad("hold","pea")}


def setup(cube):
    x,y,z = p = (cube.xyz/1.30).astype(np.float32).T
    axis = np.abs(p).argmin(axis=0)
    roots = (x>0).astype(int)+2*(z<0)
    bed = np.flatnonzero((y<0)&(axis!=1))
    roof = np.flatnonzero((y>0)&(axis!=1))
    # Split each corner through the diagonals so the bud sits OVER the soil.
    posts = []
    for j in range(4):
        i = np.flatnonzero((roots==j)&(axis==1))
        outer = (np.abs(x[i])+np.abs(z[i]))>1.86
        posts.append((i,(y[i]+1)*.5,outer,(x[i]>.92)|(x[i]<-.92)))
    return dict(score=Score(), hero=Hero("voice",330,1190), posts=posts, bed=bed, roof=roof,
                u=np.where(axis==0,x,z), x=x, z=z, front=z>.78,
                h=np.array([.23,.06,.0,.0]), goal=np.array([.23,.06,.0,.0]),
                nod=np.zeros(4), boost=np.zeros(4), race=99., cut=99., start=0, steps=0, tick=-1,
                kick=9., snap=9., clock=0., call=0, low=0., left=True, winner=0, last=0, age=9.)


def ink(rgb,i,mask,c):
    j = np.flatnonzero(mask>.018)
    rgb[i[j]] += mask[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",330,1190),start=0,race=99.,cut=99.,kick=9.,snap=9.,
                 tick=-1,age=9.,steps=0,call=0)
        v["h"][:] = v["goal"][:] = (.23,.06,0.,0.)
        v["nod"].fill(0.)
        v["boost"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["race"] += b
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(start=e.beats,race=0.,cut=99.,steps=0,winner=(s.drops-1)%2)
        v["h"][:] = v["goal"][:] = (.28,.18,.08,.14)
    n = e.beats-v["start"]
    swapped = n//8%2
    side = n//16%2
    act = (s.scene+s.drops)%4
    t = v["race"]
    racing = t<12.
    rush = max(0.,min(1.,(12.-t)/2.))
    go = max(s.drive,rush,float(f.pad["fertiliser"].held))
    low = min(1.,max(e.rumble,f.audio.bass))
    v["low"] += (low-v["low"])*(1-np.exp(-b/.14))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["clock"]%1
    tick = int(phase*4)
    v["nod"] *= np.exp(-b/.39)
    v["boost"] *= np.exp(-b/.57)
    if h.note:
        v["age"] = 0.
        v["call"] += 1
        v["last"] = (0,1,0,0,1,0,1,1)[v["call"]%8]^swapped
        v["nod"][v["last"]] = 1.
    # The bass can land between kicks. Each occupied subdivision feeds a
    # different root. In the chorus a laggard gets a double portion.
    if (tick!=v["tick"] and low>.26 and tick!=0) or e.kick:
        v["steps"] += 1
        j = (0,1,2,1,0,3,1,0)[v["steps"]%8] ^ side
        if racing and v["steps"]%3==0:
            j = int(v["goal"].argmin())
        v["boost"][j] = 1.
        amount = (.034+.088*low)*f.knob["growth"]*(1.+rush+.7*f.pad["fertiliser"].held)
        if racing:
            amount *= .54
        v["goal"][j] += amount
        if j<2:
            v["goal"][1-j] += .31*amount
    v["tick"] = tick
    if racing:
        # Bound, pause, overtake, lift. Swap the early leader on the last lurch.
        w = v["winner"]
        p = min(1.,.16*int(1.45*t))
        v["goal"][w] = min(.32+p,max(v["goal"][w],.16+p))
        v["goal"][1-w] = min(.85,max(v["goal"][1-w],.42+.36*p))
        v["goal"][2:] = np.clip(v["goal"][2:],.12+.41*p,.61)
    v["goal"][:] = np.minimum(v["goal"],1.04 if racing else .95)
    # A blade enters from the opposite end each harvest. Remove each
    # spear just as the blade gets there, then let its neighbour sprout.
    was = v["cut"]
    v["cut"] += b
    if f.pad["harvest"].pressed or (e.beat and ((n==12 and s.drops) or
           (not racing and v["cut"]>6 and (max(v["goal"])>.91 or n%16==15)))):
        v.update(cut=0.,left=not v["left"])
        was = -.1
    blade = v["cut"]
    for j in range(4):
        when = .15+.96*((j%2)^int(v["left"]))+.16*(j//2)
        if was<when<=blade:
            v["goal"][j] = (.11 if j<2 else .015)
            v["boost"][j] = 0.
    if s.togo<6:
        v["goal"][:] = np.minimum(v["goal"],.18+.12*max(0.,s.togo))
    v["h"] += (v["goal"]-v["h"])*(1-np.exp(-b/.105))
    k,a = v["kick"],v["snap"]
    bass = v["low"]
    # Kick breaks the soil into clods, then a root splits it to either side.
    i = v["bed"]
    u = v["u"][i]
    near = v["z"][i]>.72
    wave = np.abs(np.abs(u)-.86+1.36*k)
    clods = np.sin((9+3*side)*u+.44*np.sin(v["clock"])+swapped*np.pi)
    ink(rgb,i,(clods>.26)*(v["z"][i]>-.32)*(.36+.52*bass)*(.31+.69*go)*np.where(near,1.,.55),c["soil"])
    ink(rgb,i,(wave<.195)*(v["z"][i]>-.6)*go*max(0.,1.-k),c["pea"])
    if blade<1.7:
        gap = 1.62*blade-1.2-u*(1-2*v["left"])
        ink(rgb,i,(gap>0)*(gap<.64)*(1.-gap)*1.2,c["blade"])
    for j,(i,y,outer,lean) in enumerate(v["posts"]):
        if j>=2 and (go<.4 or (not racing and j%2!=swapped)):
            continue
        front = j<2
        power = 1. if front else .32+.38*go
        voice = max(v["nod"][j],h.level if j==v["last"] else 0.)
        top = v["h"][j]+.08*voice+.036*v["boost"][j]
        if top<.055:
            continue
        # Violet scales alternate along the two edges of a spear. On each
        # syllable the pointed bud cocks to one side and shows a pink tongue.
        gap = top-y+.07*voice*(lean==bool(v["call"]%2))
        size = (.116+.05*voice+.058*rush)*f.knob["bud size"]
        tooth = (gap*6.5+outer*.5+.21*side)
        tooth = np.abs(tooth-np.rint(tooth))
        snap = max(0.,1.-a*1.65)
        scales = tooth<.091+.137*snap
        stalk = (gap>size)&(y>.025)&(front | outer | (tooth<.16))
        bud = (gap>=0)&(gap<=size)
        sap = np.abs(y-1.62*k)<.115
        weight = (.42+.39*bass+.21*v["boost"][j])*power
        ink(rgb,i,stalk*(~scales)*weight,c["stalk"])
        ink(rgb,i,stalk*scales*(.44+.54*snap)*power,c["tip"])
        ink(rgb,i,stalk*sap*go*power*.72,c["pea"])
        ink(rgb,i,bud*power*(.72+.34*rush),c["tip"])
        ink(rgb,i,bud*(gap<.046+.061*voice)*power*(.58+.51*voice),c["flower"])
    # The front beam becomes a horizontal continuation of the winner.
    # Other claps fling little husks towards the middle from the top corners.
    i = v["roof"]
    u = v["u"][i]
    front = v["front"][i]
    direction = 1-2*v["winner"]
    length = np.clip((t-3.25)*.55,0,1)*rush
    radius = 1.-np.abs(u)
    q = radius if s.drops>=2 else .5+.5*u*direction
    if length:
        ink(rgb,i,(q<length)*front*(.67+.32*bass),c["stalk"])
        ink(rgb,i,(np.abs(q-length)<.15)*front,c["flower"])
    chaff = (np.abs(radius-1.3*a)<.16)&(v["z"][i]>-.36)
    ink(rgb,i,chaff*go*max(0.,1.-a)*np.where(front,1.,.59),c["flower"])
    hat = max(0.,1.-abs(phase-.5)*5)*min(1.,e.air*3.8)
    ink(rgb,i,(np.cos(u*(14+act*3))>.54)*(v["z"][i]>-.6)*hat*.68,c["pea"])
    rgb *= min(1.,.22+3*f.energy)*s.light*min(1.,.18+.103*max(0.,s.togo))
