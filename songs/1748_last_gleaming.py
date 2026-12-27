"""A torn flag in the brief red light of shells. The bass billows the cloth,
each snare rips another strip from the fly and the tune catches on a gold
thread running from the finial to the tatters. On the drop the guns stop.
Blue dawn climbs behind it and you can see straight through the holes.
When daylight returns the wind has shifted and the flag flies from the right."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Twilight's Last Gleaming [VIP]", "artist": "High Contrast", "bpm": 173.0, "seconds": 294}
SWATCHES = {"glare": "#ff2403", "thread": "#ffb126", "ash": "#be1607",
            "dawn": "#00adff", "silk": "#c5f5ff"}
KNOBS = {"gale": Knob(1.,.25,1.9), "fray": Knob(1.,.3,1.6)}
PADS = {"tear": Pad("fire","ash"), "daybreak": Pad("hold","dawn")}


def setup(cube):
    g = Place(cube)
    # A bolt of cloth unfurled over the front rail, turning down the fly.
    # The strips have slightly different lengths and fray separately.
    maps = []
    for way in (1,-1):
        pole,roof,fly,floor = (2,10,0,1) if way==1 else (0,10,2,1)
        i = np.flatnonzero((g.edge==roof)|(g.edge==fly))
        u = np.where(g.edge[i]==roof,.96+g.x[i]*way,2.88-g.y[i]).astype(np.float32)
        p = np.flatnonzero(g.edge==pole)
        j = np.flatnonzero(g.edge==floor)
        maps.append((i,u,(g.lane[i]-.5).astype(np.float32),g.grain[i],p,g.y[p],
                     (abs(g.z[p])>.93),j,way*g.x[j]))
    a = np.flatnonzero(np.isin(g.edge,[3,7,9,11]))
    r = np.flatnonzero(np.isin(g.edge,[4,6]))
    return dict(score=Score(),hero=Hero("lead",303,1150),maps=maps,a=a,z=g.z[a],
                top=g.y[a]>0,side=np.sign(g.x[a]),grain=g.grain[a],r=r,y=g.y[r],
                clock=0.,wind=0.,night=1.,burst=9.,snap=9.,note=9.,pitch=.5,
                count=0,holes=np.zeros(7,np.float32),hit=0,run=0,sign=1,start=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(clock=0.,wind=0.,night=1.,burst=9.,snap=9.,note=9.,count=0,
                 hit=0,run=0,sign=1,start=0,hero=Hero("lead",303,1150))
        v["holes"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,night=0.,run=s.drops,burst=9.)
        if f.track and f.track.phrase:
            v["run"] = max(s.drops,sum(p.kind=="chorus" and
                (not k or f.track.phrases[k-1].kind!="chorus")
                for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.33*s.span))
        v["sign"] = -1 if v["run"]>=3 else 1
    n = e.beats-v["start"]
    v["clock"] += b
    t = v["clock"]
    opening = np.clip((12-s.since)/3,0,1)
    go = max(s.drive,opening)
    day = s.drops and (s.since<25 or (s.storm>.58 and s.calm<5))
    if f.track and f.track.phrase and s.since>8:
        day = f.track.phrase.kind=="chorus"
    v["night"] += (float(not day)-v["night"])*(1-np.exp(-b/3))
    dawn = max(1-v["night"],float(f.pad["daybreak"].held))
    v["note"] += b
    v["burst"] += b
    v["snap"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.16 and v["note"]>.32):
        v.update(note=0.,pitch=h.pitch,count=v["count"]+1)
    if e.kick and v["burst"]>.97:
        v["burst"] = 0.
    if e.snap or f.pad["tear"].pressed:
        v.update(snap=0.,hit=(v["hit"]+3)%7)
        v["holes"][v["hit"]] = 1.
    v["holes"] *= np.exp(-b/24)
    # The guns go quiet in daylight. The same low hit then bows the
    # entire flag upwards and sends a blue crest over the battlefield.
    kick = np.exp(-v["burst"]/.46)
    flare = min(1.,2*np.exp(-v["burst"]/.67))*(1-dawn)
    snap = np.exp(-v["snap"]/.52)
    note = max(h.level,np.exp(-v["note"]/.54))
    v["wind"] += b*f.knob["gale"]*(.58+1.7*go+.94*e.rumble+1.37*kick)
    w = v["wind"]
    light = s.light*(.15+.85*np.clip(s.togo/8,0,1))
    sign = v["sign"]
    i,u,lane,grain,p,y,outer,j,x = v["maps"][int(sign<0)]
    cloth = c["ash"]*(1-dawn)+c["dawn"]*dawn
    trim = c["thread"]*(1-dawn)+c["silk"]*dawn
    # The staff and the halyard, with a knot that runs up at every call.
    knot = -.78+1.68*min(1.,v["note"]*1.23)
    shaft = (outer & (y>-.92+.46*(1-dawn)))*(.15+.64*flare+.53*dawn)+(y>.74)*(.48+.4*note)
    cord = (~outer)*(abs(y-knot)<.12+.22*h.shine)
    rgb[p] += (shaft*light)[:,None]*cloth
    rgb[p] += ((cord+.63*(y>.78))*(.38+.65*note)*s.hero_light)[:,None]*trim
    # Folds travel at different speeds at the hoist and the free end.
    # A tear takes a bite out of the SAME cloth as the wind carries it.
    sag = .12+.19*e.rumble+.15*kick
    warp = u+sag*np.sin(3.7*u-w+lane)+.15*lane*np.sin(7*u-1.34*w)
    scale = 1.43 if n//16%2 else 1.08
    fold = warp*scale-.21*w+.15*lane
    stripe = abs(fold-np.rint(fold))
    hole = v["holes"][np.clip((u*1.86).astype(int),0,6)]
    rip = (.086+.137*hole)*f.knob["fray"]
    edge = 2.10+.57*go+.61*opening+.45*np.sin(w*.51)+.48*lane+.23*e.rumble
    spread = (u<edge+.29*grain)&(stripe>rip)&(stripe<.426)
    exposure = .12+.78*flare+.68*dawn+.17*opening
    rim = (stripe>.352)&spread
    rgb[i] += (spread*exposure*light)[:,None]*cloth
    rgb[i] += (rim*(.14+.45*flare+.43*dawn)*light)[:,None]*trim
    # Each note pulls a fresh gilded thread over the folds. The snare
    # sends a torn piece down the free edge.
    head = .19+1.68*v["pitch"]+min(1.8,v["note"]*1.72)
    if v["count"]%2:
        head = 3.65-head
    dist = abs(u-head)
    thread = np.clip((.275+.12*h.level-dist)*12,0,1)*(.37+.8*note)
    rag = (abs(u-2.05-1.45*v["snap"]+.31*lane)<.36)*(grain>.18)*min(1.,snap*4)
    rgb[i] += ((thread+rag*.91)*s.hero_light)[:,None]*trim
    # Fire from below, with a different origin each phrase.
    src = -.58 if n//8%2 else .41
    g = abs(x-src)
    wave = abs(g-1.79*v["burst"])
    low = (wave<.19+.135*go)*min(1.,kick*3)+(g<.09+.33*e.rumble)*(.25+.43*go)
    rgb[j] += (low*light)[:,None]*(c["glare"]*(1-dawn)+c["dawn"]*dawn)
    # Dawn is first seen as a blade of cold light behind the flag.
    # The second sunrise opens outwards in two directions.
    r,y = v["r"],v["y"]
    rise = min(1.,s.since/4)
    alt = sign<0
    line = (-.94+1.68*rise if not alt else .78*rise)+.17*np.sin(.64*t)
    gap = abs((abs(y) if alt else y)-line)
    horizon = (gap<.067+.16*opening+.077*e.rumble)*dawn
    smoke = (y<-.81+.49*e.rumble)*flare
    rgb[r] += (horizon*light*.72)[:,None]*c["dawn"]+(smoke*light*.65)[:,None]*c["glare"]
    # Shreds sail backwards from the fly. A full broadside low on
    # the depth rails shrinks to floating patches of blue after dawn.
    a,z = v["a"],v["z"]
    torn = abs(z-1+v["snap"]*2.1+.25*v["grain"])
    tail = (torn<.25+.19*go)*(v["side"]==sign)*v["top"]
    bank = abs(z+.52-.44*np.sin(t*.64+v["side"]))<.135+.26*e.rumble+.22*opening
    glow = bank*(~v["top"])*(.29+.67*flare+.46*dawn)
    rgb[a] += (glow*light)[:,None]*cloth+(tail*light*.86)[:,None]*trim
    rgb *= min(1.,.24+f.energy*3.3)
