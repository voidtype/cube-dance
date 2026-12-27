"""Live n Direk. A heavy plug sits in a black socket at the crowd's feet.
A cloth cord climbing out of it flexes under the sub. The offbeat catches a
bare place and a blue arc spits from it on every barking note. The drop tears
the sleeve open. Kick, snare and bass lash three different conductors across
the frame. On the return the far ends strike first and whip back to the plug."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Live n Direk", "artist": "Zero T;L-Side", "bpm": 174.0, "seconds": 245}
SWATCHES = {"cloth": "#ffcd88", "tar": "#7e2b0f", "copper": "#ff5312", "arc": "#008aff",
            "core": "#adfaff", "live": "#ff0925", "earth": "#03e973", "fuse": "#ffba02"}
KNOBS = {"twist": Knob(1.,.42,1.7), "lash": Knob(1.,.55,1.45)}
PADS = {"short": Pad("fire","arc"), "strip": Pad("hold","live")}


def cable(cube, path):
    # A continuous metre scale on a bent cord. Assign each join once.
    parts, lengths = [], []
    for j,(a,b) in enumerate(zip(path,path[1:])):
        i, t = cube.route(a,b)
        keep = ~cube.corners[i] | np.isin(i,cube.corner[a])
        if j == len(path)-2:
            keep |= np.isin(i,cube.corner[b])
        parts.append(i[keep])
        lengths.append(t[keep]+j)
    return np.concatenate(parts), np.concatenate(lengths).astype(np.float32)


def setup(cube):
    paths = [(1,3,7,6),(1,5,7,3),(3,7,5,4),(5,1,3,2),
             (1,0,2,3),(3,2,6,7),(5,4,0,1),(7,6,4,5)]
    i,u = cable(cube,(1,3,7,5,4))
    x,y,z = cube.xyz[i].T
    phase = np.where(u<1,np.arctan2(z-1.15,x+1.15),
                     np.where(u<2,np.arctan2(y-1.15,z-1.15),np.arctan2(x-1.15,z-1.15)))
    return dict(score=Score(), hero=Hero("lead",286,815), sub=Hero("bass",48,195),
                paths=[cable(cube,p) for p in paths], flex=(i,u,phase.astype(np.float32)),
                diag=cube.diagonals, plug=cube.corner[1], time=0., turn=0., k=9., a=9.,
                hit=9., spark=9., voice=0, low=.0, split=0., start=0, point=.6, count=0)


def put(rgb,i,c,power):
    j = np.flatnonzero(power>.018)
    if j.size:
        rgb[i[j]] += power[j,None].astype(np.float32)*c


def render(f, rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",286,815),sub=Hero("bass",48,195),k=9.,a=9.,
                 hit=9.,spark=9.,split=0.,start=0,voice=0,count=0,low=0.,time=0.,turn=0.)
    h,sub = v["hero"],v["sub"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    sub.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,split=1.,count=0)
    v["time"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["a"] = 0. if e.snap or s.drop else v["a"]+b
    v["hit"] = 0. if sub.note else v["hit"]+b
    v["spark"] += b
    if h.note or f.pad["short"].pressed or (h.on and abs(h.pitch-v["point"])>.23 and v["spark"]>.35):
        v.update(spark=0.,voice=v["voice"]+1,point=h.pitch)
    if e.snap:
        v["count"] += 1
    v["low"] += (.58*sub.level+.42*e.rumble-v["low"])*(1-np.exp(-b/.12))
    t,k,a,low = v["time"],v["k"],v["a"],v["low"]
    n = e.beats-v["start"]
    second = s.drops>=2
    burst = max(0.,min(1.,(11-s.since)/3))
    drive = max(s.drive,burst)
    aim = max(burst, min(1.,s.storm*1.55)*drive if s.drops else 0., float(f.pad["strip"].held))
    v["split"] += (aim-v["split"])*(1-np.exp(-b/.64))
    split = v["split"]
    v["turn"] += b*(.15+.55*drive+.64*low)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.52)*5)*min(1.,e.air*3.4)
    i,u,twist = v["flex"]
    # The woven sleeve pulls tight on the kick. Under load its loose end
    # starts to unpick from the top. Only a short collar survives a short.
    end = 1.10+.88*min(1.,t/24)+.65*drive+.46*low
    end *= 1-.89*split
    worn = .48+.21*np.sin(.41*t)+.11*low
    hole = abs(u-worn)
    braid = np.cos(24*f.knob["twist"]*(u+.065*e.thump)-v["turn"]*3.1+twist)
    weave = (u<end)*(u>.10)*(hole>.068)*(.46+.28*low)
    put(rgb,i,c["tar"],weave*(braid<-.37))
    put(rgb,i,c["cloth"],weave*(braid>.54)*(.64+.28*e.thump))
    put(rgb,i,c["copper"],(hole<.07+.06*hat)*(.43+.72*hat)*(1-split))
    # The socket stays dark in the middle.
    plug = v["plug"]
    rgb[plug] = 0
    rgb[plug[~v["diag"][plug]]] = c["copper"]*(.26+.4*low)

    # Live, fuse and earth. A tip travels further than the coloured
    # insulation. Different response curves keep the three hits legible.
    scale = f.knob["lash"]
    whip = (.5+.5*np.sin(t*2.1))
    kick = np.exp(-k/.72)
    crack = np.exp(-a/.64)
    rebound = np.exp(-v["hit"]/.44)
    strength = max(drive,split)
    scene = (s.scene+2*int(second))%4
    swap = n//8%2
    red = (0,1,3,2)[scene]
    gold = (2,3,0,1)[scene]
    green = (1,0,2,3)[scene]
    if swap:
        red,gold = gold,red
    # On alternate phrases one severed wire flicks round the depth rail.
    if n//16%2:
        green = (6,4,7,5)[scene]
    for ix,tone,reach,force,age in (
        (red,"live",.84*min(1.,k*5)*kick+.21*kick,kick,k),
        (gold,"fuse",.86*np.sin(min(1.,a)*np.pi)**2+.26*crack,crack,a),
        (green,"earth",.79*low+.28*rebound,rebound,v["hit"])):
        j,d = v["paths"][ix]
        base = .10+.26*split+.13*burst
        tip = min(2.86,base+scale*(.28*split*whip+1.73*reach+.72*burst))
        if second and split>.6:
            tip = 2.85-tip
        width = .21+.34*split+.27*burst+.28*force
        delta = (d-tip)*(-1 if second and split>.6 else 1)
        band = (delta<0) & (delta>-width)
        hot = np.clip((.095-abs(delta))*36,0,1)
        active = strength*(.19+.48*split+.39*force+.10*burst)
        if split<.28:
            tone = "copper" if tone=="live" else "tar" if tone=="earth" else "cloth"
            active *= .64
        # A clamp exposes only its outer square or its crossed contact.
        metal = (~f.cube.corners[j]) | (v["diag"][j] == (tone=="earth"))
        if tone=="fuse":
            # The yellow wire has two short black rings before its tip.
            band &= (abs(delta+.18)>.031) & (abs(delta+.31)>.031)
        put(rgb,j,c[tone],band*active*metal)
        put(rgb,j,c["copper"],hot*active*metal*.75)
        # At the cut the coloured strands part company down three sides.
        if burst:
            j,d = v["paths"][4+ix%4]
            run = (s.since*.81+ix*.86)%3 if not second else 3-(s.since*1.17+ix*.86)%3
            put(rgb,j,c[tone],(abs(d-run)<.27)*burst*.55)

    # As the braid breaks, an earth strap stays attached to the plug.
    if split>.1:
        j,d = v["paths"][1]
        wick = (d>.12) & (d<.22+.35*low+.22*hat)
        put(rgb,j,c["earth"],wick*split*(.42+.28*hat))
    # While the plug is still attached, sub bends the extension on the
    # floor. Snare cracks a travelling fault right over the ceiling.
    if split<.97:
        j,d = v["paths"][6]
        body = abs(d-(.54+1.45*low+.32*np.sin(t*.84)))
        put(rgb,j,c["tar"],(body<.37+.54*low)*(.76-.67*split)*(.41+.59*drive))
        put(rgb,j,c["copper"],(body<.14+.31*e.thump)*(.46+.46*low)*(1-split))
        j,d = v["paths"][5]
        put(rgb,j,c["arc"],(abs(d-min(2.9,a*3.2))<.36)*(1-split)*crack*1.8)
    dim = .16+.84*max(0.,min(1.,s.togo/8))
    rgb *= s.light*dim
    # A blue fork starts exactly on a note. Its reach depends on pitch.
    age = v["spark"]
    if age<1.25 or h.on:
        for m in range(2):
            j,d = v["paths"][v["voice"]%4+4*m if split>.4 else (0,4)[m]]
            origin = .22+.46*v["point"] if split>.4 else worn if not m else .02
            dist = d-origin-min(1.,age*2.3)*(.61+.79*v["point"])
            energy = max(np.exp(-age/.62),h.level*.7)*s.hero_light
            put(rgb,j,c["arc"],(abs(dist)<.16+.115*h.level)*energy*.78)
            put(rgb,j,c["core"],(abs(dist)<.063)*energy*.64)
    rgb *= min(1.,.23+f.energy*3.6)
