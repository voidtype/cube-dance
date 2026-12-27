"""Two MCs, two enormous jumpers, one mic. Each syllable stamps a block
of jacquard into the talking sleeve. The other cuff answers the snare.
Over the hook they throw the mic across the top, trailing its cable.
The return goes underarm, then both hands catch it at the same time."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Cosby Sweater", "artist": "Hilltop Hoods", "bpm": 125.26, "seconds": 217}
SWATCHES = {"grape": "#8500ff", "aqua": "#00ccdc", "saffron": "#ffb500",
            "chrome": "#e2eeff", "cord": "#5924e0"}
KNOBS = {"blocks": Knob(1., .65, 1.62), "throw": Knob(1., .6, 1.75)}
PADS = {"pass": Pad("fire","chrome"), "duet": Pad("hold","aqua")}
# Gaps are holes in the knit. Pattern follows the changing metre of the delivery.
KNIT = np.array([[1,1,0,2,3,0,1,0,3,2,2,0], [3,0,1,2,2,0,3,3,0,1,2,0],
                 [2,3,0,3,2,0,1,1,0,1,1,0], [3,1,0,3,1,0,2,0,2,2,3,0]])


def setup(cube):
    x,y,z = (cube.xyz/1.23).astype('f').T
    # Two paths for the throw. Each includes a different horizontal rail.
    paths = []
    for sign in (1,-1):
        i = np.flatnonzero((z>.8) & (cube.posts | (sign*y>0)))
        u = np.where(cube.posts[i],3+np.sign(x[i])*(2-sign*y[i]),3+x[i])
        paths.append((i,u))
    p = np.flatnonzero(cube.posts)
    hem = np.flatnonzero((y<0)&~cube.posts)
    return dict(score=Score(), hero=Hero("voice",350,890), paths=paths, p=p, hem=hem,
                up=1+y[p], right=(x[p]>0).astype(int), face=z[p]>0,
                rib=(abs(x[p])+abs(z[p])>1.98).astype('f'), x=x,y=y,z=z,
                ends=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                flat=np.where(abs(x[hem])>abs(z[hem]),z[hem],x[hem]),
                wrist=np.array([1.45,.86]), hits=np.zeros(2), stamps=[0,0],
                kick=9., snap=9., voice=9., air=9., pitch=.45, who=0, start=0,
                act=0, low=0., boot=1, under=False, release=1., loop=0., beat=0.)


def add(rgb,i,tone,a):
    good = np.flatnonzero(a>.01)
    if good.size:
        rgb[i[good]] += tone*a[good,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",350,890), kick=9., snap=9., voice=9., air=9.,
                 who=0, start=0, act=0, low=0., under=False, stamps=[0,0], loop=0., beat=0.)
        v["hits"][:] = 0
        v["wrist"][:] = 1.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            v["act"] = max(s.drops,sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                                       for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.25*s.span))
        v["start"] = e.beats
    n,act = e.beats-v["start"],v["act"]
    hook = bool(act and s.storm>.55)
    accent = np.clip(10-s.since,0,1)
    drive = max(s.drive, accent)
    v["loop"] += dt
    v["beat"] = 0. if e.beat else v["beat"]+dt
    v["kick"] += dt
    v["snap"] += dt
    v["voice"] += dt
    v["air"] += dt*f.knob["throw"]
    v["hits"] *= np.exp(-dt/.39)
    if e.kick or s.drop:
        v["kick"], v["boot"] = 0., -v["boot"]
    if e.snap:
        v["snap"] = 0.
        v["hits"][1-v["who"]] = 1.
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.12))
    k,a,low = v["kick"],v["snap"],v["low"]
    # A whole verse traded in eights, fours in the hook, then quick doubles.
    length = (2 if n//8%2 else 4) if hook else (8 if n//16%2 else 16)
    if s.drop or f.pad["pass"].pressed or (e.beat and n%length==0 and v["air"]>1.6 and drive>.27):
        v["under"] = (act==2 or (act>=3 and n//4%2==1)) if hook else s.scene%2==1
        v["release"] = v["wrist"][v["who"]]
        v["who"] = 1-v["who"]
        v["air"] = 0.
    who,air = v["who"],v["air"]
    if h.note or (h.on and v["voice"]>.30 and abs(h.pitch-v["pitch"])>.14):
        v.update(voice=0.,pitch=h.pitch)
        v["hits"][who] = 1.
        v["stamps"][who] += 1
    if e.snap:
        v["stamps"][1-who] += 2
    duet = f.pad["duet"].held or (hook and (act==3 or n//8%2==1))
    for j in range(2):
        talk = who==j or duet
        aim = (.88+.56*v["pitch"]+.46*v["hits"][j] if talk else
               .54+.32*low+.83*v["hits"][j])
        if air<1.24:
            aim = .65 if v["under"] else 1.76
        aim += .12*np.sin(2.9*v["loop"]+j*2)
        v["wrist"][j] += (aim-v["wrist"][j])*(1-np.exp(-dt/.115))
    # Saffron and grape shoes scuff a path on the kick. The bass opens
    # a toothed gap between them, with a separate row on the side rails.
    i,d = v["hem"],v["flat"]
    near = v["z"][i]>.65
    along = (v["z"][i]>-.6) & (np.sign(v["x"][i])==v["boot"])
    spread = abs(d)-(.18+.55*low)
    teeth = np.cos(17*d+.8*v["boot"])>-.25
    add(rgb,i,c["grape"],(abs(spread)<.34)*teeth*(near|along)*(.39+.57*drive))
    if k<1:
        sole = abs(d-v["boot"]*(.77-1.29*k))
        shoe = (sole<.42)&near
        rgb[i[shoe]] *= .06
        add(rgb,i,c["saffron"],shoe*(1-k**2))
        add(rgb,i,c["aqua"],(abs(abs(d)-.86*k)<.22)*(along & ~near)*drive)
    # Jacquard blocks move with the wrists. The outside row is offset by
    # one stitch. A new word turns the next block on the active sleeve.
    i,j = v["p"],v["right"]
    height = v["wrist"][j]
    gap = height-v["up"]
    loc = (gap+.08*v["rib"])*5.1/f.knob["blocks"]
    stitch = np.floor(loc).astype(int)
    pattern = (act+s.scene+j+n//16)%4
    thread = KNIT[pattern,(stitch+np.asarray(v["stamps"])[j])%12]
    arm = (gap>.17)&(gap<1.37+.35*low)&(loc-stitch<.84)
    lit = np.where(v["face"],1.,.32*((drive>.64)&(j!=who)))
    amp = (.38+.46*drive+.17*(j==who))*lit
    for num,tone in enumerate(("saffron","grape","aqua"),1):
        add(rgb,i,c[tone],(thread==num)*arm*amp)
    cuff = (abs(gap)<.157)
    add(rgb,i,c["aqua"],cuff*lit*(.48+.49*v["hits"][j]))
    add(rgb,i,c["saffron"],(abs(gap-.21)<.055)*lit*(.52+.41*drive))
    # The backhand comes down hard from the shoulder on a snare.
    if a<.86:
        cut = abs(v["up"]-1.9+2.18*a)<.29
        add(rgb,i,c["grape"],cut*lit*((j!=who)|duet)*(.95-a))
    i = v["ends"]
    top = v["y"][i]>0
    chosen = (v["x"][i]>0)==bool(who)
    add(rgb,i,c["saffron"],(chosen==top)*v["diag"][i]*(.23+.58*low)*drive)
    if hook:
        add(rgb,i,c["aqua"],(~v["diag"][i])*(chosen!=top)*(.42+.34*accent))
    rgb *= s.light*(.21+.79*np.clip(s.togo/8,0,1))
    # The mic has a solid silver grille, black collar and a purple lead.
    # Its cable lags on the way up and gets yanked off the rail on the catch.
    under = v["under"]
    i,u = v["paths"][int(under)]
    if not who:
        u = 6-u
    start = 2-v["release"] if under else v["release"]
    end = 4+v["wrist"][who] if under else 6-v["wrist"][who]
    progress = min(1.,air/1.45)
    pos = start+(end-start)*(.72*progress+.28*(.5-.5*np.cos(np.pi*progress)))
    behind = pos-u
    breath = max(h.level,np.exp(-v["voice"]/.37))
    bright = s.hero_light
    trail = .81+1.75*np.sin(np.pi*progress)+.43*low
    add(rgb,i,c["cord"],(behind>.36)*(behind<trail)*bright*.78)
    add(rgb,i,c["aqua"],(abs(behind-.3)<.074)*bright)
    # Carve a black collar around the grille even in the thick of a catch.
    rgb[i[abs(behind)<.28+.053*breath]] *= .055
    head = abs(behind)<.12+.074*breath
    rgb[i[head]] = c["chrome"]*(.61+.34*breath)*bright
    if duet or accent:
        add(rgb,i,c["saffron"],(abs(6-pos-u)<.29)*bright*(.51+.32*breath))
    if accent:
        # Calls bounce back along the opposite rail between throws.
        i,u = v["paths"][int(not under)]
        echo = abs(abs(u-3)-1.74*min(1.,v["beat"]))
        add(rgb,i,c["grape"],(echo<.37)*accent*.8)
    # The two halves of the neckline trade three chunky diamonds on
    # each line. Give the passing mic the whole width of the rail.
    if under or air>1.45:
        i,u = v["paths"][0]
        dist = abs(u-3)
        cell = np.floor(4*dist).astype(int)
        teeth = (dist<.83)&(abs(dist*4-cell-.5)<.33)
        call = ((u>3)==bool(who))
        mark = (v["stamps"][who]+cell)%3
        for q,tone in enumerate(("grape","aqua","saffron")):
            add(rgb,i,c[tone],(mark==q)*teeth*(call | hook)*(.27+.53*breath)*bright)
    rgb *= min(1.,.21+3*f.energy)
    np.minimum(rgb,.85,out=rgb)
