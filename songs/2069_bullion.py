"""Shadow Child floods the vault to knee height. Pale shins wade in
bottle glass, leaving V wakes. The riff turns a silver leaf, now with a
gold shadow. A bar slips off the lintel in the build. It hits on the drop,
throws water up all four posts and keeps ringing long after it sinks.
A second bar comes from the other side, then two fall and their rings cross."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Knee Deep in Louise - Shadow Child Remix",
        "artist":"Hot Since 82/Shadow Child", "bpm":124.0, "seconds":337}
SWATCHES = {"glass":"#008752","jade":"#00f79c","gold":"#ffae0b",
            "shin":"#a3ffd1","silver":"#f5fff6"}
KNOBS = {"stride":Knob(1,.4,1.45), "splash":Knob(1,.42,1.35)}
PADS = {"drop bar":Pad("fire","gold"), "walk back":Pad("toggle","jade")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    low = np.flatnonzero((y<0)&~cube.posts)
    p = np.flatnonzero(cube.posts)
    roof = np.flatnonzero((y>0)&~cube.posts)
    # Distances to each entry point. A reflected wave returns from
    # the far wall as though the ingot had hit behind the vault.
    X,Z = x[low],z[low]
    d = (1-Z)*.5
    pools = []
    for hand in (-1,1):
        pools.append((np.hypot(X-.78*hand,Z-.91),np.hypot(X-.78*hand,Z+2.91)))
    front = Z>.72
    high = y[low]>-.89
    a = np.where(front,X,2*np.sign(X)*d)
    return dict(a=a,reflect=(2*high.astype(np.float32)-1),phase=6*d+2*X,
                slots=[(5+act)*a+high.astype(np.float32)*1.8 for act in range(4)],
                weight=np.clip(1.04-.64*d,0,1),shards=19*a+3*high.astype(np.float32),
                score=Score(),hero=Hero("lead",315,920),low=low,p=p,roof=roof,
                x=X,z=Z,depth=d,high=high,front=front,diag=cube.diagonals[low],
                y=y[p],right=x[p]>0,near=z[p]>0,
                spray=cube.rng.random(len(p)).astype(np.float32),
                grain=cube.rng.random(len(low)).astype(np.float32),pools=pools,
                tx=x[roof],tz=z[roof],clock=0.,spin=0.,step=9.,clap=9.,leaf=9.,
                foot=-1,flip=1,hit=99.,chapter=0,lowpass=0.,start=0,pitch=.47,
                old=.0,at=.0,slot=-1,slide=0.,aim=0.,ankle=0)


def paint(rgb,i,tone,w):
    j = np.flatnonzero(w>.01)
    if j.size:
        loc = i[j]
        gain = w[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[loc,channel] += tone[channel]*gain


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,920),clock=0.,spin=0.,step=9.,clap=9.,
                 leaf=9.,foot=-1,flip=1,hit=99.,chapter=0,lowpass=0.,start=0,
                 pitch=.47,old=0.,at=0.,slot=-1,slide=0.,aim=0.,ankle=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    if s.drop:
        v.update(start=e.beats,chapter=s.drops)
        if f.track and f.track.phrase:
            v["chapter"] = max(s.drops,sum(q.kind=="chorus" and
                (not a or f.track.phrases[a-1].kind!="chorus")
                for a,q in enumerate(f.track.phrases) if q.time<=(f.track.elapsed or 0)+.3*s.span))
    if s.drop or f.pad["drop bar"].pressed:
        v.update(hit=0.,ankle=(v["chapter"]+1)%2)
    else:
        v["hit"] += b
    n = e.beats-v["start"]
    ch = v["chapter"]
    act = (n//32+ch)%4
    cross = n//8%2
    way = -1 if bool(n//16%2)^f.pad["walk back"].active else 1
    age = v["hit"]
    surge = max(0.,min(1.,(12-age)/4))
    go = max(s.drive,surge)
    if e.kick or s.drop:
        v.update(step=0.,foot=-v["foot"])
    else:
        v["step"] += b
    if e.snap:
        v.update(clap=0.,flip=-v["flip"])
    else:
        v["clap"] += b
    v["leaf"] += b
    if h.note or (h.on and v["leaf"]>.25 and abs(h.pitch-v["pitch"])>.17):
        v.update(leaf=0.,pitch=h.pitch,old=v["at"],at=(h.pitch-.5)*1.38)
    k,j,t = v["step"],v["clap"],v["clock"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    slot = int(phase*4)
    if slot!=v["slot"]:
        v["slot"] = slot
        if slot and e.rumble>.18:
            v["aim"] += way*(.21+.54*e.rumble)*go
    v["slide"] += (v["aim"]-v["slide"])*(1-np.exp(-b/.093))
    v["lowpass"] += (e.rumble-v["lowpass"])*(1-np.exp(-b/.16))
    bass,slip = v["lowpass"],v["slide"]
    v["spin"] += b*way*(.28+.32*go+.72*bass)
    turn = v["spin"]
    power = .57+.26*go+.29*surge
    i,x,z,d = v["low"],v["x"],v["z"],v["depth"]
    near,grain = v["front"],v["grain"]
    side = v["foot"]*way
    # Dense green water in the two glass channels. The bass nudges
    # alternate channels by different amounts between drum strokes.
    a = v["a"]
    waves = v["slots"][act]+slip+.78*np.sin(v["phase"]-turn)
    glass = np.sin(waves)<(-.23+.38*bass)
    if not ch and n<32:
        glass &= (z>-.32)
    depth = v["weight"]
    paint(rgb,i,c["glass"],glass*depth*power)
    walk = np.sin(np.pi*min(1.,k))
    toe = side*(.78-.42*walk**2*f.knob["stride"])
    # Each heel makes a V. Follow the two arms around the corner
    # then pinch them together on the next bass note.
    lag = abs(x-toe)-(.47+1.55*bass)*d
    if cross:
        lag = abs(abs(x)-abs(toe))-(.62+1.21*bass)*d
    curl = .12+.73*min(1.,k*1.3)
    wake = abs(abs(lag)-curl)
    ridge = np.clip((.145+.082*go-wake)*15,0,1)
    paint(rgb,i,c["jade"],ridge*power*depth*(.44+.47*e.thump))
    # Claps fracture a reflection into bars. Hats leave a row of
    # tiny bubbles on the far side of the break.
    cut = abs(a*v["flip"]-.95+min(2.2,j*2.9))
    pieces = np.cos(v["shards"]+slip)>-.25
    paint(rgb,i,c["shin"],(cut<.46)*pieces*near*max(0.,1-j)*go)
    hat = max(0.,1-abs(phase-.52)*5)*min(1.,3*e.air)
    paint(rgb,i,c["silver"],(grain>.76)*~glass*hat*depth)
    # In the still pools a reflection remains under each shin.
    foot = np.minimum(abs(x-toe),abs(x+side*.81))
    paint(rgb,i,c["shin"],(foot<.12+.13*e.thump)*near*(.36+.32*go)*(~v["diag"]))

    p,y = v["p"],v["y"]
    right,front = v["right"],v["near"]
    planted = (right==(side>0)) | (age<2)
    heel = -.78+.44*walk*go*~planted*f.knob["stride"]
    bend = .11+.18*go+.16*e.thump
    knee = -.5+bend*planted+.19*walk*~planted
    shin = front & (y>heel) & (y<knee)
    paint(rgb,p,c["shin"],shin*(.36+.42*planted)*power)
    paint(rgb,p,c["glass"],(y<-.50)*(.47+.41*bass))
    paint(rgb,p,c["jade"],(abs(y+.5)<.057+.036*bass)*(.67+.29*go))
    fracture = abs(y+.5-.97*min(1.,j*1.56))
    paint(rgb,p,c["jade"],(fracture<.14)*max(0.,1-j)*front*go)
    rgb *= s.light*(.24+.76*min(1.,s.togo/8))*(1-.20*h.shine)

    # A single bar slides off the lintel into the left pool, the
    # answer into the right. Later the bars fall together.
    r,tx,tz = v["roof"],v["tx"],v["tz"]
    if 0<s.togo<9:
        hand = 1 if ch%2 else -1
        lip = abs((abs(tx) if ch>=2 else tx*hand)-min(.91,.13*(9-s.togo)))
        paint(rgb,r,c["gold"],(tz>.73)*(lip<.23)*min(1.,9-s.togo,s.togo*1.4))
        if s.togo<1:
            gap = y-(.96-1.46*(1-s.togo)**2)
            paint(rgb,p,c["gold"],(abs(gap)<.21)*front*((right==(hand>0)) | (ch>=2)))
    if age<16:
        twin = ch>=3
        main = (right==bool(v["ankle"])) | twin
        if age<3.2:
            # Broad sheets pull apart into droplets on the way down.
            arc = np.clip((age-.16*~main-.19*~front)/2.7,0,1)
            jet = 4*arc*(1-arc)*f.knob["splash"]
            top = -.5+jet*(1.18+.25*main+.27*v["spray"])
            spout = (y<top+.13)&(y>top-.74+.27*arc)&(y>-.57)
            paint(rgb,p,c["jade"],spout*(.91-.52*arc))
            cap = spout & (abs(y-top)<.18)
            rgb[p[cap]] *= .19
            paint(rgb,p,c["gold"],cap*(1.1-.29*arc))
            paint(rgb,p,c["silver"],(abs(y-top)<.04)*(1-arc))
            paint(rgb,r,c["gold"],(tz>.05)*(abs(tx)>.75)*max(0.,1-abs(age-1.32)*2))
        for which,(radius,echo) in enumerate(v["pools"]):
            if which!=v["ankle"] and not twin:
                continue
            drift = age*(.76 if ch!=2 else 1.1)
            rings = abs((radius-drift+.65)%1.30-.65)
            lit = (rings<.235)&(radius<drift+.47)
            amp = max(0.,1-age/16)**.66
            rgb[i[lit]] *= 1-.91*amp
            paint(rgb,i,c["gold"],lit*amp*depth*1.18)
            paint(rgb,i,c["jade"],(abs((echo-drift+.65)%1.30-.65)<.16)*(echo<drift)*amp)
        if age<1.35:
            # The ingot can be seen below the knees for one beat.
            at = abs(x) if twin else x*(1 if v["ankle"] else -1)
            bar = (abs(at-.72+.28*age)<.35)&near
            rgb[i[bar]] *= .06
            paint(rgb,i,c["gold"],bar*min(1.,(1.35-age)*3))
        elif age<8:
            paint(rgb,i,c["gold"],near*(abs(x)<.37+.15*bass)*v["high"]*surge*.52)
    # Original silver leaf. The gold image is always one note late,
    # breaking into two at the turnaround every other eight beats.
    note = v["leaf"]
    shine = max(h.level,np.exp(-note/.46))
    move = min(1.,note/2)
    here = v["at"]*(1-move)+.65*np.sin(.62*t)*move
    blade = abs(x-here+.097*np.cos(6*note)*v["reflect"])
    ghost = abs(x-v["old"]+.23*np.sin(3*note)*cross*v["reflect"])
    shadow = near & (ghost<.108)
    rgb[i[shadow]] *= 1-.78*shine
    paint(rgb,i,c["gold"],shadow*shine*.88*s.hero_light)
    white = near & (blade<.082+.106*shine)
    rgb[i[near & (blade<.18+.13*shine)]] *= .075
    paint(rgb,i,c["silver"],white*(.45+.66*shine)*s.hero_light)
    rgb *= min(1.,.19+3.45*f.energy)
