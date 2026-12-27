"""The sin-eater's supper, in bits. Grey wafers with little cyan faults
line the chest of a black slab. Every bass attack takes one away. The
same fault sticks to the mouth, which bites shut on kicks. The snare
breaks its teeth. At the first drop the meal comes back up in two columns
of broken pixels that stick to the roof. The second splits each column
into up and down streams and pours the print back into the plate."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Digital Diet", "artist": "Phace", "bpm": 172.0, "seconds": 269}
SWATCHES = {"meal": "#b1a8a7", "fault": "#00faff", "oxide": "#006c83", "tooth": "#c3ffff"}
KNOBS = {"bite": Knob(1,.25,1.55), "bits": Knob(1,.45,1.85)}
PADS = {"gulp": Pad("fire","meal"), "purge": Pad("fire","fault")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    # The face of each truss is a separate bit plane. A missing bit makes
    # a square hole through the wafer, even on the oblique struts.
    rail = np.abs(x)<np.abs(z)
    u = np.where(rail,x,z)
    high = np.flatnonzero(cube.rails & (y>0))
    low = np.flatnonzero(cube.rails & (y<0))
    lip = np.flatnonzero(cube.posts)
    joint = np.flatnonzero(cube.corners)
    line = (abs(x[lip])>abs(z[lip])).astype(np.float32)
    grain = cube.rng.integers(0,256,(32,16))
    return dict(score=Score(),hero=Hero("bass",95,315),x=x,y=y,z=z,u=u,high=high,low=low,
                lip=lip,joint=joint,rail=rail,front=(z>.7),line=line,diag=cube.diagonals,grain=grain,
                ate=0,mark=np.zeros(12,np.float32),kick=9.,smash=9.,gulp=9.,purge=99.,
                start=0,verse=0,roll=0.,lowpass=0.,side=0,step=0,rate=0.,code=0)


def put(rgb,i,col,amount):
    j = np.flatnonzero(amount>.018)
    power = amount[j].astype(np.float32)
    dest = i[j]
    for ch in range(3):
        rgb[dest,ch] += power*col[ch]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("bass",95,315),kick=9.,smash=9.,gulp=9.,purge=99.,
                 start=0,ate=0,verse=0,roll=0.,step=0,lowpass=0.,rate=0.)
        w["mark"][:] = 0
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        w.update(start=e.beats,verse=s.drops,ate=0,roll=0.)
        if f.track and f.track.phrase:
            w["verse"] = 1+int(any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-24*s.span
                                   for p in f.track.phrases))
    n = e.beats-w["start"]
    flip = (n//8)%2
    fold = (n//16)%2
    scene = (s.scene+2*(w["verse"]>1))%4
    w["purge"] = 0. if s.drop or f.pad["purge"].pressed else w["purge"]+b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["smash"] = 0. if e.snap else w["smash"]+b
    if e.snap:
        w["side"] ^= 1
    v = w["purge"]
    burst = np.clip((10-v)*.5,0.,1.)
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro","up","break","breakdown"))
    go = max(s.drive*(.33 if quiet else 1.),burst)
    w["lowpass"] += (h.level-w["lowpass"])*(1-np.exp(-b/.2))
    bass = w["lowpass"]
    w["gulp"] += b
    w["mark"] *= np.exp(-b/5)
    if h.note or f.pad["gulp"].pressed or (h.on and w["gulp"]>.55 and abs(h.pitch-w["rate"])>.16):
        w["ate"] = (w["ate"]+1)%12
        w["code"] = int(7*h.pitch)
        w["rate"] = h.pitch
        w["gulp"] = 0.
        w["mark"][w["ate"]] = 1.
        w["step"] += 1+int(h.pitch>.42)
    w["roll"] += b*(.35+go*(1.3+2.4*bass)+burst*4)
    roll = w["roll"]
    hit = np.exp(-w["kick"]/.32)
    spit = w["smash"]
    snap = max(0.,1-spit*1.35)
    eat = np.exp(-w["gulp"]/.37)
    # Meal. Read from the ends in, then refill in the opposite direction.
    i = w["low"]
    u = w["u"][i]
    front = w["front"][i]
    q = np.clip(.5+.61*u,0,.999)*12
    if flip:
        q = 12-q
    index = q.astype(int)%12
    wafer = (q%1<.67)
    here = (index-w["ate"])%12
    full = wafer & (here>3)
    # Crusts and the printed centre occupy different strips.
    print_ = ((index*5+w["code"])%7<3) ^ (w["y"][i]<-.91)
    plate = np.where(front,1.,np.where(w["rail"][i],.06,.29*go))
    put(rgb,i,c["meal"],full*plate*(.54+.25*hit)*~print_)
    put(rgb,i,c["oxide"],full*plate*print_*.92)
    put(rgb,i,c["fault"],(here==0)*plate*(.52+.66*eat))
    teeth = abs(abs(u)-.74*min(1.,spit*1.85))<.18
    put(rgb,i,c["tooth"],teeth*plate*(.85*snap))
    # The jaw has a black slot through it. One cheek leads, then the other.
    i = w["lip"]
    y = w["y"][i]
    right = w["x"][i]>0
    line = w["line"]
    front = w["front"][i]
    side = right if flip else ~right
    mid = -.23+.22*(w["code"]/7)+.19*side*(1-2*fold)
    half = max(.024,.27-.25*hit*f.knob["bite"])+.042*line
    lip = abs(y-mid)-half
    width = .09+.22*bass+.095*eat
    mouth = (lip>0)&(lip<width)
    cell = ((y+.83)*7.2).astype(int)%12
    poison = w["mark"][cell]
    face = np.where(front,1.,.06+.245*burst)
    put(rgb,i,c["oxide"],mouth*face*(.69+.6*bass))
    put(rgb,i,c["fault"],mouth*face*((lip<.065)+poison*.75))
    put(rgb,i,c["tooth"],mouth*(lip<.12)*face*hit*.77)
    # A snare splits off a strip of teeth from both lips.
    shed = (abs(lip-.98*spit)<.126)&(line==float(w["side"]))
    put(rgb,i,c["meal"],shed*snap*face*.93)

    # Purge. Each pulse has a missing row and a different broken edge.
    # Quantise the climb, so the pixels hang in place between steps.
    if go>.38 or burst:
        up = (y+.85)*.59
        if scene==1:
            up = np.where(side,1-up,up)
        if scene==2:
            up = np.where(line>0,1-up,up)
        if scene==3:
            up = 2*abs(up-.5)
        size = (13 if fold else 10)*f.knob["bits"]
        row = np.floor(up*size).astype(int)
        offset = np.floor(roll*2)/2
        bits = w["grain"][(row-int(offset))%32,(right*3+line+w["code"]).astype(int)%16]
        edge = (up*size)%1<.75
        jet = (bits<55+86*burst)&edge&~mouth
        jet &= (up<.32+v*1.7) if v<1 else True
        if v<8:
            # A solid bolus leads the shower, visible across all the strips.
            crest = (up*size-offset)%size
            put(rgb,i,c["tooth"],(crest<1.7)*face*.9)
        power = face*go*(.53+.42*burst+.26*eat)
        put(rgb,i,c["fault"],jet*power)
        put(rgb,i,c["tooth"],jet*power*(bits<32)*.65)
    # Printing on the palate. Spit runs from a corner to the centre in
    # little square increments, tearing the bar code as the snare hits.
    i = w["high"]
    u = w["u"][i]
    front = w["front"][i]
    rack = np.where(front,1.,np.where(w["rail"][i],.07,.24*go))
    slot = (u+1)*6
    tooth = (slot%1<.64)&((slot+w["step"])%6<4)
    order = np.floor(slot).astype(int)%12
    dirty = w["mark"][order]
    split = abs(u) if scene in (0,2) else .5+.5*u*(1-2*w["side"])
    crawl = ((split*5+roll*.32)%1<.48)
    put(rgb,i,c["oxide"],rack*tooth*(.41+.52*go)*crawl)
    put(rgb,i,c["fault"],rack*tooth*dirty*.86)
    put(rgb,i,c["meal"],rack*tooth*(abs(split-.84+spit*1.35)<.25)*snap)
    if burst:
        spray = (split>max(0.,1.6-1.72*v))&((slot+int(roll))%4<2.9)
        put(rgb,i,c["fault"],rack*spray*burst*(.95-.45*crawl))
    # Only the cross braces chitter to the hats. A successful bite
    # transfers the stolen square to one corner of the mouth.
    i = w["joint"]
    high = w["y"][i]>0
    right = w["x"][i]>0
    front = w["front"][i]
    bad = (right==bool((w["ate"]//2)%2)) ^ high
    diag = w["diag"][i]
    hat = min(1.,2.25*e.air)*max(0.,1-abs(f.audio.beat-.5)*4)
    put(rgb,i,c["fault"],diag*front*(.09+.86*hat)*go)
    put(rgb,i,c["tooth"],front*bad*~diag*eat*.84)
    put(rgb,i,c["oxide"],front*~bad*~diag*(.1+.8*hit)*go)
    if burst:
        put(rgb,i,c["fault"],front*high*burst*.65)
    rgb *= s.light*(.18+.82*np.clip(s.togo/8,0.,1.))*min(1.,.3+3*f.energy)
