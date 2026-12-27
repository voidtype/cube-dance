"""Roco Coco. A gilt curl takes root above the audience. Across the separate
rods it winds in towards an almond pink hollow. Each pluck unfolds a new
leaf, bass swells the plaster and a clap chips off the high points.
In the long break two fronds slowly graft themselves together. Then the
ceiling lets go, leaving a plain duck egg frame. Dust falls, rises the
second time, and cascades diagonally out of both mouldings the third.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Roco Coco", "artist": "David August", "bpm": 120.0, "seconds": 465}
SWATCHES = {"gilt":"#ff9a0d","almond":"#ff5581","egg":"#4ec2b6","plaster":"#fff3d7"}
KNOBS = {"flourish":Knob(1,.68,1.55), "fall":Knob(1,.42,1.8)}
PADS = {"shed":Pad("fire","plaster"), "gild":Pad("hold","gilt")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Unfold the moulding from the centre of the ceiling, down either
    # jamb and in to the centre of the floor. The third dimension is
    # the distance across the rods, so a curl turns back on the next rod.
    side = cube.rails & (abs(z)<abs(x))
    i = np.flatnonzero(~side & (z>0))
    mid = np.maximum(abs(x),abs(y))
    u = np.where(abs(x)>abs(y),2-y,np.where(y>0,abs(x),4-abs(x)))
    rod = np.clip((mid-.914)*7.3+(z-.91)*3,-1,1)
    j = np.flatnonzero(side)
    k = np.flatnonzero((z<0)&~side)
    return dict(hero=Hero("lead",280,1050),score=Score(),u=u[i],rod=rod[i],front=i,
                sign=np.sign(x[i]), x=x[i],y=y[i],z=z[i],grain=cube.rng.random(len(i)).astype(np.float32),
                depth=j,run=1-z[j],upper=y[j]>0,left=x[j]<0,back=k,echo=u[k],
                post=cube.posts[i],lace=cube.diagonals[i],
                clock=0.,curl=0.,twitch=0.,kick=9.,chip=9.,note=9.,leaf=0,pitch=.4,
                age=99.,shed=0,start=0,low=0.,bud=.48)


def add(rgb,i,tone,level):
    for a in range(3):
        rgb[i,a] += tone[a]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,chip=9.,note=9.,leaf=0,age=99.,shed=0,start=0,low=0.,
                 bud=.48,twitch=0.,hero=Hero("lead",280,1050))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["age"] += b*f.knob["fall"]
    if s.drop or f.pad["shed"].pressed:
        v.update(age=0.,shed=v["shed"]+1,start=e.beats,bud=.28)
        if s.drop and f.track and f.track.phrase and f.track.elapsed is not None:
            v["shed"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                   for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed))
    age = v["age"]
    reveal = min(1.,max(0.,(10-age)/3))
    n = e.beats-v["start"]
    hand = 1-2*(n//8%2)
    act = (n//32+v["shed"])%4
    folded = n//16%2
    go = max(reveal,s.drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["chip"] = 0. if e.snap else v["chip"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.32):
        v.update(leaf=v["leaf"]+1,pitch=h.pitch,note=0.,twitch=v["twitch"]+.18*hand)
        v["bud"] = min(4.5,v["bud"]+.14)
    turn = v["twitch"]*(1-np.exp(-b/.19))
    v["twitch"] -= turn
    v["curl"] += turn+b*(.048+.22*go+.11*low)*hand
    v["bud"] = min(4.5,v["bud"]+b*(.047+.12*go))
    i,u,side = v["front"],v["u"],v["sign"]
    mould = np.zeros((3,len(i)),np.float32)

    def paint(tone, level):
        for channel in range(3):
            mould[channel] += tone[channel]*level
    x,y,rod = v["x"],v["y"],v["rod"]
    # The long quiet room changes hands every eight bars. One branch
    # retreats while the other climbs past the old join.
    rest = min(1.,s.calm/9)
    bud = v["bud"]-.42*(side>0)
    sway = np.sin(v["clock"]*np.pi/32)
    reach = np.minimum(bud,4.35-rest*(1.74+1.37*side*sway))
    extent = np.clip((reach-u)*4+.6,0,1)
    density = (1.28,1.82,1.04,1.55)[act]/f.knob["flourish"]
    phase = v["curl"]*(side if folded else 1.)
    bend = .14*low*np.sin(3*u+side)+.12*np.sin(u*1.6+v["clock"]*.18)
    along = (u+bend)*density+.15*side+.22*phase
    across = along-np.rint(along)
    # Polar coordinates of each volute. Twist grows with distance from
    # its eye. Two unequal lobes and a dark slit separate successive shells.
    vrod = rod*.43+.12*np.cos(4*u+phase)
    radius = np.hypot(across,vrod)
    angle = np.arctan2(vrod,across)*side
    line = np.sin(angle+radius*11+phase*1.7)
    gold = np.clip((line-.34+.26*low)*5,0,1)*(radius<.46)
    hollow = (radius<.21+.07*low)*(1-.85*gold)
    base = (.78-.29*rest)*extent*(1-reveal)
    paint(c["gilt"],gold*base)
    paint(c["almond"],hollow*base)
    # A groove of blue-green paint survives underneath the plaster.
    groove = (rod<-.22)&(u<reach+.42)&(np.cos(4*u-v["curl"])>.43)
    paint(c["egg"],groove*(.32-.10*rest)*(1-.76*gold)*(1-reveal))
    # Foot moulding buckles inwards. The clap blows plaster chips
    # down the posts, at different velocities for each speck.
    k = v["kick"]
    bow = abs(u-3.64+min(k*2.35,1.7)-.23*rod)
    paint(c["almond"],(bow<.33)*max(0.,1-k)*(.33+.66*go))
    grain = v["grain"]
    chip = abs(u-.57-(1.9+1.8*grain)*v["chip"])
    paint(c["plaster"],(chip<.4)*(grain>.36)*max(0.,1-v["chip"])*(.15+.57*go))
    # Side friezes, gold flutes on the off beat and pink bass rosettes.
    j,d = v["depth"],v["run"]
    flutes = np.sin(d*13+v["curl"]*3+v["left"]*1.7)>.63
    phasebeat = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0.,1-abs(phasebeat-.5)*5)*min(1.,e.air*3)
    on = v["upper"] if not folded else v["left"]
    add(rgb,j,c["gilt"],flutes*on*(.24+.64*hat+.17*go)*(1-reveal))
    petal = abs(d-.28-.88*low)
    add(rgb,j,c["almond"],(petal<.13+.10*low)*(~on)*(.29+.53*go))
    if go>.25:
        add(rgb,v["back"],c["egg"],(abs(v["echo"]-(.55+2.95*low))<.13)*go*.26)
    gain = s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.23*h.shine)
    mould *= gain
    rgb *= gain
    # A fresh pluck writes a gold comma, fat head first and curling
    # back to a fine point. Held notes keep the tip alight.
    p = v["note"]
    tip = .41+2.91*v["pitch"]+.42*np.sin(min(4.,p*4))+.15*rod
    chosen = (side>0)==bool(v["leaf"]%2)
    dtip = u-tip
    head = np.clip((.235-abs(dtip))*14,0,1)
    tail = np.clip(1+dtip/.8,0,1)*(dtip<-.2)*(rod>-.12)
    call = max(h.level,np.exp(-p/.72),float(f.pad["gild"].held))
    paint(c["gilt"],(.84*head+tail)*chosen*(.29+.75*call)*s.hero_light)
    paint(c["plaster"],head*chosen*call*s.hero_light)
    if reveal:
        # The moulding breaks loose in three different directions.
        fall = (1-y,1+y,1-y+.54*x+.30)[(v["shed"]-1)%3]
        front = age*(.52+.37*grain)
        dust = abs(fall-front)
        bare = (rod>.13) | v["lace"]
        paint(c["egg"],bare*reveal*(.72+.22*e.thump))
        paint(c["plaster"],(dust<.42)*(grain>.28)*reveal*.83)
        add(rgb,j,c["egg"],(d<1.6)*(np.cos(5*d-age*3)>.05)*reveal*.69)
        add(rgb,j,c["plaster"],(abs(d-age*.54)<.24)*reveal*.83)
    rgb[i] += mould.T
    rgb *= .31+.69*min(1.,3*f.energy)
