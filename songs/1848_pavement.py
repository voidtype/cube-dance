"""Just. A chalk dash lies on the pavement. Eight tall dove-grey marks
crowd in around it, two deep, craning towards the ground. The guitar
climbs a mustard staircase until it runs out of post. On the crash each
mark folds over its feet and lies flat. The next crowd falls in pairs,
the third from the far side in. After the last crash nobody gets up."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Just", "artist": "Radiohead", "bpm": 175.16, "seconds": 235}
SWATCHES = {"chalk": "#efede2", "coat": "#848897", "street": "#343850",
            "paint": "#ff9f00", "sulphur": "#fff48c"}
KNOBS = {"lean": Knob(1,0,1.7), "stride": Knob(1,.45,2)}
PADS = {"tell": Pad("fire","chalk"), "climb": Pad("fire","paint")}


def setup(cube):
    x,y,z = cube.xyz01.T
    i = np.flatnonzero(cube.posts)
    low = np.flatnonzero(cube.rails & (y<.5))
    high = np.flatnonzero(cube.rails & (y>.5))
    knuckle = np.flatnonzero(cube.corners)
    # Eight independent hinges. Each post feeds one half of each of
    # the two kerbs that meet at its foot.
    corner = (x>.5).astype(int)*2 + (z<.5)*4
    horizontal = abs(x-.5)<abs(z-.5)
    outer = abs(x-.5)>abs(z-.5)
    actor = corner[i]+outer[i].astype(int)
    foot = corner[low]+(~horizontal[low]).astype(int)
    along = np.where(horizontal,x,z)
    kerb = np.minimum(along[low],1-along[low])
    length = np.array([.76,.54,.68,.82,.62,.75,.81,.59],np.float32)
    return dict(score=Score(),hero=Hero("lead",340,1020),post=i,low=low,high=high,
                hinge=knuckle,actor=actor,foot=foot,kerb=kerb,length=length,around=corner,
                u=along,y=y,z=z,x=x,front=z>.8,diag=cube.diagonals,outer=outer,
                tick=0.,fall=99.,start=0,act=0,final=False,snap=9.,kick=9.,side=0,
                pitch=.38,stair=0.,strike=9.,string=0,ink=np.zeros((2,9),np.float32),
                bass=0.,steps=0,hand=0,delay=np.arange(8)*.74)


def lay(rgb,i,col,v):
    j = np.flatnonzero(v>.01)
    idx,power = i[j],v[j].astype(np.float32)
    for k in range(3):
        rgb[idx,k] += power*col[k]


def render(f,rgb):
    w,c = f.state,f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead",340,1020),tick=0.,fall=99.,act=0,start=0,final=False,
                 snap=9.,kick=9.,stair=0.,strike=9.,bass=0.,steps=0)
        w["ink"][:] = 0
    h = w["hero"]
    s = w["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    w["tick"] += b
    w["fall"] += b
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+b
    w["snap"] = 0. if e.snap else w["snap"]+b
    if e.snap:
        w["side"] ^= 1
    if s.drop or f.pad["tell"].pressed:
        w.update(fall=0.,start=e.beats)
        if s.drop:
            w["act"] = s.drops
            if f.track and f.track.phrase:
                starts = [p.time for j,p in enumerate(f.track.phrases)
                          if p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")]
                w["act"] = sum(t<=(f.track.elapsed or 0)+.25*s.span for t in starts)
                w["final"] = bool(starts and w["act"]==len(starts))
            else:
                w["final"] = s.drops>=4
        delays = ((0,2,1,3,4,6,5,7),(0,2,0,2,5,7,5,7),
                  (4,6,5,7,0,2,1,3),(3,1,0,2,7,5,4,6))
        w["delay"] = np.array(delays[(w["act"]-1)%4],np.float32)*.75
    t,v = w["tick"],w["fall"]
    n = e.beats-w["start"]
    act = (s.scene+w["act"])%3
    burst = np.clip((10-v)*.5,0.,1.)
    drive = max(s.drive,burst)
    kick = np.exp(-w["kick"]/.43)
    snap = np.exp(-w["snap"]/.48)
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-b/.22))
    bass = w["bass"]
    # Keep the fretboard punched out of the grey. Each attack leaves a
    # fresh rung. A change of pitch during a sustained bend counts too.
    w["strike"] += b
    w["ink"] *= np.exp(-b/(1.7+1.35*h.held))
    if h.note or (h.on and abs(w["pitch"]-h.pitch)>.155 and w["strike"]>.28) or f.pad["climb"].pressed:
        w["strike"] = 0.
        w["steps"] += 1
        if w["stair"]>=7.85:
            w["stair"] = 0.
            w["hand"] ^= 1
        else:
            w["stair"] = min(8.,w["stair"]+f.knob["stride"]*(.96+max(-.3,3*(h.pitch-w["pitch"]))))
        w["pitch"] = h.pitch
        w["string"] = w["hand"] ^ (n//16%2)
        w["ink"][w["string"],int(w["stair"])] = 1.
    note = max(np.exp(-w["strike"]/.46),h.level*.84)

    # Hinge about the feet. The head accelerates towards the kerb, which
    # receives the body from the feet out. Later a new row arrives.
    phase = np.clip((v-w["delay"])/1.35,0,1)
    down = 1-np.cos(phase**2*1.571)
    if not w["final"]:
        down *= np.clip((19+w["delay"]-v)/4,0,1)
    lean = (.05+.055*np.sin(t*.52+np.arange(8)*1.48)+.13*h.held)*f.knob["lean"]
    height = w["length"]*(1-down)*(1-lean-.16*kick)
    i = w["post"]
    a,y = w["actor"],w["y"][i]
    front = w["front"][i]
    d = height[a]-y
    main = (d>.105)&(y>.145+.048*(a%2))
    head = (d>0)&(d<.069)
    edge = np.where(front,1.,.08+.11*drive+.2*burst)
    # Reserve a strip under the stairs so a note can cut through a coat.
    instrument = ((w["x"][i]>.5)==w["string"]) & front
    edge *= np.where(instrument & w["outer"][i],.06,1.)
    wide = (.38+.36*drive+.20*kick)*edge
    lay(rgb,i,c["coat"],main*wide)
    lay(rgb,i,c["chalk"],head*edge*(.71+.24*note))
    # A shoe stamps and sends cracks out through the pavement.
    i = w["low"]
    dist = w["kerb"]
    a = w["foot"]
    front = w["front"][i]
    flat = down[a]
    toe = .12+(.32+.04*(a%2))*flat
    shoulder = toe-dist
    coat = (shoulder>.101)&(flat>.05)&((dist<.295)|(a%2==0))
    skull = (shoulder>.005)&(shoulder<.058)&(flat>.08)
    relief = np.where(front,1.,.29+.31*burst)
    lay(rgb,i,c["coat"],coat*relief*(.49+.42*burst+.24*bass))
    lay(rgb,i,c["chalk"],skull*relief*.96)
    if burst:
        shock = abs(dist-.105-.31*min(1.,v))
        lay(rgb,i,c["sulphur"],(shock<.16)*max(0.,1.-v*.7)*relief)
    pulse = np.abs(dist-.08-.61*w["kick"])
    lay(rgb,i,c["paint"],(pulse<.072)*relief*drive*.92)
    # The still dash between them never moves. The bright dot has a gap.
    u = w["u"][i]
    still = ((u>.33)&(u<.57))|((u>.603)&(u<.674))
    lay(rgb,i,c["chalk"],front*still*(.61+.26*h.shine))

    # Bass bends the long shadow overhead. The snare slams it to one
    # side like a shutter. After the last fall it breaks into short dashes.
    i = w["high"]
    x = w["u"][i]
    centre = .5+(.26 if act!=1 else .14)*np.sin(t*.24)+(.2-.4*w["side"])*snap
    distance = abs(x-centre)
    if act==2:
        distance = abs(abs(x-.5)-.24+.16*np.cos(t*.42))
    shade = distance<.052+.18*bass
    if w["final"]:
        shade &= (x*7)%1<.61
    front = w["front"][i]
    face = np.where(front,1.,.09+.19*burst)
    lay(rgb,i,c["street"],shade*face*(.54+.56*drive))
    lay(rgb,i,c["paint"],(abs(distance-.052-.18*bass)<.032)*face*(.5+.43*drive))
    cut = abs(np.where(w["side"],x,1-x)-1.36*w["snap"])
    lay(rgb,i,c["chalk"],(cut<.21)*face*(.4+.59*drive))
    # Fold marks: the diagonals snap, and each corner's frame is left
    # stamped into the ground as its neighbour goes down.
    i = w["hinge"]
    front = w["front"][i]
    high = w["y"][i]>.5
    right = w["x"][i]>.5
    diag = w["diag"][i]
    seated = down[w["around"][i]]
    lay(rgb,i,c["coat"],(~high)*~diag*seated*(.38+.39*burst)*np.where(front,1.,.18+.46*burst))
    lay(rgb,i,c["paint"],(~high)*front*diag*(.22+.76*kick))
    lay(rgb,i,c["chalk"],high*front*(right==w["side"])*snap)
    if burst:
        lay(rgb,i,c["sulphur"],front*diag*burst*(.9-.62*seated))
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0.,1.))*(1-.17*note)
    # The guitar is the last thing left before he speaks.
    i = w["post"]
    rung = (w["y"][i]-.1)*11.15
    row = np.clip(rung.astype(int),0,8)
    side = (w["x"][i]>.5).astype(int)
    gold = w["ink"][side,row]
    active = (row==int(w["stair"]))&(side==w["string"])
    tread = (rung%1<.73)&w["front"][i]
    line = (side==w["string"])&(rung<w["stair"]+.55)&w["outer"][i]&w["front"][i]
    power = s.hero_light
    cutout = i[tread & ((gold>.27)|active)]
    rgb[cutout] *= .08
    lay(rgb,i,c["paint"],line*power*(.66+.31*h.shine))
    lay(rgb,i,c["paint"],tread*gold*power)
    lay(rgb,i,c["sulphur"],active*tread*power*(.36+.62*note))
    rgb *= min(1.,.23+3*f.energy)
