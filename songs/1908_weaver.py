"""Songbird. A saffron weaver stitches grass into a hollow nest in the fork
of the front truss. Each new call sends him to another perch carrying a blade.
The bass rounds out the belly, kicks comb the reeds and the snare pulls the
loose ends taut. His rose-coloured mate pulls the knot at the drop. The nest
unspools to the floor and they race to tie it back up, from both ends next time.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Songbird", "artist": "Tokyo Prose", "bpm": 174.0, "seconds": 312}
SWATCHES = {"grass": "#66dd12", "reed": "#00934a", "wing": "#ff9200",
            "bill": "#fff9ae", "mate": "#ff1757"}
KNOBS = {"plumage": Knob(1, .55, 1.75), "weave": Knob(1, .6, 1.4)}
PADS = {"tug": Pad("fire", "grass"), "duet": Pad("hold", "mate")}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    # Each half runs from the centre of the crown to the centre of the floor.
    a = np.abs(x-.5)
    u = np.where(cube.posts, 1.5-y, np.where(y>.5, a, 2-a))
    depth = cube.rails & (np.abs(z-.5)<.39) & (a>.39)
    face = np.flatnonzero(~depth)
    i = np.flatnonzero(depth)
    return dict(score=Score(), song=Hero("lead", 300, 930), t=0., face=face,
                u=u[face].astype(np.float32), right=x[face]>.5, fore=z[face]>.5,
                fork=(g.lane[face]>.5), side=i, top=y[i]>.5, z=z[i], cross=cube.diagonals[face],
                kick=9., pull=9., fall=99., step=0, age=9., begin=0, perch=.52,
                bird=.52, old=.52, rounds=0, pitch=.5, fill=.27, bass=0.)


def paint(rgb, i, a, col):
    k = np.flatnonzero(a>.016)
    rgb[i[k]] += a[k,None]*col


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(song=Hero("lead",300,930), kick=9., pull=9., fall=99., step=0,
                 begin=0, rounds=0, age=9., bird=.52, perch=.52, old=.52, fill=.27, bass=0.)
    h = v["song"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    if s.drop:
        v["begin"] = e.beats
        v["rounds"] = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["rounds"] = sum(p.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                              for k,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)) or s.drops
    v["fall"] = 0. if s.drop or f.pad["tug"].pressed else v["fall"]+b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["pull"] = 0. if e.snap else v["pull"]+b
    t, fall, kick, pull = v["t"], v["fall"], v["kick"], v["pull"]
    n = e.beats-v["begin"]
    act = (s.scene+s.drops)%4
    together = fall<8 or f.pad["duet"].held or (s.storm>.52 and n//8%2)
    double = v["rounds"]%2==0 and v["rounds"]>0
    fan = min(1.,max(0.,9-fall))
    drive = max(s.drive,fan)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.20))
    low = v["bass"]
    speed = 2 if double else 1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.29):
        v["step"] += 1
        v["pitch"] = h.pitch
        sign = (1,1,-1,-1)[v["step"]%4] * (1 if n//16%2 else -1)
        # High calls land on the crown, low ones hang below it.
        v.update(old=v["bird"], age=0., perch=sign*(.23+.97*(1-h.pitch)))
        v["fill"] = min(.94, v["fill"]+.046*speed)
    v["age"] += b
    v["fill"] = min(.96, v["fill"]+.007*b)
    if fall < 3:
        v["fill"] = .27
    jump = min(1.,v["age"]/(.32-.12*drive))
    v["bird"] = v["old"]+(v["perch"]-v["old"])*jump*(2-jump)
    i, u, right, fore = v["face"], v["u"], v["right"], v["fore"]
    choose = right == (v["perch"]>0)
    # A dark entry hole in a plait of two strands. They cross on alternate
    # strips. A held note winds them closer, a clap draws one strand out.
    knot = .46 + (.13 if act==2 else .04)*np.sin(.68*t)
    stretch = .10*np.sin(t*.79) if act==3 else 0.
    r = np.abs(u-knot-stretch*right)
    size = (.32+.23*low+.10*drive)*v["fill"]
    cord = r*(7 if act in (0,2) else 5)+v["fork"]*.46+.38*e.crack+(.12*t)%1
    braid = (np.abs(cord-np.rint(cord)) < .242*f.knob["weave"]) & (r<size) & (r>.094)
    woven = np.where(choose | (drive>.45),1.,0.)*np.where(fore,1.,.42*drive*(~choose)*(n//8%2))
    if fall<4:
        woven *= max(0.,1-fall*.44)
    paint(rgb,i, braid*woven*(.49+.38*low), c["grass"])
    lip = (np.abs(r-size)<.031) | ((r<.084)&v["cross"])
    paint(rgb,i,lip*woven*(.72+.28*h.level),c["reed"])
    # Reeds along the banks bend away in pairs on the kick.
    blades = fore & (u>1.575) & (np.cos(49*u+4.3*low+1.5*v["fork"]+2*np.sin(t))>.50)
    paint(rgb,i,blades*(.38+.52*drive)*(fall>7),c["reed"])
    if kick<1.22:
        d = u-(1.86-1.22*kick)
        throw = np.clip(1-d/.26,0,1)*(d>-.08)
        paint(rgb,i,throw*(.23+.61*drive)*np.where(fore,1.,.52*choose*(act==1)), c["grass"])
    if pull<1.1:
        # Taut gold stalks, from the knot to the opposite eave.
        end = .10+1.14*pull
        path = np.abs(np.where(choose,u,-u)-knot)
        paint(rgb,i,(np.abs(path-end)<.112)*(1-.75*pull)*fore,c["bill"])
    j, z = v["side"], v["z"]
    stems = np.abs(z-.5) < .06+.19*low
    comb = np.cos(39*z+1.1*t+3*e.crack)>.24
    paint(rgb,j,stems*comb*(.16+.64*drive)*(v["top"] | (act==3)),c["reed"])
    paint(rgb,j,(np.abs(z-(.96-.91*pull))<.18)*v["top"]*drive,c["wing"])
    paint(rgb,j,(np.abs(z-(.14+.85*kick))<.15)*~v["top"]*drive,c["grass"])
    # The whole braid comes loose in scallops. First down, then back
    # up the opposite fork. Later the two birds pull in opposite directions.
    if fall<9:
        phase = fall/8 + (right*.5 if double else 0.)
        centre = .50+1.21*np.sin(np.pi*phase)**2
        d = u-centre+.07*np.sin(40*u+5*fall+v["fork"]*2)
        loops = (np.abs(d)<.43) & (np.cos(32*d-3*fall)>-.37)
        paint(rgb,i,loops*fan*np.where(fore,1.,.42),c["grass"])
        paint(rgb,i,(np.abs(d)<.045)*fan*fore,c["bill"])
        paint(rgb,j,(np.cos(24*z+4*fall)>.25)*fan*.82,c["mate"])
    dim = .24+.76*min(1.,max(0.,s.togo/8))
    rgb *= s.light*dim*(1-.22*h.shine)
    # Birds have a cream bill, a dark neck and two long, forked tail feathers.
    for partner in range(1+int(bool(together))):
        pos = v["bird"] if not partner else -v["bird"]
        if fall<8:
            pos = (1-2*partner)*(.5+1.21*np.sin(np.pi*(fall/8+(.5 if double and partner else 0)))**2)
        gap = pos-np.where(right,u,-u)+.033*np.sin(t*2.4)
        gap /= f.knob["plumage"]
        call = max(h.level, np.exp(-v["age"]/.47))
        feather = (gap>.13)&(gap<.33+.14*v["fork"]) & (np.cos(36*gap)>.05)
        body = (np.abs(gap)<.107+.04*call)+.62*feather
        shine = fore*(.68+.55*call)*s.hero_light
        rgb[i[fore & (np.abs(gap)<.156)]] *= .06
        paint(rgb,i,body*shine,c["mate" if partner else "wing"])
        paint(rgb,i,(np.abs(gap+.102)<.024)*shine,c["bill"])
    rgb *= min(1.,.19+3.5*f.energy)
