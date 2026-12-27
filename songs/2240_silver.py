"""Brighter Days. A thumb rubs little circles in the tarnish. Dajae picks
the next patch to polish and silver slowly emerges under the cloth. A clap
flips the cloth, the offbeat catches the scratches. On the first drop a
single wipe exposes a buttery window in the metal. The next window pivots
on its sill and the third splits into shutters that open against each other.
In the breaks the window fogs back over, leaving just the singer's prints."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Brighter Days - Marco Lys Remix", "artist": "Cajmere, Dajae, Marco Lys, Green Velvet", "bpm": 126.0, "seconds": 382}
SWATCHES = {"oxide": "#9b390b", "silver": "#60b6eb", "pane": "#ffb000", "sun": "#fff8c4"}
KNOBS = {"polish": Knob(1.,.33,1.6), "shutters": Knob(1.,.5,1.45)}
PADS = {"wipe": Pad("fire","sun"), "hinge": Pad("hold","pane")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Each family of four parallel bars shares the image of the window.
    bars = []
    for axis,(u,a,b) in enumerate(((y,x,z),(x,y,z),(z,x,y))):
        i = np.flatnonzero(cube.posts if axis==0 else cube.rails & (abs(u)<abs(x if axis==2 else z)))
        side, wall = np.sign(a[i]), np.sign(b[i])
        lane = (abs(a[i])-abs(b[i]))*3.8
        front = b[i]>0 if axis!=2 else u[i]>.04
        bars.append((i,u[i],side,wall,lane,front,np.zeros(i.size,np.float32)))
    j = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice",410,1195),score=Score(),bars=bars,
                corner=j,cx=np.sign(x[j]),cy=np.sign(y[j]),cz=z[j]>0,cut=cube.diagonals[j],
                t=0.,age=99.,start=0,verse=0,note=9.,hits=0,pitch=.45,rail=0,side=-1,
                kick=9.,clap=9.,flip=1,slide=0.,aim=0.,slot=-1,press=0.)


def lay(rgb,i,tone,a):
    j = np.flatnonzero(a>.015)
    if j.size:
        rgb[i[j]] += a[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",410,1195),age=99.,start=0,verse=0,note=9.,
                 kick=9.,clap=9.,press=0.,slot=-1,aim=0.,slide=0.)
        for bar in v["bars"]:
            bar[-1].fill(0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,verse=s.drops,aim=0.,slide=0.)
        if f.track and f.track.phrase:
            v["verse"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    v["age"] = 0. if s.drop or f.pad["wipe"].pressed else v["age"]+db
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["clap"] = 0. if e.snap else v["clap"]+db
    if e.snap:
        v["flip"] *= -1
    v["t"] += db
    v["note"] += db
    n = e.beats-v["start"]
    turn = 1-2*(n//8%2)
    swap = n//16%2
    scene = (n//32+max(0,v["verse"]-1))%4
    if h.note or (h.on and v["note"]>.32 and abs(h.pitch-v["pitch"])>.17):
        v["hits"] += 1
        v.update(note=0.,pitch=h.pitch,rail=(0,1,0,0,1,1)[v["hits"]%6],
                 side=turn*(1 if v["hits"]%4<2 else -1))
    t,age,k,clap = v["t"],v["age"],v["kick"],v["clap"]
    reveal = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,reveal)
    bass = min(1.,max(f.audio.bass,e.rumble))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = max(0.,1-abs(phase-.5)*5.8)*min(1.,e.air*3.2)
    # Only the bass between kicks moves the window in its frame.
    slot = int(4*phase)
    if v["slot"]!=slot and slot and bass>.15:
        v["aim"] += turn*(.07+.18*bass)*go
    v["slot"] = slot
    v["slide"] += (v["aim"]-v["slide"])*(1-np.exp(-db/.075))
    v["press"] += (max(h.level,np.exp(-v["note"]/.44))-v["press"])*(1-np.exp(-db/.09))
    voice = max(v["press"],np.exp(-v["note"]/.39))
    centre = (v["pitch"]-.5)*1.02
    gleam = max(reveal, s.storm if v["verse"] else 0.)
    angle = v["slide"]+.26*t
    hinge = f.pad["hinge"].held
    dull = .21+.79*min(1.,max(0.,s.togo/8))
    mark = None
    for axis,(i,u,a,b,lane,front,clean) in enumerate(v["bars"]):
        # Work one patch in circles. Each longitudinal strip meets the
        # thumb at a slightly different point of the same circle.
        spin = t*4.9+axis*1.6
        q = u-centre-.23*np.cos(spin)
        dist = np.sqrt(q*q+.21*(lane-.4*np.sin(spin))**2)
        touch = np.clip((.37+.092*voice-dist)*15,0,1)*(a==v["side"])*front
        clean *= np.exp(-db/(1.5+1.5*go))
        if axis==v["rail"]:
            np.maximum(clean,touch,out=clean)
            mark = i,touch,dist
        # A thumbprint remains on the opposite edge as the metal clouds.
        near = np.where(front,1.,.035+.04*go).astype(np.float32)
        lay(rgb,i,c["silver"],clean*(.29+.15*go)*f.knob["polish"])
        # Three different reflections of a divided window. The frame
        # between the panes stays black, even in full sunlight.
        if scene==0 and not hinge:
            mid = .51*np.sin(angle+.9*axis)+.12*a*turn
        elif scene==1 or hinge:
            mid = .58*np.sin(angle*1.4+axis*1.57)*a
        elif scene==2:
            mid = .26*np.cos(angle*2)+a*(.42-.35*e.thump)
        else:
            mid = .45*np.sin(angle+axis*2.1+1.6*a+1.2*b)
        d = abs(u-mid-.12*lane)
        if scene==2 and axis==swap:
            d = abs(abs(u)-.46-.18*np.sin(angle))
        half = (.20+.10*bass+.087*reveal)*f.knob["shutters"]
        pane = (d<half)&(d>.088)
        edge = abs(d-half)<.031
        shown = near*(.29+.35*go+.24*gleam+.24*reveal)
        if axis==2:
            shown *= (.17+.65*gleam)*(a==turn)
        elif axis!=swap and not reveal:
            shown *= np.where(a==turn,1.,.43)
        lay(rgb,i,c["pane" if v["verse"] else "oxide"],pane*shown)
        lay(rgb,i,c["silver"],edge*shown*(.58+.4*go))
        # Kick knocks the grime off the bottom edge in two chunks.
        # Clap folds the cloth across the top. Hat reveals fine scratches.
        if axis==1:
            gap = abs(abs(u)-.81*min(1.,k*1.68))
            lay(rgb,i,c["oxide"],(a<0)*(gap<.245)*near*go*max(0.,1.35-k))
            lay(rgb,i,c["sun"],(a<0)*(gap<.091)*near*go*max(0.,1-k))
            sweep = abs(u*v["flip"]+.77-1.73*min(1.,clap*1.8))
            lay(rgb,i,c["silver"],(a>0)*(sweep<.315)*near*max(0.,1-clap)*(.24+.78*go))
        if axis==2:
            scratch = np.cos(26*u+lane*2.7+turn*1.5)>.49
            lay(rgb,i,c["sun"],scratch*hat*(.4+.6*go)*(a==turn))
        # Wipe goes across all twelve edges, branching at each joint.
        if age<3.4:
            path = u*a*turn if v["verse"]>1 else u
            wipe = abs(path+.92-2.14*(age-axis*.67))
            lay(rgb,i,c["sun"],(wipe<.32)*(.59+.44*front))
    i = v["corner"]
    tilt = v["cx"]*v["cy"]==turn
    light = v["cz"]*tilt*(.26+.65*bass)*go
    lay(rgb,i,c["oxide"],light)
    lay(rgb,i,c["sun"],v["cut"]*v["cz"]*(~tilt)*hat*.7)
    if reveal:
        lay(rgb,i,c["pane"],v["cz"]*tilt*reveal)
    rgb *= s.light*dull*(1-.25*voice)
    # The brightest spot is the thumb itself, with a narrow copper rim.
    i,touch,dist = mark
    lay(rgb,i,c["sun"],touch*(.34+.91*voice)*s.hero_light)
    lay(rgb,i,c["oxide"],touch*(dist>.29)*s.hero_light)
    rgb *= min(1.,.23+3*f.energy)
