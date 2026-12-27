"""Five cutouts in a sorting box. Empty yellow searchlight brackets
close on a violet figure as the singer tries it in one hole after another.
Wrong fits rattle the rim. When it fits, the shape falls through and lights
the box from within. Then two halves drop out of phase, and finally the
little figure shines its own beam from inside and pulls the lid back down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Are You The One? - Simian Mobile Disco Remix", "artist": "The Presets, Simian Mobile Disco", "bpm": 126.97, "seconds": 323}
SWATCHES = {"solid": "#7422ff", "rim": "#ffe000", "inside": "#b095ff", "shade": "#370dc2"}
KNOBS = {"tilt": Knob(1.,0.,1.9), "aperture": Knob(1.,.5,1.42)}
PADS = {"match": Pad("fire","inside"), "jam": Pad("hold","rim")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    top = np.flatnonzero(cube.rails & (y>0) & (z>.7) & (abs(x)<.77))
    # Three chords on the rail. Each gets a different slice of the die.
    row = np.where(y[top]<.87,2,np.where(z[top]>.9,0,1))
    u = (x[top]+.77)*5/1.54
    slot = np.clip(u.astype(int),0,4)
    pos = u-slot-.5
    # Star, crescent, cross, round and square. Project each onto
    # the three rods as a small stencil with a dark gutter around it.
    shapes = np.array([[[0,1,0,1,0],[1,1,1,1,1],[1,0,1,0,1]],
                       [[0,1,1,1,0],[1,1,0,0,0],[0,1,1,1,0]],
                       [[0,0,1,0,0],[1,1,1,1,1],[0,0,1,0,0]],
                       [[0,1,1,1,0],[1,0,0,0,1],[0,1,1,1,0]],
                       [[1,1,1,1,1],[1,0,0,0,1],[1,1,1,1,1]]],bool)
    die = shapes[slot,row,np.clip((pos*6+2.5).astype(int),0,4)] & (abs(pos)<.412)
    post = np.flatnonzero(cube.posts)
    floor = np.flatnonzero(cube.rails & (y<0))
    r = np.where(abs(x[floor])<abs(z[floor]),x[floor],np.sign(x[floor])*(1.74-z[floor]))
    lid = np.flatnonzero(cube.rails & (abs(x)>.76) & (y>0))
    corner = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice",401,1120),score=Score(),top=top,slot=slot,pos=pos,die=die,
                post=post,y=y[post],sign=np.sign(x[post]),near=z[post]>0,
                inside=(abs(x[post])+abs(z[post])<1.89),floor=floor,r=r,
                depth=np.where(z[floor]>.61,1.,.53*(z[floor]>-.6)),
                lid=lid,z=z[lid],left=x[lid]<0,corner=corner,diag=cube.diagonals[corner],
                cx=x[corner],cy=y[corner],cz=z[corner],time=0.,start=0,k=9.,a=9.,hit=9.,
                turn=1,at=2,pitch=.5,low=0.,age=99.,count=0,echo=np.zeros(5,np.float32))


def put(rgb,i,c,w):
    take = np.flatnonzero(w>.012)
    idx = i[take]
    v = w[take].astype(np.float32,copy=False)
    for ch in range(3):
        rgb[idx,ch] += c[ch]*v


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",401,1120),time=0.,start=0,k=9.,a=9.,hit=9.,
                 age=99.,count=0,low=0.,at=2,turn=1)
        v["echo"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v["start"] = e.beats
    if s.drop or f.pad["match"].pressed:
        v.update(age=0.,count=v["count"]+1)
        v["echo"].fill(0.)
    else:
        v["age"] += b
    age = v["age"]
    release = min(1.,max(0.,9.-age))
    go = max(s.drive,release)
    n = e.beats-v["start"]
    mirror = n//8%2
    fold = n//16%2
    act = (s.scene+v["count"])%3
    v["time"] += b
    v["hit"] += b
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["a"] = 0. if e.snap else v["a"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.095))
    low,t,k,a = v["low"],v["time"],v["k"],v["a"]
    v["echo"] *= np.exp(-b/1.6)
    # Ask another hole on each syllable. Repeated pitches turn the die.
    ask = h.note or (h.on and v["hit"]>.32 and abs(h.pitch-v["pitch"])>.18)
    if ask or (e.beat and v["hit"]>2 and go>.35):
        v["turn"] *= -1
        j = int(round(4*h.pitch))
        if j==v["at"] or not ask:
            j = (v["at"]+(2 if fold else 1)*(-1 if mirror else 1))%5
        if not f.pad["jam"].held:
            v["echo"][v["at"]] = 1.
            v.update(at=j,pitch=h.pitch,hit=0.)
    at = v["at"]
    aim = (at-2)*.24
    hit = max(np.exp(-v["hit"]/.38),h.level)
    knock = max(0.,1-1.8*a)
    buzz = max(knock,float(f.pad["jam"].held))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,3.1*e.air)*max(0.,1-abs(phase-.5)*5)

    # Hinges at each corner. The clap rejects one diagonal, then the other.
    i = v["corner"]
    upper = v["cy"]>0
    right = v["cx"]>0
    front = v["cz"]>0
    selected = right ^ upper ^ bool(mirror)
    pins = v["diag"] & front
    put(rgb,i,c["rim"],pins*selected*(.29+.32*go+.12*hat))
    put(rgb,i,c["solid"],(~v["diag"])*front*(~selected)*(.19+.62*low)*go)
    put(rgb,i,c["rim"],front*(v["diag"]^upper)*buzz*.50)
    # The lid recoils backwards down its two guides.
    i,z = v["lid"],v["z"]
    recoil = np.clip((.33-abs(z-.79+2.25*a))*12,0,1)
    put(rgb,i,c["rim"],recoil*max(0.,1-a)*(.43+.31*go))
    teeth = (np.cos(z*16)>.17)&(v["left"]==bool(fold))
    put(rgb,i,c["inside"],teeth*hat*.59)
    # The foot pedal throws two jaws apart. The sub holds the die up.
    i,r,depth = v["floor"],v["r"],v["depth"]
    dist = abs(r-aim*(1-fold))
    piston = np.clip((.36-abs(dist-.1-1.97*k))*16,0,1)*max(0.,1-k)
    put(rgb,i,c["rim"],piston*depth*(.36+.39*go))
    well = (dist<.29+.62*low)&(dist>.145)
    put(rgb,i,c["shade"],well*depth*(.29+.71*go))
    # A pair of hollow torches on the posts. Tilt, squeeze and try
    # the cut again. During the break they drift out of alignment.
    i,y,x,near = v["post"],v["y"],v["sign"],v["near"]
    pivot = .37*np.sin(.67*t)+.26*aim
    if act==1:
        pivot = (aim+.14*np.sin(.88*t))*x
    elif act==2:
        pivot = .46*np.sin(.54*t+1.7*x)
    tilt = x*(.12*np.cos(t*.84)+.15*v["turn"]*hit)*f.knob["tilt"]
    centre = pivot+tilt*(1-e.lift)
    aperture = (.255+.24*low-.088*knock)*f.knob["aperture"]
    d = abs(y-centre)
    edge = abs(d-aperture)
    bracket = np.clip((.098+.04*go-edge)*24,0,1)
    active = np.where(near,1.,.42*go*(x*v["turn"]>0))
    put(rgb,i,c["rim"],bracket*active*(.41+.18*go+.11*buzz)*(1-.71*release))
    # Each possible fit has a large silhouette on the chosen post.
    # The star has two detached points, the crescent a chunk missing,
    # the cross a projecting arm, and the circle a hollow core.
    size = aperture*.74
    body = np.clip((size-d)*27,0,1)
    rel = (y-centre)/max(.05,size)
    if at==0:
        body *= (abs(rel)<.39) | (abs(rel)>.63)
    elif at==1:
        body *= (rel<-.21) | v["inside"]
    elif at==2:
        body *= (abs(rel)<.38) | (~v["inside"])
    elif at==3:
        body *= abs(rel)>.32
    show = near & ((x*v["turn"]>0) | (fold==1))
    put(rgb,i,c["solid"],body*show*(.69+.55*hit)*(1-release))

    put(rgb,i,c["inside"],body*show*hit*.37*(1-release))
    if release:
        # A fit. The inside rods alone light solid. The piece accelerates
        # through the case and leaves the moving rim of its own shadow.
        double = v["count"]%3==2
        climb = v["count"]%3==0
        q = (age-(x<0)*(.58 if double else 0.))%2
        fall = .91-1.94*np.minimum(1.,(q/1.44)**2)
        if climb:
            fall = -fall
        gap = y-fall
        cut = np.clip((.34-abs(gap))*17,0,1)
        trail = v["inside"]*(abs(gap)>.41)*near
        put(rgb,i,c["solid"],trail*release*(.63+.29*low))
        put(rgb,i,c["inside"],cut*release*(.48+.52*near))
        j = v["floor"]
        spread = abs(abs(r)-(.14+1.28*(age%2/2)**2))
        put(rgb,j,c["inside"],(spread<.35)*depth*release*.73)
        put(rgb,v["corner"],c["solid"],
            (~v["diag"])*front*release*(upper==(age%2<1))*.76)
    rgb *= s.light*min(1.,.18+.82*s.togo/8)
    # Five holes, with a pale keyline on the live one. A wrong answer
    # leaves a short yellow impression in its own distinctive stencil.
    i,j,u = v["top"],v["slot"],v["pos"]
    here = j==at
    cut = v["die"]
    put(rgb,i,c["rim"],cut*(~here)*(.32+.37*v["echo"][j]+.10*go)*s.hero_light)
    put(rgb,i,c["solid"],here*(abs(u)<.44)*(.78+.32*hit)*s.hero_light)
    put(rgb,i,c["inside"],here*cut*(.45+.64*hit)*s.hero_light)
    rgb *= min(1.,.17+3.7*f.energy)
