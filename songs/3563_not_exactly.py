"""Not Exactly. A wasp and a hoverfly trying to pass as its reflection.
The synth stabs pin the real one to new points on the frame. The copy gets
there late, wobbles, and has one stripe too few. A passing shadow stills both.
On the drop the wasp draws an orange sting and the copy shoots away, leaving
hollow stripes at the scene. Next time it doubles back, then the two trade places."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Not Exactly", "artist": "deadmau5", "bpm": 128.0, "seconds": 555}
SWATCHES = {"lemon": "#ffe200", "sting": "#ff5100", "wing": "#94c6ff", "eye": "#fffad6"}
KNOBS = {"dart": Knob(1.,.35,1.6), "feelers": Knob(1.,.45,1.5)}
PADS = {"sting": Pad("fire","sting"), "impostor": Pad("toggle","lemon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Along the front and rear picture frames, in edge lengths. Give
    # corner lacing a continuous position too, so a stripe can straddle it.
    u,v = x/(np.maximum(abs(x),abs(y))+.0001),y/(np.maximum(abs(x),abs(y))+.0001)
    path = np.where(v>=abs(u),.5+.5*u,np.where(u>=abs(v),1.5-.5*v,
                    np.where(-v>=abs(u),2.5-.5*u,3.5+.5*v)))
    side = cube.rails & (abs(z)<.8)
    return dict(hero=Hero("lead",275,490), score=Score(),x=x,y=y,z=z,
                frame=np.flatnonzero(~side & (z>0)), far=np.flatnonzero(~side & (z<0)),
                sides=np.flatnonzero(side), path=path.astype(np.float32),
                feather=((abs(x)>.95) | (abs(y)>.95)) & ~cube.diagonals,
                clock=0.,age=99.,kick=9.,snap=9.,note=9.,pitch=.45,
                lead=0., copy=0.,aim=0.,delay=0.,echo=0.,start=0,step=0,move=0.,wing=0.,
                low=0.,drop=0,escaped=1.8)


def signed(u):
    return u-4*np.rint(u*.25)


def add(rgb,i,col,f):
    j = np.flatnonzero(f>.008)
    rgb[i[j]] += col*f[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,490),age=99.,note=9.,kick=9.,snap=9.,lead=0.,copy=0.,
                 aim=0.,delay=0.,echo=0.,step=0,move=0.,start=0,drop=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(start=e.beats,drop=s.drops,step=0)
        if f.track and getattr(f.track,"phrases",None):
            p = f.track.phrases
            v["drop"] = max(s.drops,sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                                         for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.3*s.span))
    if s.drop or f.pad["sting"].pressed:
        v.update(age=0.,escaped=v["copy"]+2)
    else:
        v["age"] += b
    t,k,r = v["age"],v["kick"],v["snap"]
    rush = np.clip((11-t)/3,0,1)
    go = max(s.drive,rush)
    n = e.beats-v["start"]
    scene = (s.scene+2*v["drop"])%6
    mirror = n//8%2
    way = -1 if n//16%2 else 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,e.air*3.6)*max(0.,1-abs(phase-.52)*4.6)
    v["wing"] += b*(.26+1.8*e.air+.7*low)
    # Long still hovers, then a very short move, the imitation late enough to see.
    v["note"] += b
    shadow = (s.togo<5 and s.since>12) or (n%32 in (30,31) and t>16)
    fresh = h.note or h.on and abs(v["pitch"]-h.pitch)>.18 and v["note"]>.24
    if fresh:
        v.update(pitch=h.pitch,note=0.,step=v["step"]+1)
    if not shadow and (fresh or (e.beat and (n%8==0 or (n%4==0 and v["note"]>1.35)))):
        old = v["aim"]
        stride = (.16+.29*v["pitch"])*f.knob["dart"]*(.48+.52*go)
        if scene in (0,3):
            v["aim"] = round(old)+stride*(1 if v["step"]%2 else -1)
        elif scene in (1,4):
            v["aim"] = round(old*2)*.5+way*stride
        else:
            v["aim"] = old + way*stride*(1 if v["step"]%3 else -.65)
        if e.beat and n%8==0:
            v["aim"] = round(old)+way*(1. if scene in (0,3) else .5)
        v["delay"] = .16
    if v["delay"]>0:
        v["delay"] -= b
        if v["delay"]<=0:
            v["echo"] = v["aim"]
    if not shadow:
        v["lead"] += (v["aim"]-v["lead"])*(1-np.exp(-b/.055))
        v["move"] += ((v["echo"]-v["copy"])*112-v["move"]*14)*min(.055,b)
        v["copy"] += v["move"]*min(.055,b)
    wobble = .032*np.sin(v["clock"]*4.6)*(not shadow)
    dart = min(1.,t/1.35)
    flight = (1-(1-dart)**3)*np.clip((8-t)/3,0,1)
    if v["drop"]==2:
        flight *= np.cos(t*1.12)
    left = v["lead"]+(.5 if f.pad["impostor"].active else 0.)
    right = v["copy"]+2+wobble+flight*(1.15 if v["drop"]!=3 else -1.84)
    if v["drop"]>=3:
        left += 1.84*flight
    x,y,z = v["x"],v["y"],v["z"]
    # Four wingbeats along the depth rods. Kicks snap the lower pair out,
    # the hats flick the upper tips. Bass changes the spacing of the veins.
    i = v["sides"]
    a = .5*(1-z[i])
    upper = y[i]>0
    side = np.sign(x[i])
    d = np.where(upper,a,1-a if mirror else a)
    spread = .25+.34*low+.13*go+.13*np.sin(v["wing"]*2.6+side)
    vein = (d*(3.8-1.65*low)+side*.12*np.sin(v["wing"]*3))%1
    add(rgb,i,c["wing"],(d<spread)*(vein<.26)*(.11+.27*go+.31*hat))
    add(rgb,i,c["lemon"],(abs(d-.13-.86*k)<.19)*(~upper)*max(0.,1-k)*go)
    add(rgb,i,c["eye"],(abs(d-spread)<.084)*upper*hat*.86)
    # A rear impression, broken up by the offbeat. Claps release a pair
    # of arcs that pass through the gap between the two insects at the front.
    i = v["far"]
    q = signed(v["path"][i]-left)
    u = abs(abs(q)-1.)
    count = 4 if scene%2 else 3
    add(rgb,i,c["lemon"],(u<.05+.18*low+.25*rush)*((u*count)%1<.44)*go*(.23+.31*rush))
    add(rgb,i,c["sting"],(abs(u-min(.98,.18+1.12*k))<.072)*max(0.,1-k)*go*.65)
    i = v["frame"]
    p = v["path"][i]
    gap = abs(signed(p-left))
    arc = abs(gap-1.)
    add(rgb,i,c["wing"],(abs(arc-.88*min(1.,r))<.088)*go*max(0.,1-r)*.86)
    if rush:
        trail = abs(signed(p-v["escaped"]))
        add(rgb,i,c["lemon"],(trail<.44)*((trail%.154)<.062)*rush*.85)
    # Pass of the bird's shadow before everything springs free.
    dim = np.clip(s.togo/8,0,1) if s.since>10 else 1.
    rgb *= s.light*(.2+.8*dim)*(.42 if shadow else 1.)
    for fake,centre in enumerate((left,right)):
        direction = way*(1 if not fake or scene not in (1,3,5) else -1)
        u = signed(p-centre)*direction
        eye = .29 if fake else .32
        power = (.64+.35*go) if not fake else (.58+.35*go)
        body = (u>-.39)&(u<.21)
        stripes = ((u+.39)*(5 if fake else 6.66667))%1
        # Hard black bars cut through even the old, abandoned stripes.
        rgb[i[body]] *= .065
        add(rgb,i,c["lemon"],body*(stripes<.61)*power)
        iris = abs(u-eye)
        call = max(np.exp(-v["note"]/.32),.68*h.level)
        add(rgb,i,c["eye"],(iris<(.115 if fake else .082))*(iris>.022)*(.53+.54*call))
        wing = abs(u+.03-.095*np.sin(v["wing"]*3+fake))
        add(rgb,i,c["wing"],(wing<.13+.12*hat)*v["feather"][i]*(.16+.4*hat+.18*call)*(stripes<.59))
        feel = abs(u-eye-.14-.22*call*f.knob["feelers"])
        add(rgb,i,c["eye"],(feel<.048+.05*call)*(.24+.62*call))
        if not fake:
            length = .045+.07*low+.85*rush+.18*e.thump*go
            shaft = -u-.45
            add(rgb,i,c["sting"],(shaft>0)*(shaft<length)*((shaft<length*.35) | v["feather"][i])*(.58+.68*rush)*go)
            add(rgb,i,c["eye"],(abs(shaft-length)<.032)*go)
    rgb *= min(1.,.17+3*f.energy)*s.hero_light*(.32+.68*dim)
