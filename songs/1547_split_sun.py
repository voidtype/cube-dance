"""Half a sun leans against the mirrored ceiling. The lead burns a notch into
the silver and lights its twin. Yellow vapour pools below, cut by a cold slit
in the breakdown. When the drums land the mirror swings down, throwing one half
into sunrise and one into sunset. The next hinge is vertical and the last one
keeps turning, flinging both halves from ceiling to floor. Bass drags shadows
through the fog, kicks fan out rays and the snare knocks the glass sideways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Sun - 2009", "artist": "Phetsta, ShockOne", "bpm": 175.0, "seconds": 320}
SWATCHES = {"sun": "#ff3600", "lemon": "#ffec08", "glass": "#66ceff",
            "flare": "#fff6c6", "mist": "#e69300"}
KNOBS = {"Arc": Knob(1.,.38,1.55), "Mist": Knob(1.,.18,1.55)}
PADS = {"Fold": Pad("fire","glass"), "Twin": Pad("hold","lemon")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    face = np.flatnonzero(z>.745)
    mist = np.flatnonzero((z<.74)&~cube.corners)
    # The two chords seen edge-on through the glass belong to separate images.
    inside = (abs(x[face])+abs(y[face])<1.76) & (z[face]<.89)
    return dict(score=Score(), h=Hero("lead",335,1150), face=face, x=x[face], y=y[face],
                inner=inside,
                fog=(mist, x[mist], y[mist], z[mist], cube.posts[mist],
                     np.where(abs(x[mist])<abs(z[mist]),x[mist],z[mist])),
                age=99., beat=0, clock=0., sweep=0., shift=0., low=0.,
                kick=9., snap=9., note=9., pitch=.5, flip=1, lean=1, act=0, hinge=0.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("lead",335,1150), age=99., beat=0, sweep=0., shift=0.,
                 low=0., kick=9., snap=9., note=9., pitch=.5, flip=1, lean=1, act=0, hinge=0.)
    h = v["h"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        v.update(age=0., beat=0, act=s.drops, sweep=0., hinge=1.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                           for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    elif e.beat:
        v["beat"] += 1
    v["age"] = 0. if f.pad["Fold"].pressed else v["age"]+dt
    age = v["age"]
    n = v["beat"]
    act = (v["act"]-1)%3 if v["act"] else 0
    open_wide = min(1.,max(0.,(11-age)*.5))
    go = max(s.drive,open_wide)
    v["clock"] += dt
    t = v["clock"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.17))
    low = v["low"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["lean"] *= -1
    k,r = v["kick"],v["snap"]
    kick,snap = max(0.,1-k/1.23),max(0.,1-r/1.06)
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.33):
        v.update(pitch=h.pitch,note=0.,flip=-v["flip"])
    glint = max(h.level,np.exp(-v["note"]/.46))
    target = max(open_wide, float(f.pad["Twin"].held), s.storm*go if v["act"] else 0.)
    v["hinge"] += (target-v["hinge"])*(1-np.exp(-dt/(.22 if target>.5 else 2.4)))
    opened = v["hinge"]
    pace = (.055+.17*go+.10*low+.18*kick)*f.knob["Arc"]
    v["sweep"] += dt*pace*(-1 if n//16%2 else 1)
    v["shift"] += dt*(.19+.57*low)*(-1 if n//8%2 else 1)
    spin = v["sweep"]
    # Seen from the audience, the reflection rotates twice as far as its mirror.
    # Start with the two halves touching at noon, then scissors open to 180 degrees.
    sweep = .52*np.sin(spin)+.17*np.sin(t*.32)
    split = min(1.,.095+age/2.35)
    fold = (1-(1-split)**2)*opened
    lean = .27*snap*v["lean"]*go
    if act==0:
        axis = sweep+fold*(1.36+.48*np.sin(spin*.82))
    elif act==1:
        axis = sweep+fold*(2.92+.53*np.cos(spin))
    else:
        axis = sweep+fold*(spin*1.82+1.5)
    axis += lean
    opening = .29+fold*(1.27+.24*np.sin(spin*1.44))
    if n//32%2:
        opening += .41*np.sin(spin*1.33)*fold
    i,x,y = v["face"],v["x"],v["y"]
    orange = np.zeros_like(x)
    lemon = np.zeros_like(x)
    white = np.zeros_like(x)
    glass = np.zeros_like(x)
    # Cut a luminous disc on each side of the hinge. The dark stripe between
    # the halves is the flat back of each semicircle. Pitch moves the hot spot.
    for side in (-1,1):
        a = axis+side*opening
        sa,ca = np.sin(a),np.cos(a)
        u = x*sa+y*ca
        across = (x*ca-y*sa)*side
        dx = across-.14
        radius = .593+.10*low+.17*open_wide+.08*glint
        d = np.sqrt((u-.97)**2+dx*dx)
        half = (across>-.18-.24*fold)&(d<radius)
        rim = half & (d>radius-.11)
        body = half & ~rim
        reflection = v["inner"] if side<0 else ~v["inner"]
        weight = (.62+.31*go+.14*open_wide)*(.71+.29*reflection)
        if side>0:
            orange += body*weight
            lemon += rim*.96
        else:
            lemon += body*weight
            orange += rim*.96
        # Each note strikes one half first, then comes back off the other.
        echo = glint if side==v["flip"] else max(0.,1-abs(v["note"]-.29)*3)
        focus = .08+.48*v["pitch"]-.21*fold
        slit = abs(across-focus)
        white += (slit<.07+.085*echo)*(u>.52)*(.35+.98*echo)
        # The kick ejects a clean crescent from each limb.
        ring = abs(d-radius-.11-1.07*k)
        orange += (ring<.117)*kick*go*(across>-.26)
    # Snare catches the silver edge, shearing the moving suns. When quiet
    # the mirror settles into a single slit across both front uprights.
    line = x*np.cos(axis)-y*np.sin(axis)
    dist = abs(line-.43*fold*np.sin(spin*1.38))
    glass += (dist<.065+.15*snap)*(.35+.65*snap)*go
    if s.calm>3:
        glass += (abs(y-.12*np.sin(t*.49))<.092)*.73
    if age<2.45:
        # A silver blade traverses the posts as the glass pivots down.
        blade = abs(y-.92+1.84*min(1.,age/2.24)+x*.28*v["lean"])
        glass += (blade<.34)*(.95-.14*age)
        glass += (dist<.19)*(.79-.2*age)
        np.minimum(glass,1.,out=glass)
    # A dark notch around the lead stops the two colours bleaching together.
    dim = s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    power = dim*(1-.75*np.minimum(1.,white))*(1-.91*glass)
    for b in range(3):
        rgb[i,b] = ((orange*c["sun"][b]+lemon*c["lemon"][b])*power
                    +glass*c["glass"][b]*dim+white*c["flare"][b]*s.hero_light)
    # Mist breaks into broad banks on the depth rails. Bass pushes their
    # shadows forward, and a kick throws up a second, higher reflection.
    j,X,Y,Z,post,along = v["fog"]
    fog = np.sin(4.3*along+v["shift"]+1.41*X+Y)
    bank = (~post)&(fog>.79-.21*low)&((Y<0)|(open_wide>.2))
    mist = bank*(.27+.34*low+.17*open_wide)*f.knob["Mist"]
    ray = abs(along-.72+1.67*k)
    mist += (~post)*(ray<.18)*(Y>0)*kick*go
    sunset = .67*np.sin(axis+X*opening)
    echo = post*(abs(Y-sunset)<.116+.108*low)*(.29+.45*go)
    blade = (abs(Z-.78+1.66*r)<.21)*(X*v["lean"]>0)*snap*go
    for b in range(3):
        rgb[j,b] = (mist*c["mist"][b]+echo*c["sun"][b]+blade*c["glass"][b])*dim
    rgb *= min(1.,.21+3*f.energy)
