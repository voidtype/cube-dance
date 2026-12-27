"""Six panes of frost, seen edge on. A synth gasp halves the air between a
pair of walls, then the next pair, until the narrow seam turns white.
The kick bows the base and the snare spiderwebs two opposite corners.
Only the roof blows out. One lilac breath escapes up all four posts,
then the next rupture sends staggered jets through the missing ceiling.
In the long quiet coda the panes drift apart, with one last breath between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Suffocation", "artist": "Crystal Castles", "bpm": 120.61, "seconds": 240}
SWATCHES = {"frost": "#2780ff", "glass": "#7cdfff", "seam": "#edfbff",
            "breath": "#c46bff", "bruise": "#5825d9"}
KNOBS = {"pressure": Knob(1., .45, 1.6), "draught": Knob(1., .5, 1.6)}
PADS = {"gasp": Pad("fire", "seam"), "vent": Pad("hold", "breath")}


def setup(cube):
    p = (cube.xyz / 1.3).astype(np.float32)
    i = np.flatnonzero(cube.edges)
    axis = np.argmin(abs(p[i]),axis=1)
    u = p[i,axis]
    x, y, z = p[i].T
    corner = np.flatnonzero(cube.corners)
    a,b,d = p[corner].T
    return dict(hero=Hero("lead",345,910), score=Score(), i=i, axis=axis, u=u,
                x=x, y=y, z=z, post=axis==1, roof=(y>.78)&(axis!=1),
                close=np.where(z>.78,1.,np.where(axis==2,.47,.15)).astype(np.float32),
                corner=corner, cross=cube.diagonals[corner], pair=(a*b>0), high=b>0, front=d>0,
                lane=(np.sum(abs(p[i]),axis=1)-abs(u)>1.88),
                gaps=np.full(3,.73), target=np.full(3,.73), hit=np.zeros(3),
                count=0, start=0, elapsed=0., age=9., pitch=.5, strike=9., snap=9.,
                side=False, pressure=0., open=0., second=False, rupture=False)


def paint(rgb, i, tone, light):
    j = np.flatnonzero(light>.006)
    rgb[i[j]] += light[j,None]*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",345,910), count=0, start=0, age=9., strike=9.,
                 snap=9., pressure=0., open=0., second=False, rupture=False)
        v["gaps"][:],v["target"][:],v["hit"][:] = .73,.73,0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        # The opening chorus is already under pressure. Count actual returns
        # from a verse, so cueing up the last chorus still plays the double jet.
        second = s.drops>=2
        if f.track and f.track.phrase:
            ph = f.track.phrases
            returns = sum(j>0 and ph[j-1].kind!="chorus" and part.kind=="chorus"
                         and part.time<=(f.track.elapsed or 0)+.5*s.span for j,part in enumerate(ph))
            second = returns>=2
            v["rupture"] = returns>0
        else:
            v["rupture"] = True
        v.update(start=e.beats, second=second, count=0, open=float(v["rupture"]))
        v["target"][:],v["gaps"][:],v["hit"][:] = .53,.115,.95
    n = e.beats-v["start"]
    swap, linked, act = n//8%2,n//16%2,s.scene%3
    blast = min(1.,max(0.,(10-s.since)*.5)) if v["rupture"] else 0.
    go = max(s.drive,blast)
    v["elapsed"] += dt
    v["age"] += dt
    v["strike"] = 0. if e.kick or s.drop else v["strike"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["side"] = not v["side"]
    k, snap = v["strike"], v["snap"]
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-dt/.16))
    bass = v["pressure"]
    v["hit"] *= np.exp(-dt/.44)
    # A gulp, with independent catches on the three axes. Every fourth
    # catch lets one pair refill. In the build all six move together.
    squeeze = min(1.,max(0.,1-s.togo/16))
    if h.note or (h.on and abs(v["pitch"]-h.pitch)>.21 and v["age"]>.38) or f.pad["gasp"].pressed:
        v.update(age=0., pitch=h.pitch, count=v["count"]+1)
        j = (v["count"]+act+swap)%3
        use = [j,(j+1)%3] if not linked else [0,1,2]
        if squeeze>.38 or f.pad["gasp"].pressed:
            use = [0,1,2]
        for axis in use:
            v["target"][axis] = v["target"][axis]*.5 if v["target"][axis]>.11 or squeeze>.2 else .72
            v["hit"][axis] = 1.
    if v["age"]>1.6 or s.calm>5:
        v["target"] += (.70-v["target"])*(1-np.exp(-dt/3))
    v["gaps"] += (v["target"]-v["gaps"])*(1-np.exp(-dt/.123))
    hole = max(blast, float(f.pad["vent"].held), s.storm*.64 if v["rupture"] and go>.53 and s.storm>.66 else 0.)
    v["open"] += (hole-v["open"])*(1-np.exp(-dt/(.16 if hole else 1.4)))
    vent = v["open"]
    i,u,axis = v["i"],v["u"],v["axis"]
    x,y,z,post,roof = v["x"],v["y"],v["z"],v["post"],v["roof"]
    front = v["close"]
    t = v["elapsed"]
    # Project each pair onto the four edges it cuts. Bass pressure bows
    # the inner tubes more than the outer ones and pushes the sheets together.
    drift = np.sin(t*.55+axis*2.1)*(.025+.16*(1-go))
    center = drift + .095*np.sin(t*1.6)*x*swap*go
    bow = (.08+.10*v["lane"])*bass*go
    gap = .07+v["gaps"][axis]*(1-.94*squeeze)/f.knob["pressure"]
    gap = np.clip(gap-bow+.055*linked,.072,.70)
    gap += (y<-.8)*~post*.26*max(0.,1-2.2*k)
    q = u-center
    distance = abs(q)-gap
    hit = v["hit"][axis]
    wide = .069+.031*go+.026*hit+.019*bass
    thickness = np.clip((wide-abs(distance))*45,0,1)
    force = np.where((z<.76)&v["lane"],.18,1.)*(.42+.46*go+.19*hit)*front*(1.-vent*(roof|((q>0)&post)))
    paint(rgb,i,c["frost"], thickness*force)
    paint(rgb,i,c["glass"], (abs(distance+.025)<.030)*force*(.44+.53*hit))
    # A sudden compression strikes the inner lip of the front sheets.
    seam = (abs(q)<.072+.065*hit)*(gap<.23)
    paint(rgb,i,c["seam"], seam*force*(.28+.62*hit+.13*h.level))
    # Kick against the floor and clap fractures travelling in from two corners.
    foot = (y<-.78)&~post
    piston = abs(abs(u)-.72*min(1.,1.85*k))
    paint(rgb,i,c["glass"], foot*(piston<.17)*max(0.,1.-k)*front*(.3+.7*go))
    crack = abs(abs(u)-(.82-1.26*snap))<.09
    paint(rgb,i,c["frost"], crack*(~roof)*(x*y>0 if v["side"] else x*y<0)*front*go*max(0.,1.-snap))
    j = v["corner"]
    pair = v["pair"]==v["side"]
    near = np.where(v["front"],1.,.12)*(.24+.76*go)
    paint(rgb,j,c["glass"],pair*v["cross"]*near*max(0.,1.-snap))
    paint(rgb,j,c["frost"],(~v["cross"])*(~v["high"])*near*(.045+.76*e.thump))
    paint(rgb,j,c["glass"],(~pair)*v["cross"]*near*e.air*max(0.,1.-5*abs(f.audio.beat-.5)))

    # Only the lid breaks. Outflow rises in distinct plugs of lavender air.
    if vent>.02:
        clock = s.since if s.since<90 else t
        lag = (.42*(x>0)+.23*(z<0)) if v["second"] else 0.
        if not blast and swap:
            lag = lag+.45*(x<0)
        cycle = (clock*(1.18 if v["second"] else .82)*f.knob["draught"]-lag)%1.
        stream = (cycle*2.65-.74)-y
        speed = np.clip(1-stream/1.04,0,1)*(stream>0)
        power = vent*(.33+.67*front)
        paint(rgb,i,c["bruise"],post*speed*power)
        paint(rgb,i,c["breath"],post*speed**2*power*1.25)
        slit = min(.78,.18+.36*blast+.20*bass+.17*e.thump)
        lip = abs(u)-slit
        paint(rgb,i,c["breath"],roof*(abs(lip)<.175)*power)
        paint(rgb,i,c["bruise"],roof*(lip>.175)*v["lane"]*power*.68)
        paint(rgb,j,c["breath"],v["high"]*(v["cross"]|pair)*near*vent*(.66+.38*h.level))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.21*h.shine)
    # Leave just the air on the dark side of each sheet on a held note.
    breath = max(np.exp(-v["age"]/.4), h.level)
    rim = (abs(distance+.061)<.042)&(z>.77)&~roof
    paint(rgb,i,c["seam"],rim*(.16+.79*breath)*s.hero_light*(1-.52*squeeze))
    rgb *= min(1.,.19+3.6*f.energy)
