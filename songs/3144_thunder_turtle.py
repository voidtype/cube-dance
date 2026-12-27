"""The singer hauls up an ash broom handle with a snapping turtle attached.
The amber eye rides with the wood however hard it shakes. At the thunderclap
the beak parts for an instant, then snaps the handle. Splinters fly and the
long end swings away. Next storm the loose half falls back on the turtle."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Never Let You Go - SpectraSoul Remix", "artist": "Rudimental/SpectraSoul", "bpm": 172.0, "seconds": 275}
SWATCHES = {"ash": "#ffcb83", "mud": "#b6430b", "eye": "#ffde00", "shell": "#04858a",
            "storm": "#006fff", "arc": "#b4edff"}
KNOBS = {"Haul": Knob(1., .35, 1.8), "Shell": Knob(1., .55, 1.45)}
PADS = {"Thunder": Pad("fire", "arc"), "Hang": Pad("hold", "eye")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    # Unfold the crowd's frame, starting at the bottom left. The head and
    # handle can turn a corner without changing length or jumping a gap.
    i = np.flatnonzero(z>.97)
    u,v = x[i],y[i]
    r = np.maximum(abs(u),abs(v))
    road = np.where(abs(u)>abs(v), np.where(u<0,1+v/r,5-v/r),
                    np.where(v>0,3+u/r,7-u/r))
    j = np.flatnonzero((abs(z)<=1.) & (abs(x)>.98) & (abs(y)>.98))
    bank = np.sign(x[j]*y[j])
    return dict(hero=Hero("voice",300,740), score=Score(), front=i, road=road,
                outside=(r>1.16), face=(z[i]>1.17), d=1.-z[j], rails=j, bank=bank,
                x=x, y=y, z=z, noise=cube.rng.random(cube.n).astype(np.float32),
                t=0., hold=.1, goal=.1, tug=0., spin=0., knock=9., snap=9., bolt=99.,
                storm=0, start=0, side=1, low=0., loose=0., pitch=.3, step=0)


def mark(rgb,i,col,a):
    lit = np.flatnonzero(a>.008)
    rgb[i[lit]] += col*a[lit,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",300,740), hold=.1, goal=.1, tug=0., spin=0., knock=9.,
                 snap=9., bolt=99., storm=0, start=0, step=0, low=0., loose=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    if s.drop:
        v.update(storm=s.drops, start=e.beats)
        if f.track and f.track.phrase:
            v["storm"] = max(s.drops,sum(p.kind=="chorus" and (not m or f.track.phrases[m-1].kind!="chorus")
                              for m,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.07))
    if s.drop or f.pad["Thunder"].pressed:
        v.update(bolt=0., tug=1., knock=0., snap=0.)
    else:
        v["bolt"] += dt
    v["knock"] = 0. if e.kick else v["knock"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["side"] *= -1
    b,k,a = v["bolt"], v["knock"], v["snap"]
    t,n = v["t"], e.beats-v["start"]
    storm = v["storm"]
    answer = storm%2 == 0 and storm>0
    flash = max(0.,min(1.,(10-b)*.5))
    go = max(flash,s.drive)
    # The singer pulls the whole weight one hand higher with each syllable.
    # In the gaps it slips, then hangs from the crook of the nearest corner.
    if h.note:
        v["step"] += 1
        v.update(tug=1.,pitch=h.pitch)
    v["tug"] *= np.exp(-dt/.68)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.24))
    low, tug = v["low"],v["tug"]
    if not f.pad["Hang"].held:
        if h.note:
            v["goal"] = min(2.35,v["goal"]+(.28+.58*h.pitch)*f.knob["Haul"])
        v["goal"] = max(.05,v["goal"]-dt*(.08+.24*(not h.on)))
        v["hold"] += (v["goal"]-v["hold"])*(1-np.exp(-dt/.46))
        v["spin"] += dt*(.44+.85*go+.46*e.lift)
    lean = (.15+.24*go)*np.sin(v["spin"])+.31*max(0.,1-k)**2
    home = (0.,1.85,4.,5.95)[(s.scene+storm)%4]
    if n//16%2:
        home += .84
    v["loose"] += ((home-v["loose"]+4)%8-4)*(1-np.exp(-dt/1.8))
    eye = v["loose"]+v["hold"]+lean
    # Local coordinates measured from the yellow eye towards the long end.
    way = -1 if answer else 1
    i = v["front"]
    q = (way*(v["road"]-eye)+4)%8-4
    out,face = v["outside"],v["face"]
    # One straight length. The snare sends splinters along the grain.
    part = min(1., max(0., (b-.47)*2.7))*min(1.,max(0.,(15-b)*.22))
    gap = part*(1.25+.36*np.sin(2*b))
    if answer:
        gap *= abs(np.cos(np.pi*b/4))
    length = 2.35+.47*h.level+.29*tug
    wood = (q>.18)&(q<length+gap)&((q<.67)|(q>.67+gap))
    grain = out if n//8%2 else face
    mark(rgb,i,c["ash"],wood*grain*(.51+.33*h.level+.21*flash))
    # The long end trails three little fibres where it broke.
    if part>.1:
        fibre = q-.67-gap
        mark(rgb,i,c["ash"],(fibre<0)*(fibre>-.19-.21*face)*out*.82)
    if a<1.2:
        chip = abs(q-.43-2.75*a)
        mark(rgb,i,c["arc"],(chip<.33)*(1-.73*a)*(.57+.43*go))
    # Four shell plates. Bass pushes them out, paired legs paddle on
    # alternating kicks, while the head stays firmly on the handle.
    size = (1.11+.89*low+.63*go)*f.knob["Shell"]
    u = (-q-.27)/size
    plate = (u>0)&(u<1)&((4*u)%1<.78)
    foot = abs(u-.51-.11*np.sin(t*2.4))
    mark(rgb,i,c["shell"],plate*(.69+.6*low+.24*flash))
    mark(rgb,i,c["ash"],(foot>.12)*(foot<.24)*out*(.26+.6*e.thump))
    crack = max(0.,1-abs(b-.32)/.26)
    jaw = abs(q-.12)<.46+.13*low
    mark(rgb,i,c["mud"],jaw*(1.05+.25*flash)*(1-crack*(~out)))
    if b<.63:
        mark(rgb,i,c["arc"],jaw*~out*crack)
    # Feet hit the water. A kick sends a widely spaced double ripple
    # down the side beams. A clap answers from the opposite diagonal.
    j,d = v["rails"],v["d"]
    pair = v["bank"] == v["side"]
    # The shell leaves a second, scalloped wake just under the surface.
    # As the drums come in it wraps round both sides of the cube.
    wake = d-.15*np.sin(2.6*t+v["bank"])-.36*low
    fins = (abs(wake-.38)<.21) | (abs(wake-1.16)<.16)
    mark(rgb,j,c["shell"],fins*(.13+.64*go+.28*low))
    if k<1.55:
        rim = d-1.71*k+.19*pair
        wave = (abs(rim)<.25)|((abs(rim+.54)<.10)&(n//8%2==1))
        mark(rgb,j,c["storm"],wave*go*max(0.,1.2-.66*k))
    if a<1.1:
        mark(rgb,j,c["ash"],(abs(d-.21-1.54*a)<.34)*pair*max(0.,1-a)*go)
    off = min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.5)*5)
    mark(rgb,j,c["arc"],(v["noise"][j]>.84)*off*.7)
    # A single blue-white plane tears obliquely through the front.
    # Thunder rolls away in blue folds while the two pieces bounce apart.
    if b<2.8:
        edge = v["y"]+.43*way*v["x"]+.25*v["z"]-way*(1.8-1.65*b)
        rgb += (np.clip((.49-abs(edge))*8,0,1)*min(1.,2.8-b))[:,None]*c["arc"]
    if flash:
        crest = abs(d-1-.68*np.sin(b*2.1+v["bank"]*1.4))
        mark(rgb,j,c["storm"],(crest<.46)*flash*.9)
        mark(rgb,i,c["storm"],(q>.63)*(q<.7+.36*gap)*flash*.95)
        mark(rgb,i,c["arc"],wood*~grain*flash*.61)
    rgb *= s.light*(.14+.86*max(0.,min(1.,s.togo/8)))
    # A stubborn, unblinking eye. The dark rim moves with it.
    r = abs(q)
    rgb[i[r<.315]] = 0.
    mark(rgb,i,c["eye"],(r<.165+.085*tug)*s.hero_light*1.18)
    mark(rgb,i,c["arc"],(r<.047)*face*tug*s.hero_light)
    mark(rgb,i,c["mud"],(r>.265)*(r<.34)*.78*s.hero_light)
    rgb *= min(1.,.13+3*f.energy)
