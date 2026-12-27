"""Turn Up The Love. Two pirate stations on one radio. The voice moves a
raspberry needle, the high riff a lemonade one. Their aerials beat against
each other until both tune to the same station. On the drop a white centre
broadcasts in both colours. Then stereo, then repeaters, then a call back
from every receiver to the one station at the front."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Turn Up The Love", "artist": "Far East Movement, Cover Drive",
        "bpm": 124.0, "seconds": 197}
SWATCHES = {"fm": "#ff0067", "am": "#ffdc00", "dial": "#fff4dc", "static": "#bc0033"}
KNOBS = {"tune": Knob(0., -.55, .55), "bandwidth": Knob(1., .6, 1.6)}
PADS = {"simulcast": Pad("fire", "dial"), "swap": Pad("toggle", "am")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Antennas wrap over the lip of the roof. A wave keeps its shape as
    # it goes round the corner and down to the speakers.
    front = z>.8
    top = cube.rails & (y>0)
    post = cube.posts
    face = np.flatnonzero(top & front)
    aerial = np.flatnonzero(post | (top & ~front & (z>-.78)))
    length = np.where(post,1-y+np.where(front,0.,1.85),1-z)
    return dict(score=Score(),voice=Hero("voice",325,665),riff=Hero("lead",735,1110),
                x=x,y=y,z=z,near=front,side=x>0,face=face,aerial=aerial,
                d=length[aerial],pole=post[aerial],joint=np.flatnonzero(cube.corners),
                speaker=np.flatnonzero(cube.rails & (y<0)),diag=cube.diagonals,
                ticks=np.cos(x[face]*34)>.38,
                speed=np.array([.48,.66]),phase=np.zeros(2),buzz=np.full(2,9.),
                pitch=np.array([.4,.55]),target=np.array([-.42,.44]),pos=np.array([-.42,.44]),
                time=0.,kick=9.,snap=9.,age=99.,show=0,start=0,low=0.,hot=0,flip=0)


def add(rgb, i, colour, a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += colour*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",325,665),riff=Hero("lead",735,1110),
                 time=0.,kick=9.,snap=9.,age=99.,show=0,start=0,low=0.,hot=0,flip=0)
        v["phase"][:] = 0.
        v["buzz"][:] = 9.
        v["pos"][:] = v["target"][:] = [-.42,.44]
        v["pitch"][:] = [.4,.55]
        v["speed"][:] = [.48,.66]
    voice, riff = v["voice"],v["riff"]
    s = v["score"].follow(f,voice)
    e,dt = s.ear,f.dt/s.span
    riff.hear(f.audio,e,f.dt,s.span)
    v["time"] += dt
    v["age"] += dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["buzz"] += dt
    if e.snap:
        v["flip"] ^= 1
    if s.drop or f.pad["simulcast"].pressed:
        v.update(age=0.,start=e.beats,show=v["show"]+1,kick=0.,snap=0.)
        if s.drop and f.track and f.track.phrase:
            v["show"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
        v["phase"][:] = 0.
        v["pos"][:] = 0.
    n,age = e.beats-v["start"],v["age"]
    k,slap = v["kick"],v["snap"]
    scene = (s.scene+v["show"])%4
    answer, stereo = n//8%2,n//16%2
    lock = max(0.,min(1.,(11-age)/3))
    go = max(lock,s.drive)
    swap = bool(answer)^f.pad["swap"].active
    colours = (c["am"],c["fm"]) if swap else (c["fm"],c["am"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.12))
    low = v["low"]
    strength = []
    # Detents are matched to the scale. Repeated syllables on a single
    # pitch toggle between adjacent marks. The two voices tune separately.
    for m,h in enumerate((voice,riff)):
        if h.note or (h.on and v["buzz"][m]>.25 and abs(h.pitch-v["pitch"][m])>.16):
            v["hot"] = m
            v["buzz"][m],v["pitch"][m] = 0.,h.pitch
            stop = (1+round(3*h.pitch))*.181
            if abs(abs(v["target"][m])-stop)<.08:
                stop += .181 if stop<.55 else -.181
            v["target"][m] = (2*m-1)*stop
            v["speed"][m] = .35+.38*h.pitch+.12*m
            v["phase"][m] += .14*(1-lock)
        strength.append(max(h.level,np.exp(-v["buzz"][m]/.44)))
    rate = -.90 if v["show"]==4 else .75 if v["show"]==2 else 1.
    v["phase"] += dt*(v["speed"]*(.64+.53*go)*(1-lock)+rate*lock)
    centre = f.knob["tune"]+.10*(v["pitch"][v["hot"]]-.5)
    focus = max(lock,.74*e.lift)
    goal = np.clip(centre+v["target"]*(1-focus),-.73,.73)
    v["pos"] += (goal-v["pos"])*(1-np.exp(-dt/.078))
    # Two interleaved wave trains. The bass opens the red bands, and
    # the high notes set the other wavelength. No rear copy in the breaks.
    i,d = v["aerial"],v["d"]
    side = v["side"][i]
    rear = v["pole"] & (~v["near"][i])
    depth = np.where(rear,.45*go*(stereo or lock or scene==3),np.where(v["pole"],1.,.6))
    if stereo or (lock and v["show"]==2):
        d = np.where(side,2.-d,d)
    if scene==2 and not lock:
        d = abs(d-.95)
    if scene==3:
        d = d+.20*np.sin(.78*v["time"]+3*v["x"][i])
    for m,col in enumerate(colours):
        period = .96-.24*(1-v["pitch"][m])*(1-lock)
        phase = v["phase"][m]
        field = d/period-phase+.5*m*lock
        if lock and v["show"]==3:
            field += .25*rear
        gap = np.abs(field-np.rint(field))
        width = (.098+.064*low+.068*strength[m]+.012*lock)*f.knob["bandwidth"]
        ring = np.clip((width-gap)*26+.4,0,1)
        gain = np.where(side==m,1.,lock)*(.56+.37*go+.19*lock)*depth
        add(rgb,i,col,ring*gain)
        add(rgb,i,c["dial"],(gap<.046)*gain*strength[m]*.67)
    # Kick cones expand along the lower rails. Bass moves a second rim
    # behind each cone. The clap throws the station ID up both antennae.
    j = v["speaker"]
    x,z = v["x"][j],v["z"][j]
    along = np.where(abs(z)>.8,abs(x),1.67-z)
    cone = abs(along-.12-2.8*min(1.,k))
    rim = abs(along-.15-1.32*low)
    echo = np.where(z>-.78,1.,.32*go*stereo)
    for m,col in enumerate(colours):
        half = (v["side"][j]==m)*echo
        add(rgb,j,col,half*((cone<.36)*max(0.,1.-k)*(.6+.67*go)+(rim<.21)*(.37+.52*low)*go))
    add(rgb,j,c["dial"],(cone<.10)*max(0.,1-1.3*k)*echo)
    trail = abs(v["y"][i]+.8-min(2.,slap*3.3))
    add(rgb,i,colours[v["flip"]],(trail<.27)*v["pole"]*depth*max(0.,1-slap)*(.6+.45*go))
    j = v["joint"]
    high = v["y"][j]>0
    air = min(1.,3.5*e.air)*max(0.,1-abs(f.audio.beat-.5)*5)
    blink = np.where(high, .76*air+.23*e.crack, .82*e.thump)
    add(rgb,j,c["dial"],v["diag"][j]*blink*v["near"][j])
    add(rgb,j,colours[v["hot"]],(~v["diag"][j])*lock*(v["near"][j] | (v["show"]>=3))*high)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))*(1-.15*max(strength))
    # The shared radio scale. A band grows outwards from the centre as
    # the stations lock. On the next call the pointer splits off again.
    i = v["face"]
    x = v["x"][i]
    signal = s.hero_light*(.42+.58*min(1.,max(0.,s.togo/5)))
    add(rgb,i,c["static"],v["ticks"]*(.46+.48*go)*signal)
    for m,col in enumerate(colours):
        gap = abs(x-v["pos"][m])
        pointer = gap<.115+.10*strength[m]
        call = (abs(x-centre)<.27+.47*max(strength))*(v["side"][i]==m)
        add(rgb,i,col,(pointer*(.65+.51*strength[m])+call*lock)*signal)
        add(rgb,i,c["dial"],(gap<.048+.047*strength[m]+.063*lock)*signal*(.6+.62*strength[m]))
    add(rgb,i,c["dial"],(abs(x-centre)<.115)*lock*signal)
    rgb *= min(1.,.20+3.8*f.energy)
