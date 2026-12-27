"""Blast Wave. A square shock tube points out at the floor. The kick drives
gas to the mouth, the bass packs it into short red bars and the clap trips
the catches. The synth scores a white fault across the front seal. At the
drop the foil tears open, two hot lips snap back, and shock diamonds form
in the jet. Each successive test tears along a different set of seams."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Blast Wave - Original Mix", "artist": "Al Bizzare", "bpm": 128.0, "seconds": 411}
SWATCHES = {"gas": "#af0019", "seal": "#ff1026", "lip": "#ff4176", "foil": "#ffe6e8"}
KNOBS = {"pressure": Knob(1.,.48,1.45), "tear": Knob(1.,.5,1.45)}
PADS = {"rupture": Pad("fire","foil"), "rotate": Pad("toggle","lip")}


def setup(cube):
    x,y,z = cube.xyz01.T*2-1
    depth = cube.rails & (abs(z)<abs(x))
    mouth = np.flatnonzero(~depth & (z>0) & cube.edges)
    pipe = np.flatnonzero(depth)
    joints = np.flatnonzero(cube.corners & (z>0))
    tail = np.flatnonzero(~depth & (z<0) & cube.edges)
    along = np.where(cube.posts,y,x)*1.17
    # Three parallel runs of each truss act like a folded strip of foil.
    ridge = np.where(cube.posts,abs(x),abs(y))>.925
    return dict(score=Score(), hero=Hero("lead",275,820), mouth=mouth, u=along[mouth],
                upright=cube.posts[mouth], sign=np.sign(np.where(cube.posts,x,y))[mouth],
                lining=ridge[mouth], pipe=pipe, depth=(z[pipe]+1)*.5,
                wall=np.sign(x[pipe]*y[pipe]), rib=ridge[pipe],
                joint=joints, cross=cube.diagonals[joints], diagonal=x[joints]*y[joints]>0,
                tail=tail, axis=along[tail], vertical=cube.posts[tail],
                last=0, test=0, age=99., pulse=9., snap=9., turn=1,
                time=0., low=0., cut=0., blade=9., tilt=1, advance=0., thrust=0.)


def stripe(u,w):
    return np.clip(.5+(w-abs(u))*39,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",275,820), last=0, test=0, age=99., pulse=9.,
                 snap=9., turn=1, time=0., low=0., cut=0., blade=9., tilt=1, advance=0., thrust=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["age"] += b
    if s.drop:
        v.update(last=e.beats, test=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["test"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.12)
    if s.drop or f.pad["rupture"].pressed:
        v.update(age=0., advance=0., thrust=0., cut=0., blade=0.)
    n, test, age = e.beats-v["last"], v["test"], v["age"]
    blow = min(1., max(0.,(12-age)/3))
    charge = min(1.,v["time"]/26) if not test else 1.
    go = max(s.drive*(.24+.76*charge),blow)
    v["pulse"] = 0. if e.kick or s.drop else v["pulse"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["turn"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.11))
    gas = min(1.,v["low"]*f.knob["pressure"])
    v["blade"] += b
    if h.note or (h.on and abs(h.pitch*1.36-.68-v["cut"])>.22 and v["blade"]>.21):
        v.update(blade=0., cut=h.pitch*1.36-.68, tilt=-v["tilt"])
    voice = max(np.exp(-v["blade"]/.32),h.level)
    fast, half = n//8%2, n//16%2
    act = (s.scene+test)%4
    opening = min(1.,max(0.,s.togo/8))
    dim = s.light*(.16+.84*opening)
    axis = bool((test%2==0) ^ half ^ f.pad["rotate"].active)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else v["pulse"]%1
    if e.kick:
        v["advance"] += .22+.41*gas
    v["thrust"] += (v["advance"]-v["thrust"])*(1-np.exp(-b/.19))
    # Slugs of gas move from the back of the tube to the four catches.
    # Each kick advances the compression bands one step. Narrow alternating
    # stripes inside the jet are offset on the inner and outer rails.
    i,z = v["pipe"],v["depth"]
    run = (1-z) if act==3 and fast else z
    thrust = stripe(run-1.45*v["pulse"]+.015,.12+.045*gas)
    teeth = (run*(2+fast)+v["rib"]*.29-v["thrust"]+.11*v["wall"])%1
    jet = (teeth<.085+.104*gas+.06*blow)*go
    banks = (v["wall"]>0) | (charge>.56)
    jet *= banks
    thrust *= banks
    rgb[i] = c["gas"]*(jet*(.86+.23*gas))[:,None]
    rgb[i] += c["seal"]*(thrust*go*np.where(v["wall"]==v["turn"],1.,.53))[:,None]
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,2*e.air)
    rgb[i] += c["foil"]*((teeth>.91)*hat*.73)[:,None]

    # Pressure gauges. A thin split between the halves is left black.
    i,u = v["tail"],v["axis"]
    pressure = .21+.46*gas
    gauge = stripe(abs(u)-pressure,.081+.066*blow)*(v["vertical"]==axis)
    rgb[i] = c["seal"]*(gauge*go*.69)[:,None]
    # The latches snap open in opposing pairs on the crack of the snare.
    i = v["joint"]
    catch = v["diagonal"] == (v["turn"]>0)
    bolt = np.where(v["cross"], .37+.48*gas, .26+.59*blow)
    rgb[i] = c["seal"]*(bolt*go*(catch | (blow>.05)))[:,None]
    rgb[i] += c["lip"]*((~catch)*v["cross"]*e.crack)[:,None]
    rgb *= dim

    # A folded membrane held at opposite sides. The other two beams show
    # the clamps, closing inward as bass pressure builds up behind the seal.
    i,u = v["mouth"],v["u"]
    side, liner = v["sign"],v["lining"]
    membrane = v["upright"]==axis
    if test>=4 and blow:
        membrane = np.ones_like(membrane)
    clamp = ~membrane
    at = .84-.52*gas+.055*side*np.sin(v["time"]*1.45)
    latch = stripe(abs(u)-at,.107+.072*go)
    if charge<1:
        latch *= (side>0) | (charge>.45)
    move = u*v["turn"]*side if fast else u*v["turn"]
    slap = stripe(move+.83-min(1.,v["snap"]*1.35)*1.66,.22)*max(0.,1-v["snap"])
    panel = c["gas"]*(latch*clamp*(.56+.6*go))[:,None]
    panel += c["lip"]*(slap*clamp*(.53+.47*go))[:,None]
    # Where the foil is still intact, two layers are tugged against each
    # other. Between drops the sharp cut recoils on each bass attack.
    notch = v["cut"]*(side if half else 1)*v["tilt"]
    recoil = .07+.38*e.thump*go
    if test and go>.45:
        recoil += (.19+.13*fast)*(.5+.5*np.sin(v["time"]*3.14+side*act))
    if blow:
        # First a single rupture, then reflected openings, with the second
        # end of the tube firing half a beat late on test three.
        lag = .45*(side<0) if test==3 else 0.
        burst = np.maximum(0.,age-lag)
        wave = np.minimum(1.,burst*1.46)
        rebound = .52+.33*np.cos(3.14159*(burst-.7))+.10*e.thump
        recoil = np.where(burst<.7, .045+.87*(1-(1-wave)**3), rebound)
        notch = notch*.22
    width = np.clip(recoil*f.knob["tear"],.045,.94)
    gap = abs(u-notch)-width
    fold = abs(gap-.066*liner)
    lip = stripe(fold,.104+.054*go+.052*blow)
    seam = stripe(gap,.04+.024*voice)
    skirt = (gap>.19)*(gap<.38+.22*gas)*(liner | (go>.5))
    if act==2:
        skirt &= (np.cos(16*gap)>.0)
    if charge<.55:
        skirt &= False
        lip *= liner | (side>0)
    panel += c["seal"]*((lip+skirt*.43)*membrane*(.69+.29*go))[:,None]
    panel += c["lip"]*(seam*membrane*(.37+.45*blow))[:,None]
    if blow and age>1.:
        exhaust = (abs(u)*3.4+liner*.32-v["thrust"])%1
        panel += c["seal"]*((exhaust<.36)*(gap<-.18)*membrane*blow)[:,None]
    panel *= dim*(1-.16*voice)
    # The lead scores a hard white slit and launches two short slivers.
    # A held note keeps the scored edge visible in the break.
    score = abs(u-notch)
    shard = stripe(score-.10-.96*v["blade"],.079)*max(0.,1-1.2*v["blade"])
    white = stripe(score,.077+.085*voice)*(.31+.69*voice)
    if blow:
        white = np.maximum(white*.24,seam*(.66+.32*voice))
        if age<1.:
            white = np.maximum(white,stripe(gap,.112)*.9)
            shard *= 0.
    panel += c["foil"]*((white+shard*.72)*membrane*s.hero_light)[:,None]
    rgb[i] = panel
    rgb *= min(1.,.12+3.7*f.energy)
