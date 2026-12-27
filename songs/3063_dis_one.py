"""Dis One. A finger taps the restaurant tank. The lobster points right back.
The pitch of the call picks a claw, the snare shuts it and the bass coils
a plated red tail under the glass. Kicks flick its fan and send bubbles up.
In the break only the eyes, finger and feelers stir. At the drop it kicks
itself over the rim in a shower of foam. Now it hangs upside down, snatching
at the finger from below, then hitches sideways in quarter turns.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Dis One", "artist":"Koherent/Ed:it", "bpm":174.0, "seconds":255}
SWATCHES = {"shell":"#fc2106","joint":"#b50914","glass":"#00b28c",
            "foam":"#77ffdf","finger":"#ffce84"}
KNOBS = {"claws":Knob(1,.56,1.4), "curl":Knob(1,0,2)}
PADS = {"pinch":Pad("fire","shell"), "flip":Pad("fire","foam")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    r = np.maximum(abs(x),abs(y))
    u = np.where(abs(x)>abs(y), np.sign(x)*(1-.5*y/r),
                 np.where(y>0,.5*x/r,2-.5*x/r))
    i = np.flatnonzero(z>.78)
    j = np.flatnonzero(abs(z)<=.78)
    back = np.flatnonzero(z<-.78)
    return dict(score=Score(),hero=Hero("voice",305,700),
                i=i, u=u[i], outer=(r[i]>.96), eye=cube.diagonals[i],
                j=j, rear=back, deep=(.78-z[j])/1.56,
                pair=(x[j]*y[j]>0), vein=abs(x[j])>abs(y[j]),
                back_y=y[back], back_x=x[back], ray=(abs(x[back])>.82),
                bubble=cube.rng.random(back.size).astype(np.float32),
                speck=cube.rng.random(i.size).astype(np.float32),
                start=0, hand=1, note=9., pitch=.4, kick=9., snap=9., flip=99.,
                side=1, turn=0., target=0., count=0, time=0., low=0., block=-1)


def wrap(d):
    return d-4*np.rint(d*.25)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,700),start=0,hand=1,note=9.,kick=9.,snap=9.,
                 flip=99.,side=1,turn=0.,target=0.,count=0,time=0.,low=0.,block=-1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["note"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap or f.pad["pinch"].pressed else v["snap"]+b
    v["flip"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    if s.drop or f.pad["flip"].pressed:
        v.update(start=e.beats,flip=0.,block=0,count=v["count"]+1)
        v["target"] = (round(v["turn"])+(-2 if f.reverse else 2))
    n = e.beats-v["start"]
    block = n//8
    if block!=v["block"] and e.beat:
        v["block"] = block
        # Hook a claw over the next edge. Go back on the answering phrase.
        if s.drive>.57 and (v["count"] or s.opened>32):
            v["target"] += (0,1,-1,0,1,1,-1,-1)[block%8]*(-1 if f.reverse else 1)
    if e.snap:
        v["side"] *= -1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["note"]>.32) or f.pad["pinch"].pressed:
        v["hand"] = (1 if h.pitch>.45 else -1) if abs(h.pitch-v["pitch"])>.12 else -v["hand"]
        v.update(pitch=h.pitch,note=0.)
    high = min(1.,max(0.,(11-v["flip"])/3))
    go = max(s.drive,high)
    k, snap, low = v["kick"],v["snap"],min(1.,v["low"])
    t = v["time"]
    v["turn"] += (v["target"]-v["turn"])*(1-np.exp(-b/(.61 if v["flip"]<3 else .31)))
    scuttle = (.045+.11*go)*np.sin(t*np.pi/(4 if n//16%2 else 8))
    # The head, front claws, elbows and tail stay connected through a roll.
    i = v["i"]
    u = wrap(v["u"]-np.float32(v["turn"]+scuttle))
    a = abs(u)
    side = u*v["hand"]>0
    outer = v["outer"]
    lunge = max(h.level*.68,np.exp(-v["note"]/.52))
    shut = max(0.,1-1.55*snap)
    bite = shut*((u*v["side"]>0) | (high>.5) | (n//8%2==1))
    # Two curved pincers. One jaw slides past the other on the inner bars.
    # The gap between the pale teeth gets crushed on the backbeat.
    wrist = .54+.11*np.sin(t*.73)*go
    reach = (.18+.09*go+.17*side*lunge)*f.knob["claws"]
    tip = wrist-reach+.096*outer*(1-bite)
    notch = (.039+.075*outer)*(1-bite)
    pincers = (a>tip)&(a<wrist+.08)&(abs(a-tip-.095)>notch*.54)
    teeth = (abs(a-tip)<.043)&(side | (bite>.3))
    elbow = (a>wrist+.124)&(a<wrist+.205+.13*low)
    eye = v["eye"]&(a<.88)
    # The lobster blinks as the snapping jaw meets the finger.
    eye &= (bite<.78) | ~side
    # A pointing finger pokes out from the centre of the glass. It recoils
    # just after the bite and jabs at a different depth for each vocal pitch.
    poke = .075+.14*v["pitch"]+.095*lunge-.12*shut
    finger = (u*v["hand"]>-.05)&(u*v["hand"]<poke)&outer
    # The kick flexes a five-plate tail and spreads the fins around its tip.
    base = 2-a
    curl = .15*low*f.knob["curl"]*(1 if n//16%2 else -1)
    d = abs(wrap(u-2-curl))
    spread = min(1.,k*2.25)
    fan = (abs(d-.11-.47*spread)<.15+.08*high)*(k<.95)
    plate = d*(4.7+1.6*low)+.3*outer-.4*e.thump
    scale = (abs(plate-np.rint(plate))<.19)&(d<.35+.45*low)
    shell = pincers*(.58+.22*go+.22*side*lunge)+elbow*(.29+.54*low)*go
    tail = scale*(.48+.47*low)*(.3+.7*go)
    red = np.maximum(shell,fan*max(0.,1.15-k)*go)
    hot = np.maximum(teeth*(.45+.31*lunge),eye*(.43+.27*h.level))
    hot = np.maximum(hot,finger*(.5+.27*lunge))
    # Foam tears off the fan on the first somersault.
    spray = (base<.46+.42*high)*(v["speck"]<.19)*high
    gain = s.light*(.13+.87*np.clip(s.togo/8,0,1))
    for ch in range(3):
        rgb[i,ch] = (red*c["shell"][ch]+tail*c["joint"][ch]+spray*.64*c["foam"][ch])*gain
        rgb[i,ch] += hot*c["finger"][ch]*s.hero_light
    # Feelers trail out along opposite depth beams. The snare snaps both
    # back to the glass, followed by a single broken wave on the kick.
    j,z = v["j"],v["deep"]
    feel = (z<.10+.34*low+.19*np.sin(t*1.16+v["pair"]*2))&v["vein"]
    wave = abs(z-1.27*k)<.11
    snapwave = abs(z-.95+1.56*snap)<.145
    rgb[j] = ((feel*(.28+.5*go)+snapwave*go*.71)*gain)[:,None]*c["shell"]
    rgb[j] += (wave*go*.45*gain)[:,None]*c["foam"]
    # Two uneven strings of bubbles on the far glass, thrown up by the kick.
    j,y = v["rear"],v["back_y"]
    bubbles = (y+1)*1.73-.63*t+.28*v["back_x"]+.13*v["bubble"]
    chain = (abs(bubbles-np.rint(bubbles))<.078+.06*e.air)*v["ray"]
    tide = (abs(y+1-2.12*k)<.17)&v["ray"]
    rgb[j] = ((chain*(.29+.28*e.air)+tide*.22)*go*gain)[:,None]*c["glass"]
    if high:
        spume = (v["bubble"]<.21)*(abs(y)>.76)
        rgb[j] += (spume*.41*high*gain)[:,None]*c["foam"]
    rgb *= min(1.,.21+3*f.energy)
