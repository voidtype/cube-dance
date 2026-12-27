"""A peach beacon on the ice sends up a line to a white balloon. Each
vocal call pays out more line. A forked shadow skims the ice and misses.
On the drop the plane catches the line and the beacon shoots up one post
and over the crowd in a sunrise arc. The drums keep breaking the ice below
the flight. On the second pickup two arcs meet nose to nose overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Reaching Out - Wilkinson Remix", "artist": "NERO, Mark Wilkinson", "bpm": 174.0, "seconds": 272}
SWATCHES = {"ice": "#123cc2", "dawn": "#ff1763", "peach": "#ff803d", "silk": "#fff0cd"}
KNOBS = {"reel": Knob(1., .4, 1.8), "wake": Knob(1., .45, 1.6)}
PADS = {"snatch": Pad("fire", "peach"), "wingman": Pad("toggle", "dawn")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    depth = cube.rails & (abs(x)>abs(z))
    floor = np.flatnonzero((y<0) & ~cube.posts & ~cube.corners & (z>-.6))
    # Unroll the two posts and the bridge over the DJ into one flight path.
    high = np.flatnonzero((z>0) & (cube.posts | cube.corners | (~depth & (y>0))))
    path = np.where(cube.posts | (cube.corners & (y<0)),
                    np.where(x<0, .5+.5*y, 2.5-.5*y), 1.5+.5*x)[high]
    lane = ((z[high]>.92).astype(np.float32)-.5)*2
    across = np.where(depth, np.sign(x)*(2-z), np.where(z>0, x, 5-x))
    roof = np.flatnonzero(depth & (y>0))
    mirror = np.flatnonzero(cube.posts & (z<0) & (abs(x)>.93))
    return dict(score=Score(), hero=Hero("voice", 388, 966), path=path, lane=lane,
                high=high, thread=(z[high]>.94) & (abs(x[high])>.94), floor=floor, across=across[floor], grain=cube.rng.random(len(floor)).astype(np.float32),
                roof=roof, z=z[roof], wing=np.sign(x[roof]), mirror=mirror,
                height=y[mirror], side=np.sign(x[mirror]), elapsed=0., reel=.05,
                kick=8., snap=8., lift=99., voice=9., low=0., pay=0., since=0,
                tow=0., two=False, air=0., sign=1, calls=0)


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",388,966), reel=.05, kick=8., snap=8., lift=99.,
                 voice=9., low=0., pay=0., since=0, tow=0., two=False, air=0., calls=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["elapsed"] += dt
    v["voice"] += dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.20))
    if h.note:
        v.update(voice=0., calls=v["calls"]+1)
        v["pay"] = min(1., v["pay"]+.037+.053*h.pitch)
    if s.drop:
        v["since"] = e.beats
        v["two"] = s.drops>=2
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["two"] |= any(p.kind=="chorus" and p.time < f.track.elapsed-32*s.span
                            for p in f.track.phrases)
    if s.drop or f.pad["snatch"].pressed:
        v.update(lift=0., tow=0., air=1., pay=0., reel=1.)
    else:
        v["lift"] += dt
    n, t, shot = e.beats-v["since"], v["elapsed"], v["lift"]
    twin = v["two"] ^ f.pad["wingman"].active
    launch = min(1.,max(0.,(11-shot)/3))
    fly = max(launch, float(s.storm>.53 and s.calm<5 and s.drops>0 and s.togo>12))
    v["air"] += (fly-v["air"])*(1-np.exp(-dt/1.4))
    air, low = float(v["air"]), float(v["low"])
    go = max(s.drive, launch)
    if s.calm>6 and s.togo>28 and air<.05:
        v["pay"] = min(.42,v["pay"])
    goal = max(.13+.34*h.held, v["pay"], min(1., e.lift*1.6))
    v["reel"] += (goal-v["reel"])*(1-np.exp(-dt*f.knob["reel"]/.85))
    if e.snap:
        v["sign"] *= -1
    # A sheet of fractured ice. The kick starts a pair of spreading
    # cracks. The bass lifts whole floes, a dark fork splits them apart.
    i, x, g = v["floor"], v["across"], v["grain"]
    d = abs(x+.36*np.sin(t*.35))
    gap = abs(d-3.25*v["kick"])
    crack = np.clip(1-gap/.60,0,1)
    floe = (np.cos(x*6.6+.4*np.sin(2*x+t*.95)+t*.54)>.36-.36*low)
    shadow = x*v["sign"]-(-2.5+3.5*v["snap"])
    fork = abs(abs(shadow)-.31)<.18
    cold = (.23+.44*go+.25*low)*(1-.37*air)
    ice = floe*(~fork)*cold*(.58+.42*g)
    split = crack*(.24+.67*go)*(.38+.62*g)
    dawn = fork*air*(.5+.5*low)
    for ch in range(3):
        rgb[i,ch] = ice*c["ice"][ch]+split*c["peach"][ch]+dawn*c["dawn"][ch]
    # Snare wings fold out along the ceiling, one leading the other.
    j = v["roof"]
    sweep = 1-v["z"]-2.28*v["snap"]+.22*v["wing"]*v["sign"]
    wing = np.clip(1.3-abs(sweep)*2.1,0,1)
    rgb[j] = (wing*(.31+.54*go))[:,None]*c["dawn"]
    rgb[j] += ((abs(sweep+.32)<.075)*(.38+.45*go))[:,None]*c["silk"]
    j = v["mirror"]
    ripple = abs(v["height"]+.61-.25*v["side"]*np.sin(t*1.24))
    rgb[j] = ((ripple<.11+.41*low)*(.21+.38*go))[:,None]*c["ice"]
    rgb *= s.light*min(1.,max(.1,s.togo/9))

    # Waiting on the ice. The balloon bobs at the end of a taut line,
    # and the syllable travels up the tether to light it from inside.
    i, lane = v["high"], v["lane"]
    path = 3-v["path"] if s.drops and not twin and shot>16 else v["path"]
    pulse = max(h.level,np.exp(-v["voice"]/.49))
    peach, snow, pink = 0., 0., 0.
    if air<.99:
        reach = .08+.96*v["reel"]+.045*np.sin(t*1.4)
        end = abs(path-reach)
        tether = v["thread"] & (path<reach-.115) & (path>.12)
        bob = np.clip(1.5-end/(.073+.067*h.level),0,1)
        signal = np.clip(1.3-abs(path-v["voice"]*1.62)*10,0,1)*(path<reach)
        peach = ((path<.135)*(.72+.28*e.thump) + signal*.68)*(1-air)
        snow = (bob*(.51+.42*pulse)+tether*.19)*(1-air)
        # The first pass misses the balloon. Its two wing lights slip
        # off the roof and down the far post.
        miss = abs(path-1.17-(t*.19%1.8))
        pink = ((abs(miss-.22)<.088)*(.23+.51*go)+tether*.21)*(1-air)
    if air>.01:
        # Accelerate from rest before the rope goes tight. Bank at each
        # end, changing altitude on the voice. Cross on the second pickup.
        v["tow"] += dt*(.29+.16*low+.18*h.level)*f.knob["reel"]
        if shot<3:
            head = min(2.85,.055+.62*shot+.155*shot**2)
            v["tow"] = head
        else:
            head = 3-abs(v["tow"]%6-3)
        way = 1 if v["tow"]%6<3 else -1
        if twin:
            head = .5*head
        arc = np.minimum(path,3-path) if twin else path
        lag = (head-arc)*way
        width = (.83+.35*low+.41*launch)*f.knob["wake"]
        offset = lag+.10*lane*np.sin(6*arc+t*1.3)
        plume = np.clip(1-offset/width,0,1)*(offset>0)
        if n//8%2 and shot>8:
            plume *= (np.cos(15*offset) > -.52)
        rim = abs(lag)<.125+.06*pulse
        # A separate light breaks free from the hook on each call.
        call = np.clip(1.2-abs(lag-.12-1.22*v["voice"])*8,0,1)
        if s.scene%3==2:
            call = np.maximum(call, np.clip(1.2-abs(lag+.12+1.22*v["voice"])*8,0,1))
        pink = pink + air*(plume + (abs(arc-head-.48)<.22)*.56*low)
        peach = peach + air*(rim*.97+(abs(lag-.31)<.088)*pulse)
        snow = snow + air*((abs(lag)<.07)*(.55+.38*pulse)+.68*call)
        # For eight beats the sky turns pink above the ice, opening
        # progressively farther along the front on each upward pull.
        pink += launch*(abs(path-1.5)<.45+.25*e.thump)*(.60+.29*low)
        pink += (abs(path-1.5)>.95)*air*(lane<0)*(.2+.48*low)
    build = min(1.,max(.15,s.togo/8))
    for ch in range(3):
        rgb[i,ch] = (peach*c["peach"][ch]+snow*c["silk"][ch])*s.hero_light*build**.5 + pink*c["dawn"][ch]*s.light*build
    rgb *= min(1.,.12+3.65*f.energy)
