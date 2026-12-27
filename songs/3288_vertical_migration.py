"""At Night. The seabed lifts off in shoals, violet pinpricks first, long glass
bodies behind. The kick pumps a second shoal through the first. On the drop they
feed at the surface, where the sung line pulls two opposing tides into mint sparks.
A peach dawn draws them down. Next night a second tide feeds upside down below."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "At Night", "artist": "Shakedown", "bpm": 127.0, "seconds": 401}
SWATCHES = {"deep": "#5015e8", "glass": "#0099ae", "mist": "#36ffbd",
            "plankton": "#c7ffdc", "dawn": "#ff875a"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    lane = g.lane.astype(np.float32)
    # The same waterline folds back at the left and right edge of the stage.
    pools = []
    for upper in (False, True):
        idx = np.flatnonzero(~cube.posts & ((y > .5) == upper))
        u = (x-.5 + np.sign(x-.5)*(1-z))[idx]
        pools.append((idx, u, abs(u), lane[idx], g.grain[idx], g.corner[idx], z[idx]))
    post = np.flatnonzero(cube.posts)
    return dict(hero=Hero("voice", 340, 1080), score=Score(), pools=pools, post=post,
                y=y[post], x=x[post], z=z[post], seed=g.grain[post], lane=lane[post],
                clock=0., drift=0., kick=9., snare=9., hat=9., air=0., pitch=0.,
                voice=9., origin=0, start=0, mix=0., layer=0., turn=0)


def add(rgb, idx, tone, level):
    pick = np.flatnonzero(level > .01)
    rgb[idx[pick]] += level[pick,None].astype(np.float32)*tone


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["hero"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(clock=0., drift=0., kick=9., snare=9., hat=9., air=0., pitch=0.,
                 voice=9., origin=0, start=0, mix=0., layer=0., turn=0)
    if s.drop:
        w.update(origin=e.beats, start=e.beats, mix=1., layer=1.)
    n = e.beats-w["origin"]
    answer = n//8 % 2
    polarity = 1 if (n//16+s.drops) % 2 else -1
    act = (s.scene + 2*max(0, s.drops-1)) % 4
    flood = max(0., min(1., (14-s.since)/5))
    drive = max(s.drive, flood)
    live = min(1., f.energy*4)
    w["clock"] += dt
    w["drift"] += dt*(.16+.33*drive+.43*e.rumble)
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["snare"] = 0. if e.snap else w["snare"]+dt
    # Separate the fine, high offbeat from the heavier snare.
    w["hat"] += dt
    if .28 < f.audio.beat < .83 and e.air > w["air"]+.018 and w["hat"] > .26:
        w["hat"] = 0.
    w["air"] = e.air
    if h.note:
        w.update(voice=0., pitch=float(.69*h.pitch-.31), turn=1-w["turn"])
    else:
        w["voice"] += dt
    now, drift = w["clock"], w["drift"]
    kick = float(np.exp(-w["kick"]*3.1))
    hat = float(np.exp(-w["hat"]*5.))
    peak = max(h.level, float(np.exp(-w["voice"]*3.8)))
    dim = .29+.71*min(1., max(0., s.togo/8))
    world = live*s.light*dim*(1-.17*h.shine)
    # The dense layer leaves the bottom over a long twilight. Daylight returns
    # slowly in a break, while the next build draws it back towards the surface.
    if s.storm > .62:
        w["start"] = e.beats
    dawn = s.drops > 0 and e.beats-w["start"] > 2 and s.storm < .62
    target = max(flood, np.clip((s.storm-.48)*2.5, 0, 1)) if s.drops else 0.
    w["mix"] += (target-w["mix"])*(1-np.exp(-dt/3))
    night = w["mix"]
    twilight = max(e.lift, min(.78, s.opened/104) if not s.drops else .13+.34*drive)
    goal = twilight*(1-night)+night*(.72+.16*np.sin(now*.39))
    w["layer"] += (goal-w["layer"])*(1-np.exp(-dt/2.2))

    # Drifting bodies and a faster, uneven flight of larvae ahead of them.
    post, y, x, z = w["post"], w["y"], w["x"], w["z"]
    lane, grain = w["lane"], w["seed"]
    lean = (x-.5)*polarity*(.26 if act in (1, 3) else .08)
    height = w["layer"] + lean + .095*np.sin(7*lane+drift*1.4+z*2)
    if act == 2:
        height = np.where(x > .5, height, 1-height)
    streams = np.sin(27*y+lane*17-drift*4.7)
    depth = y-height
    band = np.clip((.123+.065*drive-abs(depth))*16, 0, 1)
    body = band*(streams > -.19)*(.36+.64*z)*((z > .5) | (night > .38))
    add(rgb, post, c["glass"], body*world*(.74+.4*e.rumble))
    larva = np.clip((.21-abs(depth-.115))*8, 0, 1)*(grain > .63)*((z > .5) | (night > .38))
    add(rgb, post, c["mist"], larva*world*(.49+.41*night+.32*hat))
    # A kick displaces a body of water. For two bars it folds inwards,
    # for two it rises straight, then the opposite bank answers.
    if w["kick"] < 1.2:
        distance = abs(2*y-1) if answer else y
        if act == 3:
            distance = 1-distance
        gap = 1.31*w["kick"]+.1-distance-.16*lane
        thrust = np.clip((.173-abs(gap))*18, 0, 1)*((z > .5) | (x*polarity > 0) | (flood > .4))
        add(rgb, post, c["deep"], thrust*world*(.45+.76*drive)*(.46+.54*z))
        add(rgb, post, c["mist"], (abs(gap)<.046)*drive*world*(z > .5))
    if dawn or (s.calm > 8 and e.lift < .38):
        warm = np.clip((.095-abs(depth+.067))*16, 0, 1)*(lane < .6)
        add(rgb, post, c["dawn"], warm*world*(1-night))

    for upper, (idx, u, radius, strip, grain, corners, front) in enumerate(w["pools"]):
        # The bed beats in bunches. A bass note pushes the gaps apart.
        if not upper:
            spacing = (13, 19, 10, 16)[act]
            ripple = np.sin(spacing*u+polarity*drift*2.6+1.5*strip)
            bed = (ripple > .43-.59*e.rumble) & (grain < .53+.26*kick) & (front > .38)
            add(rgb, idx, c["deep"], bed*world*(.57+.46*e.rumble+.21*kick-.25*night))
            add(rgb, idx, c["glass"], bed*(ripple > .81)*world*(.38+.49*e.rumble))
            if s.drops < 2 or night < .2 or not answer:
                continue
        # Two travelling crests intersect above a sung note. The shorter
        # wave trains break into bright individual points on each hi-hat.
        source = w["pitch"]*polarity*(1 if upper else -1)
        gap = abs(u-source)
        density = (10, 14, 8, 18)[act]
        phase = density*(gap+.06*strip)+answer*1.57
        tide = drift*3.1+(.0 if upper else 2.1)
        left, right = np.sin(phase-tide), np.sin(phase+tide)
        feeding = .29+.44*night+.26*flood if upper else .5*night
        mask = (front > .4) & (~corners | (strip > .61))
        threshold = .92-.28*night-.33*flood
        glass = (np.maximum(left, right) > threshold) & mask & (strip < .57+.31*flood)
        add(rgb, idx, c["glass"], glass*feeding*world)
        meet = (np.minimum(left, right) > .26) & mask & (grain < .62+.28*hat)
        add(rgb, idx, c["mist"], meet*world*feeding*(.75+.64*hat))
        if upper:
            # The vocal attack makes the shoals touch, then scatter in two directions.
            travel = min(.57, w["voice"]*.74)
            span = travel if w["turn"] else .5-travel
            ring = abs(gap-abs(span))
            hook = np.clip((.067+.094*peak-ring)*29, 0, 1)*(front > .64) * (~corners | (strip < .56) | (flood > .2))
            add(rgb, idx, c["plankton"], hook*live*s.hero_light*(.53+.73*peak)*(.6+.4*dim))
            if w["snare"] < 1:
                arc = radius if answer else 1.25-radius
                foam = np.clip((.18-abs(arc-1.64*w["snare"]))*16, 0, 1)*(front > .26)
                add(rgb, idx, c["mist"], foam*drive*world*(.45+.55*front))
            if flood:
                surf = (grain > .43) & (front > .24) & (np.cos(12*u+drift*4) > -.37)
                add(rgb, idx, c["plankton"], surf*world*flood*.87)
