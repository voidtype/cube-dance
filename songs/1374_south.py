"""Nine geese in the evening sky. Two strings of four wheel about a single
bird on a front corner. Each clear call lifts the wings and the tired leader
peels away into the slipstream. The drums send pink thermals up through the
slate banks. At the turn a second, wider skein crosses overhead. On the return
flight the two flocks bank in opposite directions and trade the lead."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "Wanderlust", "artist": "Logistics", "bpm": 174.0, "seconds": 322}
SWATCHES = {"slate": "#5658cd", "sky": "#a37cad", "rose": "#ff4775",
            "down": "#ffe2b8", "sun": "#ff6842", "wing": "#fff8ec"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # A bird can round the elbow of an L. One wing walks the lintel
    # and turns down the far post, the other follows the near post
    # out along the side. Store signed distances either side of the point.
    flights = []
    for side, up in ((-1,-1), (1,-1), (1,1), (-1,1)):
        X, Y = x*side, y*up
        along = np.where(g.post, np.where(X > 0, (Y-.77)*.65, 1.+(.77-Y)*.65),
                         np.where(abs(x) < .77, (.77-X)*.65, -1.-(.77-z)*.65))
        rails = cube.rails & (((Y > 0) & (z > .70) & (abs(x)<.77)) |
                              ((X > .7) & (Y < 0) & (abs(z)<.77)))
        wing = np.flatnonzero((rails | (g.post & (z > 0))) & ((z > .93) | (rails & (abs(z) < .77) & (abs(x) > .92))))
        joint = g.corner & (X > 0) & (Y > 0) & (z > .93)
        flights.append((wing, along[wing], joint & cube.diagonals, joint & ~cube.diagonals))
    poles = np.flatnonzero(g.post & ((z < .91) & ((abs(x) > .9) | (z > 0))))
    horizon = np.flatnonzero(cube.rails & (z < .9) & ((abs(x) < .77) | (abs(y) > .9)))
    return dict(hero=Hero("lead", 365, 1140), score=Score(), flights=flights,
                poles=poles, height=.5+.65*y[poles], back=z[poles] < 0, east=x[poles] > 0,
                rails=horizon, top=y[horizon] > 0, front=z[horizon] > .74,
                wind=(x+.61*z)[horizon], cross=(z-.51*x)[horizon],
                lace=cube.diagonals & (z>.97), sunset=g.corner & (z>.93) & ~cube.diagonals,
                upper=y>0, west=x<0, t=0., glide=0., k=9., sn=9., call=9., change=9.,
                point=0, direction=0, prev=0, turn=9., low=0., start=0)


def colour(rgb, idx, weight, tint):
    on = weight > .01
    rgb[idx[on]] += tint * weight[on,None]


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["hero"]
    s = d["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(t=0., glide=0., k=9., sn=9., call=9., change=9., point=0,
                 direction=0, prev=0, turn=9., low=0., start=0)
    d["t"] += dt
    d["low"] += (min(1.,e.rumble)-d["low"])*(1-np.exp(-7*dt))
    d["k"] = 0. if e.kick or s.drop else d["k"]+dt
    d["sn"] = 0. if e.snap else d["sn"]+dt
    d["call"] += dt
    d["turn"] += dt
    d["change"] += dt
    if h.note:
        d["call"] = 0.
        if d["change"] > 3:
            d["point"] ^= 1
            d["change"] = 0.
    if s.drop:
        d["start"] = e.beats
    t, low = d["t"], d["low"]
    n = e.beats-d["start"]
    reverse, high = n//8%2, n//16%2
    burst = float(np.clip((11-s.since)/3,0,1))
    strength = max(s.drive, burst)
    full = max(burst, s.storm if s.drops else 0.)
    alive = .23+.77*min(1.,3*f.energy)
    d["glide"] += dt*(.34+.51*strength+.33*low)
    wind = d["glide"]
    # Bass widens a tilted, travelling bank of cloud. It parts into long
    # streaks across the roof on the offbeat, showing the peach underside.
    rails = d["rails"]
    tilt = np.sin(.22*wind)
    a = d["wind"]*(1.-.35*tilt) + d["cross"]*.57*tilt
    stripe = np.sin(3.55*a + wind + d["top"]*2.42)
    ridge = np.clip((stripe-.77+.4*low+.16*burst)*6,0,1)
    ridge *= np.where(d["front"],1.,.59)
    colour(rgb,rails,ridge*(.58+.32*low+.19*full),c["slate"])
    rim = np.clip(1.-np.abs(stripe-.77+.4*low+.16*burst)*5,0,1)
    colour(rgb,rails,rim*(.22+.58*e.air)*(.55+.45*strength),c["sky"])
    # The lower wind on the kick, a gust coming down on the snare.
    p = d["poles"]
    y = d["height"]
    delay = .19*d["back"] + .11*(d["east"] == bool(reverse))
    bank = .42 + .25*np.sin(.52*wind+delay*7) + .18*low
    dusk = np.clip((.10+.08*low-abs(y-bank))*19,0,1)
    colour(rgb,p,dusk*(.37+.44*low),c["slate"])
    if d["k"] < 1.38:
        gap = 1.22*d["k"] - delay - y
        thermal = np.clip(1.+gap*9,0,1)*np.clip(1.-gap/.35,0,1)
        colour(rgb,p,thermal*(.32+.67*strength),c["rose"])
    if d["sn"] < 1.05:
        fall = abs(y-1.02+1.35*d["sn"]-delay)
        colour(rgb,p,np.clip((.18-fall)*13,0,1)*(.32+.55*strength),c["sun"])
    dusk = d["sunset"] & (d["upper"] == bool(high)) & (d["west"] == bool(reverse))
    rgb[dusk] += c["rose"]*(.32+.48*low)*(.62+.38*strength)
    rgb[d["lace"] & (d["west"] == bool(reverse))] += c["sky"]*(.07+.69*e.air)*strength
    # Rotate the V around the front post, leaving the old formation
    # drifting in the distance for one beat. The second drop scissors.
    course = (0,3,2,1) if s.drops < 2 else (1,2,0,3)
    if s.drop or (e.beat and n%8 == 0) or (s.calm > 4 and d["turn"] > 12):
        d["prev"] = d["direction"]
        d["direction"] = course[(course.index(d["prev"])+1)%4]
        if s.drop and d["direction"] > 1:
            d["direction"] = 1 if d["prev"] != 1 else 0
        d["turn"] = 0.
    main = d["direction"]
    other = main ^ (3 if s.drops < 2 or high else 2)
    echo = max(burst, full if full > .64 else 0.)
    passing = max(0.,1-d["turn"]/1.35)
    if burst:
        rgb[d["sunset"]] += c["sun"]*(.43+.38*e.thump)*burst
    rgb *= s.light*(.37+.63*min(1.,max(0.,s.togo/8)))*alive*(1-.31*h.level)
    for i, which, gain in ((2,d["prev"],passing*.48), (1,other,echo), (0,main,1.)):
        if gain < .09:
            continue
        idx, path, eye, neck = d["flights"][which]
        call = np.exp(-d["call"]*3.1)
        beat = np.sin(3.14159*wind + i*1.6)
        pitch = h.pitch if not i else 1.-h.pitch
        space = (.193+.046*pitch+.036*beat+.055*e.crack) * (1.23 if i else 1.)
        pivot = .17*np.sin(wind*.68+i*2) + (.45*passing if i != 2 else -.48*passing)
        gap = path - pivot
        # Four evenly spaced birds on either wing. Their individual wing
        # strokes lag behind the point, and flare open on the lead note.
        rank = np.minimum(4, np.floor(abs(gap)/space+.5))
        dist = abs(gap) - rank*space
        stroke = .5+.5*np.sin(4.8*wind-rank*.85+i)
        width = .019+.012*stroke+.008*strength+.011*call+.014*burst
        bird = np.clip((width-abs(dist))*86,0,1)
        wing = np.clip(1.-abs(dist-width)/(.021+.019*low),0,1)
        power = gain*s.hero_light*alive*(.58+.42*min(1.,max(.0,s.togo/6)))
        if i != 2:
            rgb[eye] += c["wing"]*(.41+.62*h.level+.35*call)*power
            rgb[neck] += c["sun"]*(.36+.47*e.crack)*power
        colour(rgb,idx,wing*power*(.45+.36*strength),c["rose"] if i else c["sun"])
        colour(rgb,idx,bird*power*(.68+.33*stroke+.26*call),c["down"] if i else c["wing"])
        if i == 0:
            peel = min(1.35,d["change"]*.82)
            runner = abs(gap-(1-2*d["point"])*peel)
            colour(rgb,idx,np.clip((.063-runner)*40,0,1)*power*(1.24-peel*.8),c["wing"])
