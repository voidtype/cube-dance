"""UK. The cup final ends a half and millions put the kettle on at once.
TV sets turn orange district by district. The whistle flicks a cream meter
needle away from fifty hertz into the red, where it shakes under the load.
Dinorwig opens on the drop. Water plunges down the back, kicks drive it up
the front and the needle springs past zero. The next surge trips a second
meter, then the two municipalities trade power across the front.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "UK", "artist": "Dimension", "bpm": 174.0, "seconds": 284}
SWATCHES = {"tv": "#1954ff", "boil": "#ff5000", "danger": "#ff0802",
            "needle": "#fff1c0", "water": "#00bc67", "foam": "#82ffcb"}
KNOBS = {"demand": Knob(1., .4, 1.55), "sluice": Knob(1., .4, 1.48)}
PADS = {"half time": Pad("hold", "boil"), "release": Pad("fire", "water")}


def setup(cube):
    x, y, z = cube.xyz.T
    upper = y>0
    outside = np.abs(x)>1.27
    # The four rods of each post form the small width of a meter.
    front = np.flatnonzero(cube.posts & (z>0))
    back = np.flatnonzero(cube.posts & (z<0))
    house = np.flatnonzero(cube.rails & ((z>0) | (abs(x)>1.1)))
    along = np.where(abs(x)<1.05, x, z)[house]
    district = (upper[house]*3 + np.where(abs(x[house])<1.05,0,1+(x[house]>0)))
    address = (along+1.3)*4.6
    number = np.clip(address.astype(int),0,11)+12*district
    rng = cube.rng
    return dict(hero=Hero("lead",380,1190), score=Score(), front=front, back=back, house=house,
                side=x[front]>0, rod=outside[front], near=z[front]>1.27, y=cube.xyz01[front,1],
                deep=cube.xyz01[back,1], right=x[back]>0, pipes=outside[back],
                top=upper[house], road=along/1.3, direct=z[house]>1.05,
                addr=address%1, number=number, rank=(rng.permutation(72)/72).astype(np.float32),
                phase=(rng.random(72)*6.28).astype(np.float32), district=district,
                terminals=np.flatnonzero(cube.corners & (z>0) & ~cube.diagonals),
                hub=np.flatnonzero(cube.diagonals & (z>0)), upper=upper, east=x>0,
                t=0., load=0., angle=0., rate=0., tone=.5, whistle=9., kick=9.,
                crack=9., gate=99., start=0, wave=0, fill=0., which=0, pressure=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",380,1190), t=0., load=0., angle=0., rate=0.,
                 whistle=9., kick=9., crack=9., gate=99., start=0, wave=0, fill=0., pressure=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    v["gate"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    if e.snap:
        v["which"] = (v["which"]+1)%3
    v["whistle"] += b
    if h.note or (h.on and abs(h.pitch-v["tone"])>.16 and v["whistle"]>.24):
        v["tone"], v["whistle"] = h.pitch, 0.
        v["rate"] += 1.8+2*h.pitch
        v["load"] = min(1., v["load"]+.075)
    if s.drop or f.pad["release"].pressed:
        v.update(gate=0., start=e.beats, wave=s.drops, rate=-5., load=.12)
        if s.drop and f.track and f.track.phrase:
            v["wave"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    age, t, k, snap = v["gate"], v["t"], v["kick"], v["crack"]
    n = e.beats-v["start"]
    fan = min(1., max(0., (10-age)/2))
    go = max(fan,s.drive)
    second = v["wave"]>=2
    swap, stagger = (n//8)%2, (n//16)%2
    act = (s.scene+v["wave"])%3
    strike = max(h.level*.68,np.exp(-v["whistle"]/.32))
    build = max(0., 1-s.togo/24)
    v["pressure"] += (e.rumble-v["pressure"])*(1-np.exp(-b/.16))
    bass = v["pressure"]
    v["fill"] += (max(fan,s.storm*go)-v["fill"])*(1-np.exp(-b/.5))
    hydro = max(v["fill"],fan)
    target = max(build, float(f.pad["half time"].held),
                 (.09+.39*go+.36*bass+.22*h.held)*(1-.69*hydro))
    v["load"] += (target-v["load"])*(1-np.exp(-b/1.9))
    load = min(1., v["load"]*f.knob["demand"])
    # Damped pointer, integrated in small beat steps even after a slow frame.
    demand = load+.19*strike-.43*hydro-.35*fan+.06*np.sin(19*t)*load
    dt = b
    while dt>0:
        step = min(.045,dt)
        v["rate"] += step*(39*(demand-v["angle"])-6.5*v["rate"])
        v["angle"] += step*v["rate"]
        dt -= step
    angle = min(1., max(-.8,v["angle"]))

    # Separate TV programmes flutter in the houses. On a snare a whole
    # substation switches, and the kick drives a surge along the pavement.
    i, num, u = v["house"], v["number"], v["road"]
    top, direct = v["top"], v["direct"]
    kettle = v["rank"][num] < load
    flicker = (.55+.23*np.sin(v["phase"]+t*2.1)+.17*np.cos(3*v["phase"]-t*4))[num]
    pane = v["addr"] < (.44+.13*bass+.09*go)
    pane &= direct | ((num+swap)%2 == 0)
    heat = (.43+.49*load+.12*bass)*pane*kettle
    houses = c["tv"]*(pane*~kettle*flicker*(.91-.34*hydro))[:,None]
    houses += c["boil"]*heat[:,None]
    live = (v["district"]%3==v["which"]) | (direct & top)
    switch = np.abs(u*(1-2*swap)+.69-2.5*snap)<.30
    houses += c["needle"]*(switch*live*max(0.,1-snap)*(.21+.68*go))[:,None]
    foot = abs(abs(u)-min(.83,k*1.5))<.18+.14*bass
    houses += (c["water"] if hydro>.52 else c["boil"])*(foot*~top*go*max(0.,1.18-k))[:,None]
    hats = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    houses += c["foam"]*(top*~direct*(v["addr"]>.73)*hats*go)[:,None]
    rgb[i] = houses

    # Open both penstocks at once, then alternate them. The falling mass
    # breaks into separate slugs in the second eight bars.
    i, d = v["back"], v["deep"]
    if hydro>.05:
        depth = (1-d) + v["right"]*.27*stagger
        fall = age - depth
        train = (fall*(1+.6*(act==2)))%1
        slab = (train<(.28+.23*bass)*f.knob["sluice"]) & (fall>=0)
        show = v["pipes"] | (fan>.5)
        rgb[i] = (c["water"]*(slab*show*hydro*.87)[:,None]
                  + c["foam"]*((train<.063)*show*(fall>=0)*hydro*.67)[:,None])

    # Two front gauges. The right one carries the return stroke from
    # the turbine. High notes pull the left needle down through the scale.
    i, y, side = v["front"], v["y"], v["side"]
    dual = second and hydro>.5
    meter = ~side if not dual else np.ones_like(side)
    tilt = np.where(side, -angle if not stagger else angle, angle)
    end = np.clip(.82-.53*tilt, .19,.92)
    on = v["rod"] == (y*tilt<.37)
    needle = on & meter & v["near"] & (y<=end)
    tick = ((y*10)%1<.39) & (v["rod"] | v["near"]) & ~needle
    gauges = c["danger"]*(tick*(y<.44)*(.64+.35*load))[:,None]
    gauges += c["tv"]*(tick*(y>=.44)*.79)[:,None]
    piston = .19+.44*bass+.09*np.cos(t*1.4)
    stroke = np.clip(1.34*k,0,1)
    water = abs(y-stroke)<(.14+.15*hydro)*f.knob["sluice"]
    if age<1.4:
        water = abs(y-.9*age)<.38
    refill = (y<piston) & side & ~v["near"] & ((y*7)%1<.67)
    gauges += (c["water"] if hydro>.4 else c["boil"])*(go*(refill*.55+water*.85))[:,None]
    gauges += c["foam"]*(water*(abs(y-stroke)<.045)*hydro)[:,None]
    # Two valve wheels open together, then the snare swaps their ratchets.
    j = v["hub"]
    wheel = (v["upper"][j] == bool(swap)) ^ v["east"][j]
    rgb[j] = (c["water"] if hydro>.5 else c["boil"])*(wheel*(.26+.62*bass)*go)[:,None]
    j = v["terminals"]
    release = (v["upper"][j] == bool(stagger)) & (fan>.01)
    rgb[j] = c["water"]*(release*fan*.85)[:,None]
    fade = min(1.,.16+.84*s.togo/8)
    rgb *= s.light*fade
    tip = abs(y-end)<.053+.056*strike
    mark = (needle*.76 + (tip & meter)*(.65+.55*strike))
    if not dual:
        mark += (side & (abs(y-(.2+.55*v["tone"]))<.094))*strike
    rgb[i] = gauges*(s.light*fade) + c["needle"]*(mark*s.hero_light*fade**.45)[:,None]
    rgb *= min(1., .18+3*f.energy)
