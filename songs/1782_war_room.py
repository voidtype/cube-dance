"""Kubrick's war room. A white crown hangs over a black table with mint tracks
closing in. A pair of red sights on the front pillars takes a new fix on every
syllable. The crown falls onto the table, rebounds on the kicks and turns into
a rotating plot of the raids. At the next alarm two crowns crush the map between them."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Kubrick's View - Degs & MURIUKI Remix", "artist": "London Elektricity, Degs, MURIUKI", "bpm": 172.99, "seconds": 279}
SWATCHES = {"lamp": "#edfff9", "radar": "#08ffab", "glass": "#008375", "alert": "#ff2520"}
KNOBS = {"focus": Knob(1., .55, 1.6), "plot speed": Knob(1., .3, 2.)}
PADS = {"scramble": Pad("fire", "alert"), "reflection": Pad("toggle", "radar")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Each truss has several rods. Use the inside rods as the lamp housings.
    rings = []
    for sign in (1, -1):
        i = np.flatnonzero(cube.rails & (y*sign > 0))
        u = np.where(abs(x[i]) < abs(z[i]), x[i], z[i])
        u = u / max(abs(u))
        front = z[i] > .79
        rings.append((i, abs(u), front, np.arctan2(x[i], z[i]), abs(y[i]) < .945,
                      np.where(front, 1., np.where(z[i] < -.78, .32, .59)).astype('f')))
    i = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("voice", 296, 870), rings=rings, post=i, y=y[i]/max(abs(y[i])),
                near=z[i]>0, side=np.sign(x[i]), corner=np.flatnonzero(cube.corners),
                rear=(z<-.74)[:,None].astype("f"), plot=0., age=99., kick=9., slap=9., fix=.35, calls=0, start=0, raid=0, low=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 296, 870), age=99., kick=9., slap=9., calls=0, start=0, raid=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["start"] = e.beats
        v["raid"] = s.drops
        if f.track and f.track.phrase:
            v["raid"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["scramble"].pressed:
        v["age"], v["plot"] = 0., 0.
    else:
        v["age"] += b
    age = v["age"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if h.note:
        v["fix"] = (round(5*h.pitch)-2.5)*.26
        v["calls"] += 1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.22))
    low, k, clap = v["low"], v["kick"], v["slap"]
    n = e.beats-v["start"]
    second = v["raid"] >= 2
    mirror = (second ^ f.pad["reflection"].active)
    fan = min(1., max(0., (10-age)*.5))
    drive = max(s.drive, fan)
    mode = (s.scene+second*2)%4
    bottom = (s.storm > .58 and s.drops > 0) or fan > 0
    v["plot"] += b*(.18+.42*drive+.4*low)*f.knob["plot speed"]*(-1 if f.reverse else 1)
    spin = v["plot"]
    shade = .16+.84*min(1., max(0., s.togo/8))
    # A conducting rim broken into lamps. When the table takes the crown,
    # the vacant ceiling shows the map, a pair of sweeps and inward dotted tracks.
    for j,(i,d,front,angle,inner,depth) in enumerate(v["rings"]):
        crown = j == int(bottom) or (mirror and bottom and mode == 2)
        if crown:
            az = angle + spin*(.64 if j else -.64)
            lamps = np.cos(12*az if bottom else 4*np.pi*d+.5*spin)
            sweep = np.cos(az*(1+n//16%2))
            if mode == 1:
                sweep = np.cos(4*d-2*spin)
            elif mode == 3:
                lamps = np.cos(8*az+np.pi*(n%2))
            bulb = lamps > (.32-.23*low if bottom else .23)
            live = .42+.23*drive+.17*fan
            core = (bulb & (front | inner)) * depth * live
            if bottom:
                core *= .58+.42*(sweep>-.12)
                core *= .7+.30*min(1., age*2)
            panel = c["lamp"]*core[:,None]
            panel += c["radar"]*((~bulb & ~inner & front & (sweep>.6))*depth*(.24+.58*low)*drive)[:,None]
        else:
            scale = 4 if n//8%2 else 3
            dots = np.cos(2*np.pi*(scale*d+spin)) > .77-.12*drive
            scan = np.cos(angle*2-spin*1.7) > .45
            panel = c["radar"]*((dots & (front | ~inner))*depth*(.44+.36*drive+.25*scan))[:,None]
            panel += c["glass"]*((scan & inner & front & (d<.46))*depth*(.36+.52*drive))[:,None]
        # Kick pushes the radius of the black table out. Snare cuts in from both wings.
        if j:
            r = .12+.42*low+.39*e.thump
            panel *= np.where(d<r-.12, .09+.25*fan, 1.)[:,None]
            panel += c["radar"]*((abs(d-r)<.095+.065*drive)*(front | inner)*depth*(.36+.64*drive))[:,None]
        elif clap < .82:
            cut = abs(d-max(0.,1.-clap*1.62))<.18
            cut &= front | (inner & (np.cos(angle*2)<0))
            panel[cut] = c["alert"]*((.42+.6*drive)*min(1.,(.82-clap)*3))
        rgb[i] += panel
    # The order to descend travels down the lamp cables. Successive
    # kicks bounce the ring up from below, the snare drives a red echo down.
    i, y, near = v["post"], v["y"], v["near"]
    route = abs(y) if mirror else y
    depth = np.where(near, 1., .45).astype('f')
    dotted = np.cos(2*np.pi*(2.5*route+spin)) > .82
    panel = c["glass"]*(dotted*depth*(near | (abs(y)>.66))*(.54+.42*drive))[:,None]
    if age < 1.25:
        fall = 1.-(1. if mirror else 2.)*min(1.,age/.88)**2
        panel += c["lamp"]*((abs(route-fall)<.36)*depth)[:,None]
    if k < 1.2:
        wave = y+1-2.25*k
        if mirror and bottom:
            wave = abs(y)-1+1.15*k
        panel += c["radar"]*((abs(wave)<.18+.10*low)*depth*(.28+.64*drive))[:,None]
    if clap < .74:
        panel += c["alert"]*((abs(y-1+2.7*clap)<.18)*drive*depth)[:,None]
    rgb[i] += panel
    a = v["corner"]
    pick = (f.cube.top[a] == bottom) ^ bool(n//8%2)
    rgb[a[pick & f.cube.diagonals[a] & (f.cube.xyz[a,2]>0)]] += c["radar"]*(.18+.55*low+.26*fan)
    if fan:
        rgb[a[~pick & ~f.cube.diagonals[a]]] += c["alert"]*(.7*fan)
    rgb *= shade*s.light
    rgb *= 1.-v["rear"]*(.36 if fan else .65)
    # Two brackets with a black clearance around the tiny white crosshair.
    pos = v["fix"] * (-1 if v["calls"]%2 else 1)
    if bottom and n//8%2:
        pos = pos*v["side"]
    r = abs(y-pos)/f.knob["focus"]
    strength = max(h.level, np.exp(-h.since/s.span/.48))
    ink = near & (r < .19+.05*strength)
    rgb[i[ink]] *= .07
    rgb[i[ink & (r>.093)]] += c["alert"]*(.48+.65*strength)*s.hero_light
    rgb[i[near & (r<.06)]] += c["lamp"]*(.29+.71*strength)*s.hero_light
    rgb *= min(1., .18+3*f.energy)
