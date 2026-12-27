"""Lights go down into deep water. Two trains of lanternfish, violet backs,
turquoise photophores and a single luminous eye. A note calls one out of line.
At the drop they dive together, turn along the seabed and take the place of
their reflections. Later one school climbs through the other, belly to belly."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lights Go Down", "artist": "SpectraSoul", "bpm": 170.0, "seconds": 281}
SWATCHES = {"belly": "#00e9da", "back": "#5724ff", "eye": "#c6ffff",
            "deep": "#1429c9", "fin": "#ca5aff"}
KNOBS = {"current": Knob(1., .40, 1.85), "fins": Knob(1., .45, 1.65)}
PADS = {"dive": Pad("fire","belly"), "upstream": Pad("toggle","fin")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T.astype(np.float32)
    side = cube.rails & (np.abs(z)<np.abs(x))
    # Each school has two parallel routes. Zero at the surface, one at the bottom.
    face = ~side & ~cube.diagonals & ((z>0) | cube.posts)
    u = np.where(cube.posts, .5-.5*y, np.where(y>0, .5*(abs(x)-1), 1.5-.5*abs(x)))
    u = np.where(cube.corners, (y<0).astype(np.float32), u)
    i = np.flatnonzero(face)
    lane = (abs(z[i])>.92)
    return dict(score=Score(), hero=Hero("lead",315,1120), face=i, u=u[i],
                right=x[i]>0, rear=z[i]<0, lane=lane, corner=cube.corners[i],
                side=np.flatnonzero(side), distance=(1-z[side])*.5,
                top=y[side]>0, bank=x[side]>0, run=0., tide=0., age=99.,
                kick=9., clap=9., eye=9., turn=1, pick=0, depth=0.,
                pitch=.5, mark=0., low=0., start=0, drop=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(age=99., kick=9., clap=9., eye=9., start=0, drop=0,
                 run=0., tide=0., low=0., hero=Hero("lead",315,1120))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, drop=s.drops)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    if s.drop or f.pad["dive"].pressed:
        v.update(age=0.,run=0.,depth=.08)
    a = v["age"]
    v["age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["turn"] *= -1
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    bass = v["low"]
    n = e.beats-v["start"]
    block, scene = (n//8)%4, (n//32+v["drop"])%4
    surge = min(1.,max(0.,(10-a)*.5))
    go = max(s.drive,surge)
    v["tide"] += b*(.29+.51*go)
    t = v["tide"]
    # The shoals bunch together at the surface. A dive takes two beats.
    step = (.067+go*(.095+.15*bass+.105*e.thump))*f.knob["current"]
    v["run"] += b*step*(-1 if f.pad["upstream"].active else 1)
    u, right, rear = v["u"], v["right"], v["rear"]
    idx = v["face"]
    split = (v["drop"] in (2,4)) if surge else (block>=2)
    path = np.where(right & split,1-u,u)
    drift = .16*np.sin(t) + .07*np.sin(t*2.1)
    pitch = (.76,.60,.96,.66)[scene]
    if surge:
        pitch = .59 if v["drop"]<3 else .45
        # Lead fish traverses the first bend at the instant of the drop.
        v["depth"] += b*(.57 if a<2.25 else step)
        head = v["depth"]
        lag = rear*np.float32(.22)
    else:
        head = v["run"]
        lag = right*np.float32(.22 if block%2 else drift) + rear*np.float32(.35)
    wake = head - path - lag
    d = wake-pitch*np.floor(wake/pitch)
    dark = np.clip((.5-path+drift)*1.8,0,1)
    front = np.where(rear, .32 if go>.55 else .06, 1.).astype(np.float32)
    power = front*(go+(1-go)*(.34+.61*dark))
    size = pitch*(.36+.07*go+.075*surge)*f.knob["fins"]
    # Forked tail, row of light organs and an unbroken dark space to the next fish.
    along = d/size
    belly = (along<.78) & ((along<.23) | (np.cos(24*along)>.02)) & ~v["lane"]
    back = (along<.79) & v["lane"]
    tail = (along>.81) & (along<1.02) & (v["lane"] ^ (np.sin(t*7+path*6)>0))
    for shape, tone, level in ((back,"back",.62+.17*go), (belly,"belly",.94),
                               (tail,"fin",.71), (along<.12,"eye",.86)):
        on = np.flatnonzero(shape)
        rgb[idx[on]] += c[tone]*(power[on]*level)[:,None]
    # Underwater echoes on the depth rails. The kick forces a pressure wave
    # towards the crowd. Bass opens two wide mouths in the benthic current.
    j,z = v["side"],v["distance"]
    top,bank = v["top"],v["bank"]
    seabed = np.abs(z-.21-.49*bass-.11*np.sin(t*2+4*bank))
    rgb[j[(~top) & (seabed<.085+.15*bass)]] += c["back"]*(.33+.55*go)
    k = v["kick"]
    if k<1.1:
        wave = abs(z-.88+1.13*k)<.15
        rgb[j[wave & (~top | (block%2==1))]] += c["belly"]*(.18+.65*go)
        crest = (~rear) & (abs(u-1.48+.71*k)<.14)
        rgb[idx[crest]] += c["back"]*(.28+.73*go)
    # Snare scatters the school across the surface in two directions.
    q = v["clap"]
    if q<1.1:
        spray = abs(u+.45-q*.84)<.14
        rgb[idx[spray & ~rear]] += c["fin"]*(.27+.65*go)*(1-.52*q)
        rgb[j[top & (abs(z-q)<.13)]] += c["fin"]*(.15+.54*go)
    # Offbeat silver bubbles on the surface current.
    foam = z*5+.46*bank+t*.8
    rgb[j[top & (abs(foam-np.rint(foam))<.11)]] += c["eye"]*min(.62,e.air*1.6)*go
    if surge:
        # For eight beats, the surface and the floor reflect one another.
        echo = abs(z-abs((a*.46+bank*.3)%2-1))
        rgb[j[echo<.19]] += c["belly"]*.76*surge
        rgb[idx[v["corner"] & (along<.65)]] += c["belly"]*.48*surge
    rgb *= s.light*(.22+.78*min(1.,s.togo/8))*(1-.17*h.shine)
    # On every pitched attack a fish breaks ranks. High notes start high.
    v["eye"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["eye"]>.26):
        v.update(eye=0.,pitch=h.pitch,pick=1-v["pick"],direction=v["turn"],mark=1.22-1.46*h.pitch)
    age = v["eye"]
    loc = v["mark"] + .37*(1-np.exp(-age*1.3))*v.get("direction",1)
    delta = abs(u-loc)
    flare = max(h.level, np.exp(-age/.55))
    light = (.26+.79*flare)*s.hero_light
    hero = (right==bool(v["pick"])) & ~rear
    rgb[idx[hero & (delta<.16)]] += c["belly"]*light
    rgb[idx[hero & (delta<.061)]] += c["eye"]*light
    rgb *= min(1.,.15+3*f.energy)
