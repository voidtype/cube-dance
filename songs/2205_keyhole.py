"""I want your soul. A cobalt flame cowers inside a sliding iron keyhole.
Each syllable pulls its white tongue further up one front jamb or the other.
The bass opens the wards and the clap sends the bolts home. In the break the
flame hangs by one thread. On the drop the soul rips through the lock and
leaves a hollow violet door, which comes apart again in strips on the beat."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I want you soul (RE)", "artist": "Armand Van Helden", "bpm": 128.0, "seconds": 320}
SWATCHES = {"soul": "#124bff", "tongue": "#a4f4ff", "iron": "#5221bc",
            "ghost": "#c512ff", "edge": "#ffa9ff"}


def setup(cube):
    a = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    # One continuous arch, from the left foot up and over to the right.
    arch = np.where(a.post, np.where(x < 0, 1+y, 5-y),
                    np.where(y > 0, 3+x, np.where(x < 0, 0., 6.)))
    face = (z > .77) & (a.post | a.corner | (y > .76))
    rim = (z > .77) & (a.post | a.corner | (np.abs(y) > .76))
    keep = np.flatnonzero((z>.76) | (cube.rails & (abs(x)>.78)) | (a.post & (y<-.05)))
    return dict(keep=keep, hero=Hero("voice", 390, 1030), score=Score(), x=x[keep], y=y[keep], z=z[keep],
                arch=arch[keep], face=face[keep], rim=rim[keep], post=a.post[keep], corners=a.corner[keep],
                rails=cube.rails[keep], diagonal=cube.diagonals[keep], lane=a.lane[keep].astype(np.float32),
                outside=(np.maximum(abs(x),abs(y))+abs(z)>1.89)[keep],
                flat=np.where(abs(x)<abs(z), x, z)[keep], t=0., k=9., clap=9., side=1,
                start=0, pull=0., pitch=.4, syllable=0, age=9., low=0., latch=0.)


def light(rgb, col, power):
    i = np.flatnonzero(power > .012)
    amount = power[i].astype(np.float32)
    for j in range(3):
        rgb[i,j] += amount*col[j]


def render(f, rgb):
    v, c = f.state, f.colour
    output = rgb
    rgb = np.zeros((len(v["keep"]),3),np.float32)
    if f.discontinuity:
        v.update(hero=Hero("voice",390,1030), k=9., clap=9., start=0, t=0.,
                 pull=0., syllable=0, age=9., low=0., latch=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, side=1 if s.drops%2 else -1, pull=0.)
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["t"] += dt
    v["age"] += dt
    if h.note:
        if v["age"] > 1.45 or v["syllable"]%4 == 0:
            v["side"] *= -1
            v["syllable"] = 0
        v.update(age=0., pitch=h.pitch, syllable=v["syllable"]+1)
        v["pull"] = min(1., v["pull"]+.31+.25*h.pitch)
    v["pull"] *= np.exp(-dt/(1.45 if h.on else .64))
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.115))
    low, t, k, clap = v["low"], v["t"], v["k"], v["clap"]
    n = e.beats-v["start"]
    answer, invert, act = n//8%2, n//16%2, s.scene%4
    burst = min(1., max(0., (11-s.since)/3))
    # The quieter verses still have the house beat. Let the actual
    # drum hits open the door even when the sub has dropped out.
    go = max(s.drive, burst, min(.69, .32*e.air+.74*low+.26*e.voice))
    quiet = max(0.,1-1.45*max(s.drive,burst))
    ghost = s.drops > 0 and s.calm < 6
    side = v["side"]
    x, y, z, u = v["x"], v["y"], v["z"], v["flat"]
    front = z > .76
    strength = np.where(front, 1., .36).astype(np.float32)
    pinch = min(1., max(0., s.togo/8))
    voice = max(h.level, np.exp(-v["age"]/.42))
    # The keyhole is cut out of an enamel plate. Its round eye and long
    # slit travel together. The opposite plate comes in on the response.
    step = (0., .35, -.23, .14)[n//4%4]
    v["latch"] += (step-v["latch"])*(1-np.exp(-dt/.24))
    sway = .21*np.sin(t*.65)+v["latch"]*(.6+go*.4)
    d = y-.22-sway*np.where((x>0) & bool(invert),-1.,1.)
    radius = .22+.19*low+.09*e.thump
    same = x*side>0
    eye = abs(d)
    frame = ((eye < radius+.175) & (eye > radius)) | ((d < -radius) & (d > -1.02) & v["outside"])
    active = np.where(same, 1., .38+.62*answer)
    post = v["post"] & front
    light(rgb, c["iron"] if not ghost else c["ghost"],
          post*frame*strength*active*(.45+.5*go))
    light(rgb, c["ghost"], post*(abs(eye-radius)<.067)*strength*(.55+.43*low))

    # The kick drives the two halves of the sill apart. The bass bends the
    # front ends up the jambs. On alternate phrases the stroke reverses.
    r = abs(u)
    floor = v["rails"] & (y<0) & ((z>.76) | (((x*side>0) | bool(answer)) & (z>-.75) & (abs(x)>.78)))
    push = min(1., k*1.7)**.64
    at = .09+.79*(1-push if invert else push)
    force = max(0.,min(1.,(1.08-k)*2.6))
    shoe = abs(r-at)<.15+.14*low
    light(rgb,c["soul"], floor*shoe*force*go*(.55+.45*strength))
    light(rgb,c["tongue"],floor*(abs(r-at)<.048)*go*force*strength)
    heel = (y < -.82+.55*low) & (y > -1.03+.26*low)
    light(rgb,c["soul"], heel*v["post"]*go*strength)
    # Twin bolts on the clap. Top corners rattle with the hats.
    top = v["rails"] & (y>0) & (front | (((x*side<0) | bool(invert)) & (z>-.75) & (abs(x)>.78)))
    slide = min(1.,clap*2.4)
    gap = abs(r-(.88-.8*slide))
    snap = max(0.,1-clap*.94)*go
    light(rgb,c["ghost"], top*(gap<.28)*snap*(.5+.65*strength))
    light(rgb,c["edge"],top*(gap<.095)*snap*strength)
    hat = max(0.,1-abs(f.audio.beat-.51)*5)*min(1.,e.air*3)
    trim = v["corners"] & front & (v["diagonal"] == bool(answer))
    light(rgb,c["edge"],trim*(y>0)*hat*go*strength)
    light(rgb,c["iron"],v["corners"]*front*(x*y*(1-2*answer)>0)*strength*(.35+.64*low)*go)

    # In the break a second silhouette rocks behind the flame. Leave
    # its centre black and let the voice draw the two blue wards apart.
    if quiet>.08:
        opening = .21+.39*v["pull"]+.12*np.sin(.65*t)
        ward = v["rails"] & (front | ((abs(x)>.78) & (z>-.36) & same))
        light(rgb,c["soul"],ward*(abs(r-opening)<.235)*quiet*(.48+.21*voice))
        light(rgb,c["iron"],v["corners"]*front*(x*y*(1-2*answer)<0)*quiet*.63)

    # A hollow cast of the front frame. Whole for two beats, then strips
    # peel from it, first down, then inwards, then diagonally.
    if ghost:
        peel = (y, abs(x)+.23*y, x-y, abs(y)+.33*x)[act]
        torn = np.sin(5.3*peel+t*(1-2*answer)*2.5) > -.13
        outline = v["rim"] & (v["outside"] | v["diagonal"])
        light(rgb,c["ghost"],outline*(torn | (s.since<2))*(.55+.39*burst))
        light(rgb,c["iron"],v["rails"]*(abs(x)>.78)*(z>.0)*torn*go*.68)
    rgb *= s.light*(.26+.74*pinch)*(1-.25*voice)

    # Each word stretches the wick into a ragged tongue. A long vowel
    # trembles across the lintel. At the drop it is pulled right through.
    path = v["arch"] if side<0 else 6-v["arch"]
    tip = 1.18+sway+.45*v["pitch"]+v["pull"]*(1.2+.35*act)
    if ghost and invert:
        path = 6-abs(2*path-6)
    if s.since < 4:
        path = v["arch"] if s.drops%2 else 6-v["arch"]
        tip = .9+6.5*(s.since%2)/2
        if s.since >= 2:
            path = 6-path
    lick = .15*np.sin(v["lane"]*12+t*4.7)+.11*np.sin(9*path-5*t)
    tail = tip-path+lick
    wide = (.81+.66*voice+.25*low+1.25*burst)*(.5+.5*pinch)
    fire = v["face"]*np.clip((wide-tail)*4,0,1)*np.clip(tail*8,0,1)
    heat = s.hero_light*(.47+.53*pinch)
    rgb[np.flatnonzero(fire>.35)] *= .26
    light(rgb,c["soul"],fire*heat*(.83+.46*voice))
    light(rgb,c["tongue"],fire*(tail<.16+.34*voice+.19*burst)*heat*(.49+.8*voice+.42*burst))
    if answer or burst:
        light(rgb,c["soul"],v["face"]*(abs(6-path-tip)<.32+.41*burst)*go*.72*heat)
    output[v["keep"]] += rgb*min(1.,.14+3*f.energy)
