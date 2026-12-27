"""Coburn cuts into a rolling news bulletin. The kick shunts the lower headline,
claps tear the upper one in half and a metallic offbeat sets little quote marks.
Every syllable interrupts the type with an enormous red exclamation point.
In the break only a cursor, a line of copy and the announcer survive. The first
alert commandeers both posts and propagates down the wires. The next tips the
marks onto the two headlines and sends the copy up the sides instead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "We Interrupt This Program - Extended", "artist": "Coburn", "bpm": 128.0, "seconds": 384}
SWATCHES = {"desk": "#164aff", "type": "#41afff", "alert": "#ff2906", "paper": "#ffedc8"}
KNOBS = {"scroll": Knob(1, .15, 2), "headline": Knob(1, .5, 1.35)}
PADS = {"interrupt": Pad("fire", "alert"), "rotate": Pad("toggle", "type")}


def setup(cube):
    # Plane of the front page and its distant carbon copy, with four feeds between.
    pages = []
    for z in (1, 0):
        for a,b in ((0,2),(4,6),(0,4),(2,6)):
            i,u = cube.route(a+z,b+z)
            pages.append((i, np.clip((u-.095)/.81,0,1)))
    feeds = []
    for a in (0,2,4,6):
        j,u = cube.route(a+1,a)
        j,u = j[cube.rails[j]],u[cube.rails[j]]
        feeds.append((j,(u-u.min())/np.ptp(u)))
    return dict(score=Score(), hero=Hero("voice",290,1120), pages=pages, feeds=feeds,
                punch=np.zeros(2), side=0, pitch=.5, line=0., jump=0., 
                kick=8., clap=8., signal=16., start=0, low=0., edition=0)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,1120), kick=8., clap=8., signal=16., jump=0., start=0, edition=0)
        v["punch"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, edition=s.drops, line=0., jump=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["edition"] = max(1,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                      for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
    v["signal"] = 0. if s.drop or f.pad["interrupt"].pressed else v["signal"]+b
    t = v["signal"]
    live = min(1.,max(0.,9-t))
    go = max(s.drive,live,.58*e.drive)
    n = e.beats-v["start"]
    act = s.scene%4
    swap = n//8%2
    cross = n//16%2
    extra = v["edition"]>0 and v["edition"]%2==0
    rotate = bool(f.pad["rotate"].active) ^ ((extra ^ (act==2)) and (s.storm>.55 or live>0))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    low = v["low"]
    if e.kick:
        v["jump"] += .19 if not swap else -.19
    shift = v["jump"]*(1-np.exp(-b/.105))
    v["jump"] -= shift
    v["line"] += f.knob["scroll"]*(shift + b*(.05+.21*go)*(-1 if swap else 1))
    v["punch"] *= np.exp(-b/.72)
    if h.note:
        v["side"] ^= 1
        v["pitch"] = h.pitch
        v["punch"][v["side"]] = 1.
    if h.on:
        v["punch"][v["side"]] = max(v["punch"][v["side"]],h.level*.84)
    if s.drop or f.pad["interrupt"].pressed:
        v["punch"][:] = 1.
    dim = s.light*(.20+.80*np.clip(s.togo/8,0,1))
    k,cl = v["kick"],v["clap"]
    hat = e.air*max(0.,1-abs(f.audio.beat-.52)*5)
    # Cable feeds. Bass expands the packets, the alert replaces them from front to rear.
    for j,(i,u) in enumerate(v["feeds"]):
        if not live and (j%2 != swap or go<.25):
            continue
        a = u if (j//2)^cross else 1-u
        packet = (a*(2+swap)-v["line"]*(2+j%2)+.3*j)%1
        width = .13+.26*low
        on = (packet<width)*(.31+.37*low)*go
        if act==3 and j%2:
            on *= (packet>.09)
        rgb[i] += c["desk"]*(on*dim)[:,None]
        if live:
            wave = (u*2-t*(2 if extra else 1)+.5*j*extra)%1
            rgb[i] += c["alert"]*((wave<.31)*.81*live)[:,None]
        if hat>.06:
            rgb[i] += c["paper"]*((abs(packet-.76)<.07)*hat*.78*dim)[:,None]

    for j,(i,u) in enumerate(v["pages"]):
        front, right = j<4,j%2
        title = bool(j%4>=2)^rotate
        if not front and (not title or right!=swap or go<.6 or (act==0 and not live)):
            continue
        ink = 1. if front else .48*go
        if title:
            # Unequal words, with a leading capital and a cursor. The clap
            # opens a split down the middle of the upper line.
            vline = v["line"]*(-1 if right and cross else 1)
            cut = min(1.,cl*2.4)
            shear = np.sign(u-.5)*.35*np.sin(np.pi*cut) if right else 0.
            word = ((u-shear+vline)*(1.65+.55*(act%2)))%1
            copy = (word<.19)|((word>.36)&(word<.45))|((word>.62)&(word<.68))
            if right:
                copy &= abs(u-.5)>.20*np.sin(np.pi*cut)
            strength = (.48+.33*go) if front else .44
            if not right:
                strength *= .65+.35*go
            else:
                strength *= .15+.85*go
            rgb[i] += c["desk"]*(copy*ink*dim*strength)[:,None]
            rgb[i] += c["type"]*((word<.065)*.64*ink*dim)[:,None]
            if right:
                dash = abs(abs(u-.5)-.48*cut)<.105
                power = max(0.,1-cl*1.35)
            else:
                dash = abs(u-(.82 if swap else .18))<.085+.17*low
                power = max(0.,1-k*1.12)
            rgb[i] += c["alert"]*(dash*power*ink*dim)[:,None]
        else:
            # Large, separated full stop and stroke. The bass pushes the stop
            # clear of the mast. On the off page the pieces print in reverse.
            a = 1-u if (cross and right) ^ (not front) ^ (act==3) else u
            weight = v["punch"][right]
            landing = .14*np.sin(np.pi*min(1.,k*1.9))
            dot = .11+landing
            stroke = .36+landing+.12*(1-v["pitch"])
            top = min(.98,stroke+(.15+.19*low+.19*weight+.27*live)*f.knob["headline"])
            stop = abs(a-dot)<.072+.051*low
            bar = (a>stroke)&(a<top)
            if not live and right!=v["side"] and weight<.29:
                bar &= a<stroke+.13
            if act==1 and not live:
                bar &= (a<stroke+.18)|(a>stroke+.24)
            lvl = (.14+.28*go+.17*low)*(.55+.45*(right==swap))
            rgb[i] += c["alert"]*((bar|stop)*lvl*ink*dim)[:,None]
            if front:
                hero = max(weight,.92*live)
                glow = s.hero_light*hero*min(1.,.24+s.togo/5)
                rgb[i] += c["alert"]*(bar*glow)[:,None]
                rgb[i] += c["paper"]*((stop|((a>top-.088)&bar))*glow)[:,None]
                rgb[i] += c["type"]*(stop*go*(1-hero)*dim)[:,None]
    rgb *= min(1.,.15+3*f.energy)
