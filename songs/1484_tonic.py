"""Blacklight tonic. Square chips bob in a blue glass under a wheel of lime.
The high line turns one chip at a time to show its brilliant cut edge. Kicks
dent the bottom of the glass, snares knock the rim and the bass tips the drink.
At the drop another block plunges in, throwing the tonic up over the lip.
The second plunge splits the ice and sends opposite tides down the two sides."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Tonic", "artist": "Futurebound, ShockOne", "bpm": 175.0, "seconds": 328}
SWATCHES = {"uv": "#3020ff", "blue": "#007aff", "edge": "#37eaff",
            "glint": "#edffff", "rind": "#96ff00", "pith": "#e0ff65"}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz / 1.3).T.astype(np.float32)
    rail = np.abs(x) < np.abs(z)
    flat = np.where(rail, x, z)
    front = np.flatnonzero((z > .72) & (x > .32) & (y > .32))
    glass = np.flatnonzero((z > .72) | ((z < -.76) & (x*y > 0)))
    # Distance down the outside of the glass from the middle of the rim.
    path = np.where(g.post, 2-y, np.where(y > 0, abs(flat), 4-abs(flat)))
    return dict(hero=Hero("lead", 335, 875), score=Score(), x=x, y=y, z=z,
                glass=glass, front=front, path=path, flat=flat, lane=g.lane.astype(np.float32),
                rim=np.flatnonzero((y > .78) & ~g.post), base=np.flatnonzero((y < -.78) & ~g.post),
                uprights=np.flatnonzero(g.post & ((z>0) | (x>0))), grain=g.grain, rail=rail,
                lime=np.sqrt((x-.94)**2+(y-.94)**2+(z-.94)**2),
                turn=np.zeros(2), target=np.zeros(2), shine=np.zeros(2), tilt=0.,
                clock=0., kick=8., snare=8., side=0, start=0, round=0, low=0.)


def paint(rgb, idx, colour, light):
    active = np.flatnonzero(light > .009)
    rgb[idx[active]] += light[active, None] * colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 335, 875), clock=0., kick=8., snare=8., start=0,
                 round=0, low=0., side=0, tilt=0.)
        v["shine"][:] = v["turn"][:] = v["target"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, round=s.drops)
        if f.track and f.track.phrase:
            v["round"] = sum(p.kind == "chorus" and (not j or f.track.phrases[j-1].kind != "chorus")
                             for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.1)
    second = v["round"] >= 2
    n = e.beats-v["start"]
    act, flip, cross = (s.scene+second)%4, (-1 if n//8%2 else 1), n//16%2
    v["clock"] += db
    t, age = v["clock"], s.since
    crash = min(1., max(0., (11-age)/3))
    drive = max(s.drive, crash)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["snare"] = 0. if e.snap else v["snare"]+db
    k, snap = v["kick"], v["snare"]
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.13))
    low = v["low"]
    v["shine"] *= np.exp(-db/.64)
    if h.note or s.drop:
        v["side"] ^= 1
        j = v["side"]
        v["target"][j] += flip*(.47+.72*h.pitch)
        v["shine"][j] = 1.
    v["turn"] += (v["target"]-v["turn"])*(1-np.exp(-db/.16))
    v["tilt"] += (flip*(low-.32)-v["tilt"])*(1-np.exp(-db/.25))

    # Tonic under pressure. A broken meniscus on four posts rolls between the ice.
    i = v["uprights"]
    y,x,z = v["y"][i],v["x"][i],v["z"][i]
    rise = min(1.,s.opened/32)
    wave = .22*np.sin(.78*t+x+z) + .48*v["tilt"]*x
    water = -.47+.55*rise+.29*drive+wave+.15*low
    if age < 6:
        water = np.minimum(1., water+.9*np.sin(np.pi*min(1.,age/5))**2)
    d = water-y
    far = np.where(z>0,1.,.04+.26*drive)
    fizzy = np.sin(16*y-3.1*t+6*v["lane"][i]) > .82
    paint(rgb,i,c["uv"],(d>0)*((d<.16) | fizzy)*far*(.44+.53*low))
    paint(rgb,i,c["blue"],(abs(d)<.065+.085*low)*far*(.56+.34*drive*(act!=2)))
    paint(rgb,i,c["edge"],(abs(d)<.045)*far*.8)
    phase = f.audio.beat if f.audio.beat_confidence > .4 else k%1
    bubbles = (np.abs(np.sin(10*y-3*t+18*v["lane"][i])) < .24) & (d>0)
    paint(rgb,i,c["glint"],bubbles*far*min(1.,e.air*3)*max(0.,1-4*abs(phase-.5)))

    # Kick compresses two deep blue feet into the bottom and throws them apart.
    i = v["base"]
    u = v["flat"][i]
    spread = .05+.75*min(1.,k*1.6)**.6
    gap = abs(abs(u)-spread)
    base = np.where(v["z"][i]>.70,1.,(.12+.45*drive)*(v["x"][i]*flip>0)*(v["z"][i]>-.72))
    paint(rgb,i,c["uv"],(abs(u)<.12+.41*low)*base*(.44+.46*low))
    paint(rgb,i,c["blue"],(gap<.12+.10*drive)*base*max(0.,1.18-k))
    paint(rgb,i,c["edge"],(gap<.063)*base*max(0.,1.-k)*drive)
    # Snare strikes the lip. After the second drop it rings in from both ends.
    i = v["rim"]
    u = v["flat"][i]
    dist = abs(u) if cross ^ second else 1.-abs(u)
    ring = abs(dist-min(1.,snap*1.55))
    power = np.where(v["z"][i]>.70,1.,.52*drive*(v["x"][i]*flip<0)*(v["z"][i]>-.72))*max(0.,1.-snap)*(.28+.72*drive)
    paint(rgb,i,c["blue"],(ring<.24)*power)
    paint(rgb,i,c["edge"],(ring<.13)*power)

    # A block falls edge first, then rolls over. The liquor pours back down
    # as two sheets with a ragged white edge, delayed on one side next time.
    if crash:
        i = v["glass"]
        x,y,z = v["x"][i],v["y"][i],v["z"][i]
        stream = v["path"][i] - np.clip((age-.85-.6*second*(x<0))*.72,0.,4.4)
        side = np.where(z>0,1.,.63)
        paint(rgb,i,c["blue"],(stream>-.28)*(stream<.58)*side*crash*.97)
        paint(rgb,i,c["edge"],(abs(stream-.52)<.10)*side*crash)
        i = v["rim"] if age<6 else v["base"]
        crest = np.sin(v["flat"][i]*7+v["lane"][i]*2-age*2)
        paint(rgb,i,c["edge"],(crest>.08)*(.79*crash)*(v["z"][i]>-.5))

    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # Ice seen through front and back panes. Rotating square cross-sections
    # leave clear centres and two narrow, differently coloured bevels.
    i = v["glass"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    for j,sign in enumerate((-1,1)):
        glint = v["shine"][j]
        bob = np.sin((.27+.22*drive)*t+sign*(1.4+cross)+z*.42)
        cy = .46*bob+.27*sign*v["tilt"]+.17*e.thump*drive
        cx = sign*(.70+.14*np.sin(t*.34+sign)+.11*e.crack)
        if age < 4:
            plunge = min(1.,age/(1.3 if second else 1.7))
            cy = (1.-1.76*plunge**2 if age<1.7 else -.76+1.20*np.sin(1.18*(age-1.7)))
            if second and j == 0:
                cy = -cy
            cx = sign*(.43+.40*plunge)
        elif act == 2:
            cy = .68*np.sin(t*.53+sign*flip)
        elif act == 3:
            cx += sign*.17*np.cos(.8*t)
        a = v["turn"][j]+sign*(.13*t+1.4*min(4.,age))
        dx,dy = x-cx,y-cy
        size = .41+.09*drive+.08*glint+.1*crash
        edge = np.maximum(abs(dx*np.cos(a)+dy*np.sin(a)),abs(dy*np.cos(a)-dx*np.sin(a)))-size
        show = (1. if drive>.46 or j==v["side"] else .08)*np.where(z>0,1.,.34*drive*(act!=2))*(.63+.28*drive+.25*glint)
        paint(rgb,i,c["blue"],(abs(edge)<.116)*show*.82)
        paint(rgb,i,c["edge"],(abs(edge)<.071)*show)
        paint(rgb,i,c["glint"],(abs(edge)<.057)*show*(glint+.52*crash))
    # The slice remains caught on the right corner when the glass empties.
    i = v["front"]
    d = v["lime"][i]
    rgb[i] *= np.clip((d-.46)*9,0,1)[:,None]
    r = .39+.09*h.level+.05*np.sin(t*.5)
    peel = (abs(d-r)<.072) | (d<.16)
    paint(rgb,i,c["rind"],peel*(.68+.30*e.crack))
    paint(rgb,i,c["pith"],(d<r-.07)*(np.sin(36*d+t*.67)>.18)*(.35+.35*h.level))
    rgb *= s.hero_light*(.27+.73*min(1.,max(0.,s.togo/6)))*min(1.,.18+3.6*f.energy)
