"""Newton's cannon on a blue mountain. Reija's voice lights the pearl at the summit and
gives it a shove. Successive shots clear more of the turquoise ground before they strike.
The bass bends the ground away at the drop. Now the pearl can't land, even at the bottom
of the frame. A second moon in the next orbit runs backwards through the first one's wake.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Metrik - Freefall VIP (feat. Reija Lee)_soundcloud [mp3clan.com]", "artist": "", "bpm": 174.0, "seconds": 281}
SWATCHES = {"pearl": "#fff5dc", "jet": "#ff7640", "night": "#3520eb",
            "ridge": "#02dcad", "air": "#70daff"}
KNOBS = {"gravity": Knob(1, .55, 1.6), "wake": Knob(1, .45, 1.65)}
PADS = {"fire": Pad("fire", "jet"), "twin": Pad("toggle", "pearl")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    # Project the parabolic flight onto the square rim. One unit per side.
    wide = np.maximum(np.abs(x), np.abs(y))
    a, b = x/wide, y/wide
    u = .5*np.where(b >= abs(a), 1+a, np.where(a >= abs(b), 3-b,
                  np.where(-b >= abs(a), 5-a, 7+b)))
    rim = (np.abs(z) > .74) | cube.posts
    i = np.flatnonzero(rim)
    j = np.flatnonzero(~rim)
    return dict(score=Score(), voice=Hero("voice", 290, 1240), rim=i, u=u[i],
                front=(z[i]>0), inner=(wide[i]<.97), depth=j, d=(1-z[j])*.5,
                high=y[j]>0, right=x[j]>0, fly=0., age=10., orbit=999., coast=0.,
                turn=0., shots=0, drops=0,  kick=8., snap=8., echo=1,
                ground=2.55, impact=8., clock=0., low=0., boost=0., flare=0.)


def gap(u, centre):
    off = u-centre
    return off-4*np.rint(off*.25)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",290,1240), fly=0., age=10., orbit=999., coast=0.,
                 turn=0., shots=0, drops=0,  kick=8., snap=8., impact=8.,
                 clock=0., low=0., boost=0., flare=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.22))
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    if e.snap:
        v["echo"] *= -1
    v["flare"] = 1. if h.note else v["flare"]*np.exp(-dt/.55)
    v["boost"] *= np.exp(-dt/.45)
    v["impact"] += dt
    v["age"] += dt
    v["orbit"] += dt
    # Without a phrase grid the first return of sustained sub after a rest is the launch.
    launch = s.drop or (e.drop and v["orbit"]>24)
    if launch:
        v.update(orbit=0., turn=0., drops=v["drops"]+1, kick=0., snap=0., boost=1., coast=1.)
    if s.calm>5 and v["orbit"]>14:
        v["coast"] = 0.
    orbit = v["coast"] > 0
    initial = np.clip((11-v["orbit"])/3,0,1)
    drive = max(s.drive,initial)
    n = int(v["orbit"]) if orbit else e.beats
    act = n//32 % 3
    twin = (orbit and (v["drops"]%2 == 0 or act == 2)) or f.pad["twin"].active
    strength = min(1., .22+3*f.energy)
    low, kick, snap = v["low"], v["kick"], v["snap"]
    fire = f.pad["fire"].pressed
    if orbit:
        if fire or h.note:
            v["boost"] = 1.
        speed = .48+.09*min(5,n//16)+.32*initial+.35*v["boost"]+.16*e.thump
        v["turn"] += speed*dt/f.knob["gravity"]
        ball = v["turn"]
        landed = 0.
    else:
        # Horizontal first, then gravity takes over. Each miss leaves a crater further west.
        if fire or (v["age"]>3.8 and (h.note or e.kick or e.beat)):
            v.update(age=0., shots=v["shots"]+1, boost=1.)
            v["ground"] = 2.04+.23*(v["shots"]%5)
            v["fly"] = (2.35+.25*(v["shots"]%5))*f.knob["gravity"]
        t = min(1., v["age"]/max(.01,v["fly"]))
        ball = v["ground"]*(.62*t+.38*t*t)
        landed = max(0.,v["age"]-v["fly"])
        if 0 < landed <= dt:
            v["impact"] = 0.
        if landed > .48:
            ball = 0.
    i, u, front = v["rim"], v["u"], v["front"]
    inner = v["inner"]
    # The summit is cut in two blue strata. In free fall they peel off and
    # become the far limb of the planet, always just beyond the projectile.
    hill = 3.53 if not orbit else ball-1.07
    strata = gap(u,hill)
    reach = .34+.18*low+.07*np.sin(v["clock"]*.64)
    basalt = (abs(strata)<reach)*(~inner | (abs(strata)<reach*.63))
    ground = 2.51+.18*np.sin(.43*v["clock"]) if not orbit else ball+1.45
    distance = abs(gap(u,ground))
    rim = .24+.32*low+.10*drive
    crest = (distance<rim) & (distance>rim*.36)
    back = np.where(front,1.,(.20+.26*drive)*(inner if act == 1 else ~inner)*orbit).astype(np.float32)
    shade = (.53+.29*drive+.24*initial)*back
    layer = np.zeros((len(i),3),np.float32)
    def light(surface, tone, a):
        for channel in range(3):
            surface[:,channel] += tone[channel]*a
    light(layer,c["night"],basalt*shade)
    light(layer,c["ridge"],crest*shade*(.58+.38*low))
    # Kick and collision split the ground symmetrically. Snare ejects a
    # pair of opposing arcs of hot gas from the barrel or from the moon.
    impact = min(kick,v["impact"])
    ring = np.abs(distance-(.12+1.95*impact))
    shock = (ring<.145)*max(0.,1-impact*.95)*(.35+.65*drive)
    shell = gap(u,ball if orbit else 0.)
    exhaust = abs(abs(shell)-(.23+1.7*snap))
    light(layer,c["ridge"],shock*back)
    light(layer,c["jet"],(exhaust<.13)*max(0.,1-snap)*back*(.32+.62*drive))
    j, d = v["depth"], v["d"]
    upper = v["high"] ^ bool(n//16%2 and orbit)
    wave = np.where(upper,snap,kick)
    target = wave*1.05
    plume = np.clip(1-abs(d-target)/.19,0,1)
    wake = (d<.22+.19*low)*(d>.15)*orbit*(~upper | (v["right"]==(v["echo"]>0)))
    rgb[j] += c["night"]*(wake*(.25+.56*drive))[:,None]
    rgb[j] += (np.where(upper[:,None],c["jet"],c["ridge"])*plume[:,None])*(.34+.62*drive)
    if initial:
        # The mountain unrolls into a second, receding orbit.
        arc = gap(u,-.62*ball)
        light(layer,c["air"],(~front)*(abs(arc)<.68)*initial*.83)
        rgb[j] += c["ridge"]*((abs(d-(.5+.28*np.sin(3*ball)))<.19)*initial*.74)[:,None]
    layer *= s.light*(.34+.66*min(1.,s.togo/8))*(1-.17*h.shine)
    rgb *= s.light
    # Pearl, orange corona and a long taper with a clean black notch before the head.
    for copy in range(1+int(twin)):
        pos = ball if not copy else (2-ball if orbit else 4-ball)
        r = gap(u,pos)*(-1 if copy else 1)
        visible = 1. if orbit or landed<.48 else .58+.34*h.level
        radius = .089+.065*h.level+.05*v["flare"]+.04*initial
        length = (.52+.28*drive+.31*initial)*f.knob["wake"]
        tail = np.clip(1+r/length,0,1)*(r< -radius-.065)
        if not orbit:
            tail *= min(1.,ball*1.3)
        if n//8%2 and orbit:
            tail *= 1-.70*((-r*5)%1<.32)
        focus = front*visible*s.hero_light
        light(layer,c["air" if copy else "jet"],tail*focus*.97)
        light(layer,c["jet"],(abs(r)<radius+.043)*focus*.58)
        light(layer,c["pearl"],(abs(r)<radius)*focus*(.83+.52*h.level))
    rgb[i] = layer
    rgb *= strength
