"""Glitz at dinner. A brass finial sits between curved peacock reflections on a silver
cloche. The horns bang the lid down against a pleated cloth and it bobs back up.
The drop flings it overhead and two ivory spats step out, gold toe and separated heel.
They tap up the sides, cross and change places. Next time they dance on the ceiling too."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Glitz At The Ritz", "artist": "Jules Gaia", "bpm": 128.0, "seconds": 125}
SWATCHES = {"brass": "#ff9909", "silk": "#fff4db", "peacock": "#00bcab", "blue": "#00518d"}
KNOBS = {"stride": Knob(1., .55, 1.45), "polish": Knob(1., .3, 1.7)}
PADS = {"toss": Pad("fire", "brass"), "duet": Pad("toggle", "silk")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance from the button over the crown and down either shoulder.
    upright = cube.posts | cube.corners
    side = cube.rails & (abs(z) < abs(x))
    arch = np.flatnonzero((upright | (cube.rails & ~side & (y > 0))))
    hem = np.flatnonzero(cube.rails & (y < 0))
    roof = np.flatnonzero(cube.rails & (y > 0))
    u = np.where(upright, np.sign(x)*(1.-.5*y), .50*x)
    return dict(hero=Hero("stab", 390, 1250), score=Score(), arch=arch, u=u[arch],
                front=z[arch]>0, hem=hem, roof=roof, x=x, z=z, side=side,
                flat=np.where(side,z,x), outside=(np.abs(x)+np.abs(z)>1.86)[arch],
                kick=9., snap=9., hit=9., toss=99., clock=0., turn=0., start=0,
                step=0, foot=np.array([-.32,.32]), target=np.array([-.32,.32]),
                tap=np.full(2,9.), tilt=1., pitch=.5)


def light(rgb, i, tone, a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += tone * a[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9., snap=9., hit=9., toss=99., step=0, start=0, encore=False,
                 hero=Hero("stab",390,1250))
        v["foot"][:] = v["target"][:] = (-.32,.32)
        v["tap"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, step=0)
    n = e.beats-v["start"]
    if s.drop and f.track and f.track.phrase:
        v["encore"] = any(p.kind == "chorus" and p.time < f.track.phrase.time
                          for p in f.track.phrases)
    other = s.drops > 1 or (s.drops and v.get("encore",False))
    v["clock"] += b
    for key, event in (("kick", e.kick or s.drop), ("snap", e.snap), ("hit", h.note),
                       ("toss", s.drop or f.pad["toss"].pressed)):
        v[key] = 0. if event else v[key]+b
    if e.snap:
        v["tilt"] *= -1
    if h.note:
        v["pitch"] = h.pitch
    k, clap, hit, toss = v["kick"], v["snap"], v["hit"], v["toss"]
    reveal = min(1.,max(0.,(9.-toss)/2))
    go = max(s.drive,reveal)
    dance = reveal or (s.drops and (s.drive>.35 or s.storm>.6))
    act = (s.scene + 2*int(bool(other)))%3
    swing = (-1 if n//8%2 else 1)
    v["turn"] += b*(.32+.46*go+.64*e.rumble)*swing*f.knob["polish"]
    alive = min(1.,.14+3*f.energy)
    # Horn shuts the lid. A spring in the rim makes it rebound twice.
    bounce = .18*(1-np.exp(-hit*2))+.34*np.sin(4.6*hit)**2*np.exp(-hit*1.9)
    lift = bounce + .16*e.rumble + .10*np.sin(v["clock"]*1.4)
    if dance:
        lift = .92 + .24*np.sin(v["turn"]) if toss>2 else min(1.15,1.7*toss)
    i, u, front = v["arch"], v["u"], v["front"]
    a = abs(u)
    rim = 1.43-lift + .085*np.sign(u)*v["tilt"]*e.crack
    gap = rim-a
    weight = np.where(front,1.,(.19+.24*go)*v["outside"]).astype(np.float32)
    # Convex mirror. Two narrow windows bow around a wider reflection of the room.
    reflect = (u+.23*u*u*u)*4.4 + v["turn"] + .68*np.sign(u)*e.rumble
    streak = np.sin(reflect)
    mirror = (gap>.08)*(a>.12)*weight*(front | (go>.45))
    light(rgb,i,c["peacock"],mirror*(streak>.25)*(.42+.28*go+.25*e.rumble))
    light(rgb,i,c["brass"],mirror*(streak<-.82)*(.52+.4*h.level))
    light(rgb,i,c["silk"],mirror*(abs(streak-.55)<.12)*(.61+.29*e.air))
    light(rgb,i,c["brass"],(a<.135)*weight*(.58+.54*e.thump))
    light(rgb,i,c["silk"],(abs(gap)<.058)*weight*(.68+.38*e.crack))
    # A snare flicks the lid's reflection from one side of the ceiling to the other.
    j = v["roof"]
    d = v["flat"][j]*v["tilt"]
    cut = abs(d+.78-2.6*clap)<.33
    light(rgb,j,c["brass"],cut*max(0.,1-clap)*(.52+.48*go))
    if toss < 3:
        trail = 1.-v["z"][j] - (toss-.48)*1.1
        light(rgb,j,c["silk"],(abs(trail)<.37)*v["side"][j]*.94)
    # The cloth. A kick kicks up the pleats from underneath, bass spreads the satin.
    j = v["hem"]
    d = v["flat"][j]
    fold = np.cos(d*13.+.84*np.sin(v["turn"])+2.2*e.thump)
    hem = np.where(v["z"][j]>.7,1.,.20+.42*go).astype(np.float32)
    light(rgb,j,c["silk"],(fold>.54-.24*e.rumble)*hem*(.38+.35*e.rumble))
    light(rgb,j,c["brass"],(abs(abs(d)-1.55*k)<.31)*max(0.,1-k)*(.55+.56*go))
    leg = 1.5-a
    light(rgb,i,c["blue"],(leg<.035+.36*e.rumble)*weight*(.46+.57*go))
    light(rgb,i,c["peacock"],(abs(leg-1.25*k)<.18)*weight*max(0.,1-k)*go)
    if dance:
        # Leave black leather around the toe and heel, even over the white cloth.
        # The heel stays behind while the toe changes direction. The two alternate
        # on low hits, with short extra steps between them on the horns.
        v["tap"] += b
        if e.kick or h.note or s.drop:
            v["step"] += 1
            foot = v["step"]%2
            side = 2*foot-1
            idx = v["step"]//2%4
            reach = ((.12,.41,.76,.44),(.82,.34,.54,.18),(.62,.23,.49,.88))[act][idx]
            if n//16%2:
                reach = .82-reach
            if act==1 and idx==2:
                reach = -.19
            v["target"][foot] = side*min(.94,(reach+.08*v["pitch"])*f.knob["stride"])
            v["tap"][foot] = 0.
        v["foot"] += (v["target"]-v["foot"])*(1-np.exp(-b/.115))
        # Unroll the bottom and the two front uprights into one dance floor.
        for ceiling in (False,True):
            if ceiling and not (bool(other) ^ f.pad["duet"].active):
                continue
            j = v["roof"] if ceiling else v["hem"]
            for group, floor, face in ((i, np.sign(u)*(a if ceiling else 2-a), front*(a>.44)),
                                       (j, .50*v["x"][j], ((v["z"][j]>.7)&~v["side"][j]))):
                for foot in range(2):
                    side = 2*foot-1
                    age = v["tap"][foot]
                    pos = v["foot"][foot]*(-1 if ceiling else 1)
                    toe = (floor-pos)*side*swing
                    power = face*(.79+.32*np.exp(-age*3))*(.83 if ceiling else 1.)
                    leather = group[(abs(toe)<.23)&(face>0)]
                    rgb[leather] *= .15
                    light(rgb,group,c["silk"],(abs(toe)<.096)*power)
                    light(rgb,group,c["brass"],((abs(toe-.17)<.044)|(abs(toe+.17)<.029))*power)
        # Scalloped tails fly out above the feet when they strike the boards.
        sash = abs(leg-(.46+.29*np.sin(v["turn"]+np.sign(u)*1.4)))
        light(rgb,i,c["peacock"],(sash<.085+.105*e.rumble)*weight*(.65+.31*reveal))
    rgb *= s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1-.19*h.shine)
    # The brass solo gets its own pair of bells, which open wide on each accent.
    bell = abs(gap) if not dance else abs(leg-(.23+.78*v["pitch"]+.16*np.sign(u)*swing))
    blast = max(np.exp(-hit/.38),.66*h.level)
    light(rgb,i,c["brass"],(bell<.09+.21*blast)*front*blast*1.28*s.hero_light)
    light(rgb,i,c["silk"],(bell<.069)*front*blast*s.hero_light)
    rgb *= alive
