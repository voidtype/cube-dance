"""Skyline. A protected view of St Paul's, folded over the edges of the city.
A fine gold sightline from the front pavement climbs to the dome. The lead skips
up it a storey at a time. Blue glass grows around it, stopping dead at its edge.
The short first drop gilds the entire route. The next peels the towers back to
reveal a second route, the last sends sunlight back down through both at once.
In a break only the lantern, the sightline and a few occupied floors remain.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Skyline", "artist": "Camo & Krooked, Camo, Krooked", "bpm": 175.0, "seconds": 277}
SWATCHES = {"glass": "#124aff", "smoke": "#394398", "edge": "#1dffcf",
            "sun": "#ffae17", "lantern": "#fff4bc"}
KNOBS = {"storeys": Knob(1., .5, 1.45), "view": Knob(1., .45, 1.9)}
PADS = {"gild": Pad("fire", "sun"), "other bank": Pad("toggle", "edge")}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    outer = (np.abs(cube.xyz) > 1.27).sum(1)
    # The two ways round the front square share a last leg to the dome.
    paths = []
    for corners in ((1, 5, 7, 6), (1, 3, 7, 6)):
        d = np.full(cube.n, -5., np.float32)
        for j, (a, b) in enumerate(zip(corners, corners[1:])):
            ix, u = cube.route(a, b)
            d[ix] = j + u
        paths.append([(ix, d[ix]) for ix in (np.flatnonzero(d>=0), np.flatnonzero((d>=0)&(d<2)))])
    post = np.flatnonzero(cube.posts & ((z > .5) | (outer >= 2)))
    foot = np.flatnonzero(cube.rails & (y < .5) & ((z > .8) | ((x < .2) & (outer >= 1))))
    head = np.flatnonzero(cube.rails & (y > .5) & ((z > .8) | ((x < .2) & (outer >= 1))))
    return dict(score=Score(), hero=Hero("lead", 290, 860), g=g, paths=paths,
                wire=((outer >= 2) & ~g.corner) | cube.diagonals, post=post, foot=foot, head=head,
                side=np.where(x > .5, 1., -1.).astype(np.float32),
                street=np.where(abs(g.x) < abs(g.z), x, z),
                height=y, face=np.where(z > .78, 1., .52).astype(np.float32),
                dome=g.gaps[:, 6], clock=0., beat=0, lift=9., clap=9., sweep=99.,
                tone=0., step=0, focus=.5, echo=-2., note=9., low=0., drop=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 290, 860), clock=0., beat=0, lift=9., clap=9.,
                 sweep=99., note=9., step=0, low=0., drop=0, echo=-2.)
    h, g = v["hero"], v["g"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt / s.span
    v["clock"] += b
    if s.drop:
        v.update(beat=e.beats, drop=s.drops, step=0)
        if f.track and f.track.phrase:
            v["drop"] = sum(p.kind == "chorus" and (j == 0 or f.track.phrases[j-1].kind != "chorus")
                            for j, p in enumerate(f.track.phrases) if p.time <= f.track.elapsed)
    v["sweep"] = 0. if s.drop or f.pad["gild"].pressed else v["sweep"] + b
    v["lift"] = 0. if e.kick or s.drop else v["lift"] + b
    v["clap"] = 0. if e.snap else v["clap"] + b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    n, t, k, clap = e.beats-v["beat"], v["clock"], v["lift"], v["clap"]
    age = v["sweep"]
    fan = min(1., max(0., (10-age)/2))
    go, low = max(s.drive, fan), v["low"]
    turn = (n//8 + v["drop"]) % 2
    bank = (n//16 + (v["drop"] == 2) + f.pad["other bank"].active) % 2
    act = (s.scene + v["drop"]) % 3
    twin = (v["drop"] >= 2 and age < 8) or (s.storm > .65 and act == 0 and turn)
    build = max(0., 1-s.togo/16)
    # The skyline is terraced in floors. Bass pushes it up and the snare
    # makes adjoining buildings lean in opposite directions.
    i = v["post"]
    x, y, z = v["side"][i], v["height"][i], g.z[i]
    wave = np.sin(t*(.42+.41*go) + x*1.7 + z*1.2)
    sway = x*(.055*wave + .16*np.exp(-clap/.32)*(1-2*turn))
    race = min(1., age/1.6)
    roof = (.19 + .26*go + .24*low + .13*wave + .16*build + sway
            - fan*(.35*(1-race)+.17*np.cos(age*1.55+x))) * f.knob["storeys"]
    roof = np.minimum(.91, np.maximum(.18, np.floor(roof*13)/13))
    gap = roof-y
    floors = (y*13 + (.21 if act == 1 else 0)) % 1
    windows = (floors < .50) & (gap > .025)
    weight = v["face"][i]*(.43+.53*go)
    rgb[i] += c["glass"]*(windows * weight * (.67+.32*low))[:, None]
    rgb[i] += c["edge"]*((abs(gap)<.035)*weight)[:, None]
    # The kick sends a bright lift through the floors, braking at the roof.
    lift = (np.abs(y-np.minimum(.12+k*1.25, roof)) < .08)*(max(0., 1-k)*go)
    rgb[i] += c["edge"]*lift[:, None]

    i = v["foot"]
    d = v["street"][i]
    centre = abs(d-.5)
    foundation = abs(centre-.42*min(1., k*1.9)) < .065+.03*low
    blocks = (d*(6+2*turn) % 1 < .44) & (centre < .12+.19*low)
    rgb[i] += c["glass"]*((.25+.53*go)*blocks)[:, None]
    rgb[i] += c["edge"]*(foundation*go*max(0., 1-k)*.88)[:, None]
    # The horizon is reflected in the upper glass, split by each snare.
    i = v["head"]
    d = v["street"][i]
    cut = abs(d-.5) if turn else .5-abs(d-.5)
    roofline = (d*7 % 1 < .58) & (cut < .09+.21*low)
    rgb[i] += c["smoke"]*((.25+.57*go)*roofline)[:, None]
    rgb[i] += c["edge"]*((abs(cut-.61*clap)<.085)*go*max(0., 1.1-clap))[:, None]
    hat = max(0., 1-abs(f.audio.beat-.5)*5)*e.air
    rgb[g.corner & f.cube.diagonals & (g.y>0)] += c["edge"]*hat*go
    rgb *= s.light*(1-.78*build**2)

    # One distinct pool of sunlight for every lead attack. A sustained
    # pitch change moves it too. The previous reflection dies in its wake.
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["tone"])>.17 and v["note"]>.26):
        v["step"] += 1
        v["tone"], v["note"], v["echo"] = h.pitch, 0., v["focus"]
        v["focus"] = .22 + .52*((v["step"]+turn)%4) + .24*h.pitch
    shine = max(h.level, np.exp(-v["note"]/.46))
    for j in range(2 if twin else 1):
        i, u = v["paths"][bank ^ j][j]
        back = (v["drop"] >= 3) ^ bool(j)
        dist = 3-u if back else u
        ray = abs(u-v["focus"])
        hot = np.clip((.117*f.knob["view"]+.075*shine-ray)*28, 0, 1)
        gleam = (abs(u-v["echo"])<.106)*np.exp(-v["note"]/.6)
        flood = (dist < .42+age*2.8)*fan*((age < 1.3) | (np.cos(15*u-age*3) > .05))
        flare = np.clip((.35-abs(dist-.15-age*2.8))*8, 0, 1)*fan
        open_view = v["wire"][i] | (flood>.1) | (hot>.03) | (gleam>.2)
        rgb[i] *= (~open_view)[:, None]
        sun = (.25+.27*go)*v["wire"][i]+flood*(.54+.14*np.cos(6*u-3*age))
        rgb[i] += (c["sun"]*(sun+.35*gleam)[:, None] +
                   c["lantern"]*(hot*(.37+.83*shine)+flare)[:, None])*s.hero_light*(1-.55*build)
    d = v["dome"]
    rgb[(d<.094) | (abs(d-.176)<.02)] = c["lantern"]*(.54+.42*shine)*s.hero_light
    rgb *= min(1., .18+3*f.energy)
