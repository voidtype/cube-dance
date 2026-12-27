"""Dazed. A green face tries to keep both eyes on a star above its head.
The lead jerks the pupils about, a kick jabs the chin, a clap makes one eyebrow jump.
The first blow knocks the eyes out of step and leaves stars wheeling overhead.
The next makes them see double. On the last the stars run down into the chin."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Dazed", "artist": "Feed Me", "bpm": 128.0, "seconds": 403}
SWATCHES = {"eye": "#85ff02", "lid": "#0ac530", "bruise": "#7512ff",
            "star": "#ffe02c", "glint": "#fffbd0"}
KNOBS = {"vertigo": Knob(1, .1, 2.4), "pupil": Knob(.14, .06, .26)}
PADS = {"bonk": Pad("fire", "star"), "double": Pad("hold", "eye")}


def setup(cube):
    x, y, z = cube.xyz.astype(np.float32).T
    r = np.maximum(abs(x), abs(z))
    u, v = x/r, z/r
    ring = np.where(v >= abs(u), u, np.where(u >= abs(v), 2-v,
                    np.where(-v >= abs(u), 4-u, 6+v))) % 8
    jaw = np.flatnonzero(cube.rails & (y<0) & (z>-.9))
    base = np.where(abs(x[jaw])<abs(z[jaw]),x[jaw],z[jaw])
    return dict(base=base, hero=Hero("lead", 320, 860), score=Score(),
                post=np.flatnonzero(cube.posts), roof=np.flatnonzero(cube.rails & (y>0)),
                jaw=jaw, joints=np.flatnonzero(cube.corners & (z>0)),
                x=x, y=y, z=z, ring=ring, diag=cube.diagonals,
                pitch=.42, note=9., kick=9., slap=9., punch=99., side=1,
                spin=0., roll=0., block=0, act=0, bass=0.)


def paint(rgb, i, tone, light):
    j = np.flatnonzero(light>.003)
    if j.size:
        rgb[i[j]] += tone * light[j,None].astype(np.float32)


def render(f, rgb):
    a, c = f.state, f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",320,860), pitch=.42, note=9., kick=9., slap=9.,
                 punch=99., spin=0., roll=0., act=0, block=0, bass=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop:
        a["block"], a["act"] = e.beats, s.drops
        if f.track and f.track.phrase:
            ph = f.track.phrases
            a["act"] = sum(p.kind=="chorus" and (not j or ph[j-1].kind!="chorus")
                           for j,p in enumerate(ph) if p.time <= (f.track.elapsed or 0)+.08) or s.drops
    n = e.beats-a["block"]
    mirror, cross = n//8%2, n//16%2
    act = a["act"]
    scene = (s.scene + act)%4
    a["punch"] = 0. if s.drop or f.pad["bonk"].pressed else a["punch"]+db
    age = a["punch"]
    daze = max(min(1.,max(0.,(12-age)/3)),s.storm if act else 0.)
    go = max(s.drive, daze)
    double = f.pad["double"].held or daze>.52 and (act==2 or scene==0)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["slap"] = 0. if e.snap else a["slap"]+db
    if e.snap:
        a["side"] *= -1
    a["note"] += db
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.16 and a["note"]>.19):
        a.update(note=0.,pitch=h.pitch)
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-db/.105))
    bass = a["bass"]
    way = (-1 if mirror else 1)*(-1 if f.reverse else 1)
    a["spin"] += db*way*(.32+go*.66+daze*.97+.54*e.crack)*f.knob["vertigo"]
    a["roll"] += db*(.41+2.3*daze+.72*bass)*f.knob["vertigo"]
    wobble = np.sin(a["roll"])
    shot = np.exp(-a["note"]/.36)
    hit = np.exp(-a["kick"]/.34)
    slap = np.exp(-a["slap"]/.44)
    gain = min(1.,.23+3.2*f.energy)
    build = np.clip(s.togo/9,0,1)
    world = gain*s.light*(.23+.77*build)*(1+.39*max(0.,1-age/10))
    x,y,z = a["x"],a["y"],a["z"]

    # The low end pulls the two halves of a crooked jaw apart.
    i = a["jaw"]
    u = a["base"]
    bite = (.11+.38*bass)*(.7+.3*go)
    offset = .26*wobble if scene in (0,2) else 0.
    d = abs(u-offset)
    gum = (d>bite*.55)&(d<bite+.19)
    jab = abs(abs(u)-.86+min(1.,a["kick"]*2)*.8)<.21
    depth = np.where(z[i]>.8,1.,.24+.4*go)
    paint(rgb, i, c["bruise"], ((.37+.52*bass)*gum*depth*world))
    paint(rgb, i, c["lid"], (jab*go*(1-.76*gum)*min(1.,max(0.,1.6-2*a["kick"]))*world))

    # The whack rocks one side at a time. The crossed trusses are the stars.
    i = a["joints"]
    high = y[i]>0
    active = x[i]*a["side"]>0
    twinkle = abs((a["ring"][i]-a["spin"]+1)%2-1)<.35
    cap = (active & high & ~a["diag"][i])*(.26+.7*slap)*go
    cheek = (~high & (active ^ bool(mirror)))*(.24+.62*hit)*go
    paint(rgb, i, c["bruise"], ((cap+cheek)*world))
    stars = a["diag"][i] & (high | (act==3)) & (twinkle | (age<.7))
    paint(rgb, i, c["star"], (stars*daze*world*.9))

    # A single jumping star splits into a moving constellation with broken tails.
    i = a["roof"]
    u = a["ring"][i]
    star = (a["pitch"]-.5)*1.38+.15*wobble
    gap = abs((u-star+4)%8-4)
    period = 2. if not double else 4/3
    trail = ((a["spin"]-u)*way+.12)%period
    comet = (trail<.25)+.46*((trail>.32)&(trail<.64))+.22*((trail>.71)&(trail<.86))
    paint(rgb, i, c["star"], (comet*world*(.11+.72*daze)*(.36+.64*(z[i]>0))))
    brow = abs(abs(x[i])-(.76-.53*slap))<.19
    paint(rgb, i, c["bruise"], (brow*(z[i]>.9)*go*(.44+.56*slap)*world))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    paint(rgb, i, c["glint"], ((abs(z[i])<.88)*(trail<.19)*hat*world))
    paint(rgb, i, c["glint"], ((gap<.125+.14*shot)*s.hero_light*gain*(.55+.52*shot)))

    # Hollow eyes. The iris jumps to each new pitch and the lids roll away from it.
    i = a["post"]
    front = z[i]>0
    side = np.sign(x[i])
    tilt = wobble*side if not cross else np.cos(a["roll"]+side*1.15)
    centre = .08+.37*(a["pitch"]-.48)+.33*tilt*daze+.18*hit-.14*slap*side
    if scene==3:
        centre -= .28*side*np.cos(a["roll"]*.5)
    d = y[i]-centre
    if double:
        d = abs(d)-.4
    aperture = (.24 if double else .33+.14*bass+.07*go)*(.89+.11*build)
    pupil = f.knob["pupil"]*(.65 if double else 1.)
    off = (.20 if not double else .10)*np.sin(a["roll"]*.7+side*daze)
    iris = abs(d-off)
    eye = (abs(d)<aperture)&(iris>pupil)
    lid = (abs(d)>aperture+.06)&(abs(d)<aperture+.19)
    depth = np.where(front,1.,.05+.30*daze)
    paint(rgb, i, c["lid"], (lid*front*world*(.46+.43*go)))
    paint(rgb, i, c["eye"], (eye*depth*gain*s.hero_light*(.41+.18*go+.17*h.level+.16*shot)*(.52+.48*build)))
    paint(rgb, i, c["glint"], ((iris>pupil)&(iris<pupil+.115)&eye&front)*(.31+.75*shot)*gain*s.hero_light)
    if act==3 and daze>.4:
        fall = (y[i]*1.55+a["spin"])%1 < .18
        paint(rgb, i, c["star"], (fall*(abs(d)>aperture+.2)*depth*world*.75))
