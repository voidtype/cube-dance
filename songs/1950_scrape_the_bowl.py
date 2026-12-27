"""A tilted mixing bowl, raspberry and pistachio folded together. The
synth plays the wooden spoon, leaving clean finger marks in the batter.
The first drop scrapes four ways to a shiny rim in four beats. A second
batch rolls inside out. The last is two spoons beating in opposition."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Lick The Rainbow - Original Mix", "artist": "Mord Fustang", "bpm": 128.0, "seconds": 422}
SWATCHES = {"berry": "#f40755", "nut": "#88e531", "spoon": "#fc780a", "cream": "#fff5c0"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    face = a.corner | a.post | (np.abs(x)<np.abs(z))
    # Unwrap the bowl. Each of its four quarters takes in half of
    # each neighbouring beam. Connecting rails are the fold at the lip.
    u = np.where(np.abs(x)>np.abs(y), np.where(x>0, 2-y, 6+y),
                 np.where(y>0, x, 4-x))
    u = np.where(face, u, np.sign(x)*(2-np.sign(y)) + .47*z)
    radius = np.maximum(np.abs(x), np.abs(y))
    tilt = .48*z + .16*x + .12*y + .63*(radius-.9)
    return dict(score=Score(), hero=Hero("lead", 365, 1360), a=a, u=u, tilt=tilt,
                face=face, front=face & (z>0), bridge=~face,
                near=np.where(z>0, 1., .48).astype(np.float32),
                bowl=np.minimum(a.gaps[:,1], a.gaps[:,5])*2,
                lid=np.minimum(a.gaps[:,3], a.gaps[:,7])*2,
                beat=0., spin=0., note=9., kick=9., clap=9., pitch=2,
                side=1, cuts=[], bass=0., syrup=0.)


def add(rgb, tone, gain):
    for j in range(3):
        rgb[:,j] += gain*tone[j]


def wrap(x):
    return x - 8*np.rint(x*.125)


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(hero=Hero("lead", 365, 1360), beat=0., spin=0., note=9.,
                 kick=9., clap=9., cuts=[], bass=0., syrup=0.)
    a, h, u = w["a"], w["hero"], w["u"]
    s = w["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        w.update(beat=0., cuts=[], spin=0.)
    else:
        w["beat"] += dt
    t = w["beat"]
    block = int(t//8)
    act = (block//4 + s.drops)%4
    direction = 1 if block//2%2 == 0 else -1
    opening = max(0., min(1., (12-s.since)/4))
    drive = max(opening, s.drive)
    kind = f.track.phrase.kind if f.track and f.track.phrase else ""
    if kind in ("intro", "down", "outro"):
        drive *= .34
    live = min(1., 3*f.energy)
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt*8))
    bass = w["bass"]
    w["spin"] += direction*dt*(.12+.32*drive+.22*bass)
    for k, hit in (("note",h.note), ("kick",e.kick), ("clap",e.snap)):
        w[k] = 0. if hit else w[k]+dt
    if h.note:
        # The five pitch regions hit five different places on the bowl.
        w["pitch"] = min(4, int(h.pitch*5))
        w["side"] *= -1
    if e.beat and e.beats%4 == 0:
        w["cuts"] = w["cuts"][-1:] + [(w["side"]*(3.35-1.5*w["pitch"]), t)]
    w["cuts"] = [(p,b) for p,b in w["cuts"] if 0 <= t-b < 7.8]
    # Roll one layer over the other. As the bass pumps, the inside
    # colour pushes through the outside, exposing a folded cross section.
    w["syrup"] += dt*(.18+.32*drive)
    swirl = w["syrup"]
    side = u + w["tilt"]*(1 if block%2 else -1)
    if act == 2:
        side = np.abs(side-2) + .7*a.z
    if act == 3:
        side = np.where(a.y<0, -side, side)
    fold = side-w["spin"] + .28*np.sin(2.35*side+swirl)
    count = (2, 3, 2, 4)[act]
    q = fold*(count/8)
    q -= np.rint(q)
    thickness = .092+.054*drive+.039*bass+.112*opening
    cake = np.abs(q) < thickness
    cake &= w["front"] | ((drive>.6) & ((a.y>0) | (block%2==1)) & (w["face"] | (opening>.3)))
    seam = .07*np.sin(3.1*side-swirl*3)+.12*(bass-.5)
    berry = q > seam
    if s.drops==2:
        berry = ~berry
    for p,b in w["cuts"]:
        age = t-b
        clean = np.abs(wrap(u-p-.62*direction*min(1., age*1.4)))
        cake &= clean > min(1.,age*2,7.8-age)*(.22+.23*drive)
    # On the downbeat four hands start scraping at once, meeting
    # at the middle of each beam. Glints on bare metal survive.
    clean = np.abs(u-2*np.rint(u*.5))
    if s.since < 4:
        end = s.since*.25
        cake &= clean < 1-end
        glint = np.abs(clean-1+end)<.123
        add(rgb, c["cream"], glint*w["front"]*(.94-.3*end))
    power = cake*w["near"]*(.62+.21*drive+.19*opening)
    add(rgb, c["berry"], power*berry)
    add(rgb, c["nut"], power*~berry)
    add(rgb, c["cream"], power*(np.abs(q-seam)<.019)*(.25+.63*e.air))
    if drive > .37:
        # Kick scoops both lower corners into the bowl. The clap throws
        # a pair of curved spatters across the opposite rim.
        k = w["kick"]
        if k<1.1:
            rim = w["bowl"] if block%2==0 else w["lid"]
            scoop = np.abs(rim-.09-1.45*k**.77)
            add(rgb, c["berry"], (scoop<.195)*drive*(1-.73*k))
        k = w["clap"]
        if k<.8:
            rim = w["lid"] if block%2==0 else w["bowl"]
            splash = np.abs(rim-.12-1.8*k)
            add(rgb, c["nut"], (splash<.16)*drive*(1-k))
            add(rgb, c["cream"], (splash<.084)*drive*(1-k))
        # Air catches the thin ends of the folds on the depth rails.
        curl = np.abs(a.z-.63*np.sin(swirl*3+a.x*2+a.y))
        add(rgb, c["nut"], w["bridge"]*(curl<.103+.21*bass)*(.36+.54*e.air)*drive)
    rgb *= live*s.light*(.14+.86*np.clip(s.togo/11,0,1)**1.3)*(1-.2*h.level)
    # The spoon presses in and draws a short arc. Silence leaves it
    # slowly turning with the bowl. Pitch stays latched for the stroke.
    tap = np.exp(-w["note"]*3)
    tip = w["side"]*(3.35-1.5*w["pitch"]) + direction*(.46-.66*tap)
    if w["note"] > 1:
        tip += direction*.32*(w["note"]-1)
    offset = wrap(u-tip)
    if s.drops>=3 and drive>.45:
        offset = np.where(np.abs(offset)>2, offset-4*np.sign(offset), offset)
    d = offset*direction
    head = .178+.092*h.level+.115*tap
    spoon = (d>-head-.43) & (d<head)
    handle = (d < -head) & (np.abs(a.z)<.9)
    rgb[w["front"] & (d>-head-.62) & (d<head+.13)] = 0
    spoon &= w["front"] & ~handle
    add(rgb, c["spoon"], spoon*live*s.hero_light*(.82+.18*tap))
    add(rgb, c["cream"], (spoon & (np.abs(d)<head))*live*s.hero_light*(.51+.36*h.level+.19*tap))
