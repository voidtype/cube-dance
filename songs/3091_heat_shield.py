"""From Deep Space. The capsule is the black bite in the middle of the forward beam.
Copper shoulders curl under it, each bass growl driving the curved heat shield lower.
The snare tears strips off the shield and the kick lights the compressed air below.
On re-entry the bow shock spills onto four sides, then the ceramic goes ice blue and
ticks. On the next pass it rolls over, striking the air one shoulder before the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "From Deep Space", "artist": "Misanthrop, Phace", "bpm": 172.0, "seconds": 296}
SWATCHES = {"char": "#ab1032", "copper": "#ff4906", "plasma": "#ffd09a",
            "ceramic": "#258eff", "ice": "#a4faff"}
KNOBS = {"tilt": Knob(0, -.52, .52), "wake": Knob(1, .42, 1.65)}
PADS = {"reentry": Pad("fire", "copper"), "quench": Pad("hold", "ceramic")}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unfold both shoulders over the top seam, and the wave under the nose
    # onto the floor. A separate coordinate follows each rail into depth.
    cross = np.abs(x) < np.abs(z)
    flat = np.where(cross, x, z)
    return dict(hero=Hero("bass", 78, 263), score=Score(), g=g,
                post=np.flatnonzero(cube.posts), floor=np.flatnonzero(cube.rails & (y < 0)),
                roof=np.flatnonzero(cube.rails & (y > 0)), seam=np.flatnonzero(cube.corners),
                flat=flat, cross=cross, lane=g.lane.astype(np.float32),
                time=0., k=9., shatter=9., strike=9., low=0., hot=99., passes=0,
                waiting=0., prev="", sign=1, home=0, glide=0., start=0)


def bar(d, width):
    return np.clip((width - np.abs(d))*36+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass", 78, 263), k=9., shatter=9., strike=9., hot=99.,
                 passes=0, prev="", waiting=0., start=0, low=0., time=0., glide=0.)
    h, g = v["hero"], v["g"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["hot"] += dt
    v["waiting"] -= dt
    phrase = f.track.phrase.name if f.track and f.track.phrase else ""
    # There are no labelled choruses. Listen for weight at the two bridge
    # exits and the first breakbeat after the thin opening verse.
    exits = (("Bridge", "Verse 5"), ("Verse 1", "Verse 2"))
    if (v["prev"], phrase) in exits:
        v["waiting"] = 2.
    v["prev"] = phrase
    togo = s.togo
    if f.track and f.track.next_phrase and (phrase, f.track.next_phrase.name) in exits:
        togo = (f.track.next_phrase_in or 0.) / s.span
    land = v["waiting"] > 0 and (e.kick or (e.beat and e.rumble > .22) or h.note)
    if s.drop or land or f.pad["reentry"].pressed or (not phrase and e.drop and v["hot"] > 24):
        v.update(hot=0., passes=v["passes"]+1, waiting=0., start=e.beats)
    age = v["hot"]
    n = e.beats - v["start"]
    turn = (n//32 + v["passes"]) % 4
    bank = n//8 % 2
    impact = min(1., max(0., (10-age)/2))
    cold = f.pad["quench"].held or 10 <= age < 16 or (phrase == "Bridge" and age > 20)
    intro = phrase == "Intro" or (phrase == "Verse 1" and not v["passes"] and s.opened < 64)
    go = max(impact, s.drive * (.33 if intro else 1.))
    v["low"] += (max(e.rumble*.87, h.level)-v["low"])*(1-np.exp(-dt/.19))
    low = v["low"]
    v["glide"] += dt * (.15 + go*(.66 + .55*low))
    v["k"] = 0. if e.kick or age == 0 else v["k"]+dt
    v["shatter"] = 0. if e.snap else v["shatter"]+dt
    if e.snap:
        v["sign"] *= -1
    v["strike"] += dt
    if h.note or age == 0:
        v.update(strike=0., home=1-v["home"])
    hit = np.exp(-v["strike"]/.35)
    k, snap = v["k"], v["shatter"]
    t = v["time"]
    ember, skin, tip = (c["ceramic"]*.59, c["ceramic"], c["ice"]) if cold else (c["char"], c["copper"], c["plasma"])
    if intro:
        skin = .73*ember+.27*skin
    power = (.56+.32*go+.29*impact) * (1-.17*hit)
    lean = f.knob["tilt"] + (.12 if turn == 1 else .33)*np.sin(t*np.pi/(4 if bank else 8))
    if v["passes"] >= 2 and impact:
        lean += .47*np.cos(age*np.pi/2)
    # The shock front descends, rebounds and tilts. At speed the strips of
    # the wake separate, each retaining its own velocity.
    height = .51-.61*go-.39*low+(.32 if turn in (0, 2) else .19)*np.sin(t*.72) + impact*.65*np.cos(age*np.pi/2)
    i = v["post"]
    x, y, z, lane = g.x[i], g.y[i], g.z[i], v["lane"][i]
    face = np.where(z > 0, 1., .07 + .50*impact + .40*go*((x > 0) == bool(bank)))
    d = y - height - x*lean - .14*z - .16*(lane-.5)
    wide = .121+.098*low+.19*impact
    wake = d - wide
    plume = (wake > 0)*(wake < (.21+.49*go)*f.knob["wake"])
    shredded = np.sin(wake*(9+4*lane)-v["glide"]*6+lane*8) > (.2 if turn != 3 else -.3)
    rgb[i] += (plume*shredded*face*power)[:, None]*ember
    rgb[i] += (bar(d, wide)*power*face)[:, None]*skin
    rgb[i] += (bar(d+wide*.61, .044+.08*hit)*face*(.32+.67*hit+.3*impact))[:, None]*tip
    if snap < 1.15:
        side = (x*v["sign"]>0) | (impact > .5) | (z < 0)
        peel = bar(d-.14-1.63*snap+.38*lane, .23+.1*go)
        rgb[i] += (peel*side*face*(1-snap/1.15)*(.39+.55*go))[:, None]*tip

    # The air ahead of the capsule parts at the centre of the floor.
    i = v["floor"]
    r = np.abs(v["flat"][i])
    # Only the lee rail catches the wake until the shield opens fully.
    face = np.where(g.z[i] > .68, 1., .055 + .56*impact +
                    .5*((g.x[i]*v["sign"] > .7) & ~v["cross"][i]))
    arc = .21+.28*np.sin(t*.84)+.29*low
    rim = bar(r-arc, .10+.057*go)
    rgb[i] += (rim*face*power*(.32+.63*go))[:, None]*ember
    if k < .95:
        bow = bar(r-.04-1.17*k, .17+.074*low)
        rgb[i] += (bow*face*(.41+.59*go)*min(1.,(.95-k)*3))[:, None]*skin
    if impact:
        rgb[i] += (bar(r-.68+.43*np.cos(3.14*age), .14)*face*impact)[:, None]*skin

    i = v["seam"]
    upper = g.y[i] > 0
    flare = np.where(upper, e.crack, e.thump)
    side = (g.x[i] > 0) == bool(bank)
    lit = (f.cube.diagonals[i] ^ upper) & ((side ^ upper) & (g.z[i] > 0) | (impact > .3))
    rgb[i] += (lit*(.18+.55*flare+.27*impact)*go)[:, None]*skin
    rgb *= power*s.light*(.22+.78*np.clip(togo/8,0,1))

    # A black cone between two bright lips. On the growl, one lip spits a
    # white flake down the other side. In cold air only the clicks remain.
    i = v["roof"]
    a = v["flat"][i]
    r = np.abs(a + .41*lean)
    gap = .38-.20*low+.11*np.sin(.53*t)
    if cold:
        gap = .12 + .12*(n%5)  # a contracting plate ticks back into place
    elif turn == 3:
        gap += .19*hit
    front = v["cross"][i] & (g.z[i] > 0)
    scale = np.where(front, 1., (.065+.61*impact+.46*((g.x[i]>0)==bool(bank))*(~v["cross"][i]))*go)
    shoulder = (r > gap)*(r < gap+.21+.12*go+.19*impact)
    edge = bar(r-gap-.05, .061+.055*hit)
    skip = (a > 0) == bool(v["home"])
    chip = bar(r-gap-.86*v["strike"], .105)*skip
    rgb[i] += (shoulder*scale*(.65+.24*low+.22*impact))[:, None]*skin
    rgb[i] += ((edge*(.42+.53*h.level)+chip*hit*1.4)*scale)[:, None]*tip
    rgb *= s.hero_light*min(1., .16+3.6*f.energy)
