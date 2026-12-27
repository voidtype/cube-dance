"""Reflections. A petrol blot seeps from a porcelain fold and prints itself across it.
The piano stamps jade and mulberry eyes along the two wings, high notes above low ones.
The break folds the paper back to its spine. On impact the print doubles vertically,
first opening from the corners, then folding through the waist into four bowed heads.
"""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Reflections", "artist": "B-complex", "bpm": 174.0, "seconds": 364}
SWATCHES = {"ink": "#0062bf", "pool": "#0036a3", "crease": "#e2f4ff",
            "plum": "#b30a82", "jade": "#06f4ab", "paper": "#ffd5f1"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    # Unroll each half-page, from the centre of the lintel to the centre of the sill.
    rim = np.abs(z) > .74
    face = np.flatnonzero(rim & (z>0))
    u = np.where(a.post, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    u[a.corner] = (2 - y + np.sign(y) * (abs(x)-1))[a.corner]
    ribs = np.flatnonzero(~rim)
    return dict(hero=Hero("lead", 365, 1030), score=Score(), face=face, u=u[face],
                right=x[face]>0, fold=abs(u[face]-2),
                ribs=ribs, depth=1-z[ribs], roof=y[ribs]>0,
                trim=cube.diagonals[face], phase=0., kick=4., snap=4., count=0,
                anchor=0, mark=1.2, previous=2.8, side=False, age=8., low=0.)


def band(off, width):
    return np.clip((width - abs(off))*24 + .5, 0, 1)


def lay(rgb, indices, tone, power):
    for k in range(3):
        rgb[indices, k] += tone[k]*power


def render(f, rgb):
    d, c = f.state, f.colour
    if f.discontinuity:
        d.update(hero=Hero("lead", 365, 1030), phase=0., kick=4., snap=4., age=8.,
                 anchor=0, count=0, low=0., mark=1.2, previous=2.8, side=False)
    h = d["hero"]
    s = d["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        d["anchor"] = e.beats
    beat = e.beats-d["anchor"]
    panel = beat//8 % 4
    scene = (s.scene + max(0,s.drops-1)) % 3
    d["phase"] += dt
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+dt
    d["snap"] = 0. if e.snap else d["snap"]+dt
    d["low"] += (e.rumble-d["low"])*(1-np.exp(-dt/.31))
    d["age"] += dt
    if h.note:
        d["count"] += 1
        d["previous"], d["mark"] = d["mark"], 3.50 - .38*round(8*h.pitch)
        d["age"], d["side"] = 0., not d["side"]
    impact = min(1., max(0., (12-s.since)/3))
    drive = max(impact, s.drive)
    alive = min(1., 3.5*f.energy)
    squeeze = max(.14, min(1., s.togo/8)) if s.since>16 else 1.
    power = alive * squeeze * (.77+.23*impact)
    u, v, I = d["u"], d["fold"], d["face"]
    paired = np.where(d["right"]==d["side"], 1., min(1., .18+drive*.7+d["age"]*2.6))
    # The little seam survives when the sheet closes. Its second fold bisects the posts.
    spine = band(v-2, .05+.09*h.level)
    if s.drops and drive>.4:
        spine += band(v, .045+.06*e.air)
    lay(rgb, I, c["crease"], spine*(.41+.35*h.level))
    # Moving lobes around the two front corners. Change the centre of reflection each phrase.
    swing = np.sin(d["phase"]*np.pi*(.25 if panel<2 else .5))
    bass = d["low"]
    extent = (.18+.105*drive+.12*bass+.065*impact)*(.58+.42*squeeze)
    centre = (.87, .49, 1.29)[scene] + (.19+.19*drive)*swing
    if s.calm>4:
        centre = 1.52+.23*swing
    if impact:
        centre = centre*(1-impact)+impact*(1+.49*np.cos(s.since*np.pi*.5)*(-1 if s.drops%2 else 1))
    lobe = band(v-centre, extent)
    hollow = band(v-centre, .083+.064*(1-bass))
    wing = lobe*(1-.94*hollow)
    other = np.where((u<2)==(panel in (0,3)), 1., .42+.58*drive)
    ink = wing*other*paired*(.54+.34*bass+.24*impact)
    lay(rgb, I, c["ink"], ink)
    lay(rgb, I, c["plum"], hollow*other*paired*(.30+.6*bass))
    # Bass draws ink out over the paper edges, clap tears a scallop down the upper pair.
    z, roof = d["depth"], d["roof"]
    rim = band(z-1+.48*swing, .08+.20*bass+.1*impact)
    lay(rgb, d["ribs"], c["pool"], rim*(.34+.65*bass)*drive*np.where(roof,1.,impact))
    snap = d["snap"]
    if snap<1.2:
        cut = band(z-2.25*snap, .31)*(roof if panel<2 else ~roof)
        lay(rgb, d["ribs"], c["jade"], cut*(.24+.62*drive))
        bite = band(u-(.22+2.1*snap if scene!=2 else 2.3-2*snap), .28)
        lay(rgb, I, c["plum"], bite*(.42+.7*drive))
    # Kick squeezes the sill from both ends, then rebounds up the two margins.
    k = d["kick"]
    if k<1.25:
        stamp = band(u-(3.85-2.45*k), .24+.07*drive)
        if panel%2:
            stamp = np.maximum(stamp, .64*band(u-.15-2.45*k,.26))
        lay(rgb, I, c["jade"], stamp*(.28+.60*drive)*(1-.38*k))
        lay(rgb, d["ribs"], c["plum"], band(z-1.88*k,.30)*(~roof)*drive)
    if impact:
        lay(rgb, I, c["jade"], d["trim"]*(.56+.18*swing)*impact)
    rgb *= power*s.light*(1-.23*h.level)
    # A piano key prints first on one leaf and then on its mate. The last key stains the page.
    age = d["age"]
    note = max(h.level, np.exp(-age/.43))
    size = .14+.13*note+.06*impact
    key = band(u-d["mark"], size)
    if s.drops and (panel>=2 or impact):
        key = np.maximum(key, .72*band(4-u-d["mark"],size*.82))
    show = power*s.hero_light*paired
    lay(rgb, I, c["plum"], band(u-d["previous"],.17)*show*(.47+.35*note))
    lay(rgb, I, c["jade"] if d["mark"]<2 else c["paper"], key*show*(.39+1.03*note))
    lay(rgb, I, c["crease"], band(u-d["mark"],.089)*show*note)
