"""Morning Bell. The two halves of a doll's house still have their lamps on.
The clapper swings under the ridge, each ringing note running down the siding.
First the roof parts, then the nursery slips on its jacks. At the last chorus
daylight pours through both storeys, leaving two short stumps of floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Morning Bell/Amnesiac", "artist": "Radiohead", "bpm": 124.77, "seconds": 194}
SWATCHES = {"paint": "#ffca87", "lamp": "#ff8c22", "nursery": "#548edc",
            "day": "#85eaff", "bell": "#fff8dc"}
KNOBS = {"lean": Knob(1., .35, 1.45), "swing": Knob(1., 0., 1.4)}
PADS = {"ring": Pad("fire", "bell"), "jack": Pad("hold", "nursery")}


def setup(cube):
    x, y, z = cube.xyz.T.astype(np.float32)
    front = z > .95
    across = cube.rails & (np.abs(z) > .98) & (np.abs(x) < 1.001)
    side = cube.rails & ~across
    # Distance down the facade, folded out at both eaves
    facade = np.where(cube.posts, 2.3-y, np.where(y > 0, abs(x), 5.6-abs(x)))
    return dict(hero=Hero("lead", 375, 730), score=Score(), x=x, y=y, z=z,
                front=front, face=facade, right=x>0, diag=cube.diagonals,
                windows=np.flatnonzero(cube.corners & front),
                post=np.flatnonzero(cube.posts), side=np.flatnonzero(side),
                beam=np.flatnonzero(across), time=0., arc=0., target=0., blow=9.,
                hand=1, lift=9., knock=9., split=0., slip=0., act=0, pitch=.5,
                rings=[], low=0.)


def add(rgb, i, tone, value):
    j = np.flatnonzero(value > .012)
    rgb[i[j]] += value[j, None]*tone


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 375, 730), rings=[], time=0., arc=0., target=0.,
                 blow=9., lift=9., knock=9., split=0., slip=0., act=0, low=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    v["time"] += db
    t = v["time"]
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            v["act"] = max(v["act"], sum(p.kind == "chorus" and
                (j == 0 or f.track.phrases[j-1].kind != "chorus")
                for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    act = v["act"]
    rush = min(1., max(0., (11-s.since)/3))
    go = max(s.drive, rush)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.21))
    low = v["low"]
    v["lift"] = 0. if e.kick or s.drop else v["lift"]+db
    v["knock"] = 0. if e.snap else v["knock"]+db
    v["blow"] += db
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["blow"]>.38) or f.pad["ring"].pressed or s.drop:
        v["hand"] *= -1
        v.update(blow=0., pitch=h.pitch, target=v["hand"]*(.27+.38*h.pitch))
        v["rings"] = v["rings"][-2:]+[[0., v["hand"]]]
    v["arc"] += (v["target"]-v["arc"])*(1-np.exp(-db/.16))
    bell = max(np.exp(-v["blow"]/.67), h.level)
    hand = v["hand"]
    # A narrow saw cut grows into a wedge. The floor opens last.
    open_to = (.17+.1*act+.2*low)*s.storm if act else .04
    if s.togo < 8:
        open_to *= max(0.,s.togo/8)
    v["split"] += (max(rush*(.49+.1*act), open_to)-v["split"])*(1-np.exp(-db/(.27 if rush else 2.)))
    gap = min(.93, (.05+v["split"])*f.knob["lean"])
    sink = (.11+.105*act)*gap + .19*go*np.exp(-v["lift"]/.41)
    v["slip"] += (max(sink, .6*f.pad["jack"].held)-v["slip"])*(1-np.exp(-db/.14))
    # Painted boards. On a low hit the left house springs up and the right drops.
    i = v["post"]
    y, r = v["y"][i], v["right"][i]
    foot = y+1
    level = foot + np.where(r, v["slip"], -.14*go*e.thump)
    level += .043*np.sin(t*.53+3*foot)
    rows = 3 if s.scene%2 else 4
    # After the second break, planks come loose in pairs, top first.
    if act >= 2 and s.storm > .45:
        level += r * ((t*.64)%2) * (.4+.6*low)
        level = np.where(r, level%2.2, level)
    plank = level*rows
    width = .21+.15*low+.18*rush
    board = ((plank-np.floor(plank))<width)*(level<2.04)
    depth = np.where(v["front"][i], 1., .24*rush)
    if not rush:
        board &= (foot < 1.12+.69*low) | (r == (int(t/8)%2 == 1))
    strength = (.31+.21*go+.21*rush+.16*e.thump)*depth
    add(rgb,i,c["paint"],board*~r*strength)
    add(rgb,i,c["nursery"],board*r*strength)
    add(rgb,i,c["day"],(level>2.04)*r*depth*(.5+.46*rush))
    # The stone jacks push apart under the floor. A crack races to the back on a snap.
    i = v["side"]
    z, roof = v["z"][i], v["y"][i]>0
    d = (1-z)*.5
    stone = ((d*6)%1 < .66)*(d < .13+.46*low+.35*e.thump)
    add(rgb,i,c["nursery"],~roof*stone*(.26+.41*go)*(z>-.1)*(v["right"][i] == (hand>0)))
    cut = abs(d-.93*v["knock"]) < .13+.08*go
    add(rgb,i,c["day"],cut*roof*(.54+.42*go))
    add(rgb,i,c["paint"],roof*(abs(d-gap)<.13)*(.22+.37*rush))
    # A lamp stays lit on each side. Its cross braces briefly catch the clapper.
    i = v["windows"]
    upper, brace = v["y"][i]>0, v["diag"][i]
    lit = (v["x"][i]*hand>0) == upper
    add(rgb,i,c["lamp"],(~brace)*lit*(.49+.23*bell)*(.5+.5*upper+.35*go))
    add(rgb,i,c["bell"],brace*lit*(.34+.63*bell))
    add(rgb,i,c["nursery"],brace*~lit*(.7*e.crack))
    i = v["beam"]
    top, x = v["y"][i]>0, v["x"][i]
    depth = np.where(v["front"][i], 1., .28*rush)
    # Right-hand boards slip away from the seam. The underside stays in shadow.
    slot = np.where(top, gap, gap*(.16+.18*act))
    off = abs(x)-slot
    sill = (off>.14)&(off<.36+.14*low+.18*e.thump)
    add(rgb,i,c["paint"],sill*depth*(.39+.28*go+.22*e.thump))
    add(rgb,i,c["nursery"],((off<-.04)&(off>-.22)&(abs(x)>.14))*depth*(.35+.32*go+.25*rush))
    add(rgb,i,c["day"],(abs(off)<.06)*depth*(.58+.40*rush))
    rgb *= s.light*(.24+.76*min(1.,max(0.,s.togo/8)))*(1-.18*bell)
    # The bell swings in the opening. Two echoes follow the falling pitch down the house.
    swing = f.knob["swing"]*v["arc"]*(.65+.35*np.cos(2.8*v["blow"]))
    distance = abs(x-swing)
    add(rgb,i,c["bell"],top*v["front"][i]*(distance<.09+.085*bell)*(.58+.72*bell)*s.hero_light)
    for ring in v["rings"]:
        ring[0] += db
        age, side = ring
        wave = age*(1.42+.35*go)
        delta = abs(v["face"]-wave)
        on = (delta<.135+.11*go) & v["front"] & (v["x"]*side>0)
        rgb[on] += c["bell"]*(.82*np.exp(-age/2)*s.hero_light)
    v["rings"] = [a for a in v["rings"] if a[0]<3.7]
    rgb *= min(1.,.12+3*f.energy)
