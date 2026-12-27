"""Shelter. Five little biscuit sharks thread the mangroves, one darting ahead on each syllable.
In the breaks they sail around a long slate fin. Kicks dig the roots in, bass winds gold
water between them and the snare forks a wake. At high tide the roots close behind the pups.
Successive floods come from below, both banks, then the crown of the trees."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Shelter - VIP Mix", "artist": "SpectraSoul, Lily McKenzie", "bpm": 172.0, "seconds": 318}
SWATCHES = {"root": "#ba390c", "tea": "#ff8704", "pup": "#ffe5a2",
            "slate": "#345586", "foam": "#81ddd9"}


def setup(cube):
    g = Place(cube)
    x, y, z = cube.xyz01.T
    depth = np.isin(g.edge, [3, 7, 9, 11]) & ~g.corner
    # Project corner lacing onto the same square as the four long runs.
    u = 0.5 + np.arctan2(x - .5, .5 - y) * (2 / np.pi)
    front = np.flatnonzero((z > .5) & ~depth)
    branch = g.lane.astype(np.float32)
    forks = np.minimum(np.minimum(abs(x-.5), abs(y-.5)), abs(z-.5))
    reach = .5 - forks
    return dict(hero=Hero("voice", 300, 1000), score=Score(), phase=0., active=0,
                flow=0., kick=9., snap=9., shoal=np.array([.1, .75, 1.6, 2.3, 3.28]),
                surge=np.zeros(5), front=front, arc=(u[front] % 4).astype(np.float32), u=(u%4).astype(np.float32), z=z, x=x, y=y,
                branch=branch, lace=cube.diagonals, corner=g.corner, reach=reach, 
                weight=np.where(depth, .76, .4 + .6*z).astype(np.float32),
                knot=branch*4 + u*5 + z*3, bank=(x > .5), origin=0)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(kick=9., snap=9., phase=0., flow=0., origin=0)
        st["surge"].fill(0)
    if s.drop:
        st["origin"] = e.beats
    n = e.beats - st["origin"]
    flip = (n//8) % 2
    side = (n//16 + s.drops) % 2
    high = max(0., min(1., (13-s.since)/4))
    drive = max(s.drive, high, .65*s.storm)
    alive = min(1., 3.8*f.energy)
    st["phase"] += dt
    st["flow"] += dt*(.14 + .53*drive + .52*e.rumble)
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["snap"] = 0. if e.snap else st["snap"] + dt
    t, flow = st["phase"], st["flow"]
    root, lane, u, z = st["reach"], st["branch"], st["u"], st["z"]
    near = st["weight"]
    # Each strip grows a separate crooked finger. A kick grabs one bank, then the other.
    grip = np.exp(-st["kick"]*2.6)
    grab = (st["bank"] == ((n//2 + flip) % 2))
    length = .038 + .071*drive + .041*high + .068*lane + .033*np.sin(st["knot"]+flow)
    length += grip*(.08+.14*grab)*drive
    bark = np.clip((length-root)*55, 0, 1) * ((lane < .31+.065*drive) | st["lace"]) * (grab | (z > .6))
    rgb += c["root"] * (bark*near*(.51+.43*drive+.56*grip))[:, None]

    # Ripples refract differently in the front, rear and depth rails.
    water = np.sin(10*u + (2*side-1)*flow*2 + 12*z + 1.2*lane +
                   1.45*np.sin(5*u-flow+3*z))
    low = (1-st["y"]) if (s.scene + s.drops) % 3 != 2 else st["y"]
    width = .055 + .16*drive + .23*e.rumble + .06*high
    glint = np.clip((water+width-1)*6, 0, 1) * (low > .74-.43*drive) * ~st["corner"] * (z > .18)
    rgb += c["tea"] * (glint*near*(.37+.59*e.rumble+.14*drive))[:, None]

    # A single shark outside the nursery. Its black belly blanks the roots it passes.
    centre = 1.75 + 1.91*np.sin(.18*t + .042*flow)
    delta = abs(u-(centre % 4))
    flank = np.minimum(delta, 4-delta) + (1-z)*(1.55-.54*high)
    size = .31 + .16*e.rumble + .095*high
    shadow = np.clip((size-flank)*18, 0, 1)
    rgb *= (1-.96*shadow)[:, None]
    rgb += c["slate"] * (shadow*(.65+.3*drive)*(flank > .39*size))[:, None]
    rgb += c["foam"] * (.55*np.clip((.076-abs(flank-size+.04))*26, 0, 1))[:, None]

    # Snare breaks the surface, leaving two eddies heading away from the strike.
    if st["snap"] < 1.2:
        delta = abs(u-(.5+2*flip+side))
        d = np.minimum(delta, 4-delta) + .69*(1-z)
        wake = np.clip((.135-abs(d-.09-1.72*st["snap"]))*19, 0, 1)
        rgb += c["foam"] * (wake*(z > .2)*drive*(1-st["snap"]*.78))[:, None]
    if high:
        inlet = (st["y"], 1-abs(2*st["x"]-1), 1-st["y"])[(s.drops-1)%3]
        crest = abs((inlet+.46*(1-z)-.35*s.since+.5) % 1-.5)
        rgb += c["tea"] * (np.clip((.126-crest)*23, 0, 1)*near*high*(lane < .63))[:, None]
    hold = .36+.64*np.clip(s.togo/8, 0, 1)
    rgb *= alive*s.light*hold*(1-.24*h.shine)

    # A little school seen against the dark shark. The dart has a sharp white nose,
    # a tapered tail and a gap before the tail fin. High vowels travel further.
    if h.note:
        st["active"] = (st["active"]+1) % 5
        st["surge"][st["active"]] = .68+.7*h.pitch
    st["surge"] *= np.exp(-dt/.38)
    for i, dash in enumerate(st["surge"]):
        speed = .042+.078*drive+.024*np.sin(t*.52+i)+dash
        st["shoal"][i] = (st["shoal"][i] + dt*speed) % 4
        gap = float(st["shoal"][i]+.04)-st["arc"]
        gap += 4*(gap < 0) - 4*(gap >= 4)
        marked = i == st["active"]
        tail = .108+.049*drive+.22*dash+.19*h.level*marked
        body = np.sqrt(np.maximum(1-gap/float(tail), 0)) + .47*((gap > tail+.028) & (gap < tail+.056))
        glow = (.67+.35*dash+.52*marked*h.shine)*alive*s.hero_light
        lit = np.flatnonzero(body)
        rgb[st["front"][lit]] += c["pup"] * (body[lit]*glow)[:, None]
