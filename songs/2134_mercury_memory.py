"""Back Again is a mercury delay line. Each syllable knocks a silver bead through
the lower tube, then races it back over the lintel. In the quiet the copies die
away. The drop primes the whole loop, then a second loop returns in reverse
and finally the two mouths fire at once."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Back Again (feat. Emi Grace) (Extended Mix)", "artist": "Twin Diplomacy", "bpm": 131.0, "seconds": 264}
SWATCHES = {"glass": "#4640ff", "coil": "#ff2262", "metal": "#90cfff", "glint": "#f3ffff"}


def setup(cube):
    p = Place(cube)
    x, y, z = cube.xyz01.T
    # The receiver is at 1. The return signal takes three bends in one beat.
    depth = np.isin(p.edge, [3, 7, 9, 11])
    loop = np.flatnonzero(~depth)
    u = np.select([p.post | np.isin(p.edge, [0, 2, 4, 6]), y > .5],
                  [np.where(x > .5, 1+y, 4-y), 3-x], default=x)[loop]
    u = u.astype(np.float32)
    def delay(v):
        return np.where(v < 1, 2.75*v, 2.75+(v-1)*5/12).astype(np.float32)
    back = z[loop] < .5
    return dict(h=Hero("voice", 290, 900), score=Score(), loop=loop, u=u, back=back,
                paths=[delay(u), delay((1-u) % 4)], pipe=np.flatnonzero(depth),
                side=x[depth] > .5, high=y[depth] > .5, d=1-z[depth],
                ends=np.minimum(u, 4-u), right=np.abs(1-u), roof=np.abs(u-2.5),
                clock=0., pulses=[], age=10., clap=10., bass=0., origin=0)


def add(rgb, idx, colour, power):
    for k in range(3):
        rgb[idx, k] += colour[k] * power


def render(f, rgb):
    w, c = f.state, f.colour
    h = w["h"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        w.update(clock=0., pulses=[], age=10., clap=10., bass=0., origin=0)
    if s.drop:
        w["origin"] = e.beats
        w["clock"] = 0.
        w["pulses"] = [(-a, .92, .14) for a in (.1, .55, 1., 1.65, 2.15, 2.8, 3.55)]
    t = w["clock"] = w["clock"] + dt
    w["age"] = 0. if e.kick or s.drop else w["age"]+dt
    w["clap"] = 0. if e.snap else w["clap"]+dt
    w["bass"] += (e.rumble-w["bass"])*(1-np.exp(-dt*8))
    b = min(1., w["bass"])
    n = e.beats-w["origin"]
    answer, pair = n//8 % 2, n//16 % 2
    act = (s.scene + max(0, s.drops-1)) % 4
    hit = min(1., max(0., (10-s.since)/2))
    drive = max(s.drive, hit)
    alive = min(1., f.energy*3)
    curtain = .3+.7*min(1., max(0., s.togo/8))
    if h.note or (e.kick and h.since > s.span and drive > .4):
        w["pulses"].append((t, 1. if h.note else .55, .09+.075*h.pitch))
    # Write the signal into a four-beat memory, reading the previous lap
    # more faintly. Sharp bright head, blue meniscus, dark gap behind.
    w["pulses"] = [v for v in w["pulses"][-42:] if t-v[0] < 8]
    samples = np.zeros(257, np.float32)
    for when, power, width in w["pulses"]:
        age = t-when
        fade = (.12+.22*drive)**int(age//4)
        j = int((age % 4)*64)
        length = int(width*64)
        i = np.arange(j-length, j+1)
        samples[i%256] = np.maximum(samples[i%256], power*fade*np.minimum(1., .32+.95*(i-j+length)/length))
    samples[256] = samples[0]
    idx, back = w["loop"], w["back"]
    rev = int((act == 1) ^ bool(pair))
    line = samples[(w["paths"][rev]*64).astype(int)]
    twin = samples[(w["paths"][1-rev]*64).astype(int)]
    front = np.maximum(line, twin*.78) if (s.drops >= 3 and pair) or act == 3 else line
    mercury = np.where(back, twin*(.24*pair*drive+.19*hit), front)
    # The lower transducers squeeze the liquid on the kick. Above, the
    # clap either breaks the return tube open or pulls its ends together.
    left, right = w["ends"], w["right"]
    dist = np.minimum(left, right) if pair or hit else (left if (e.beats+answer)%2 else right)
    pump = np.clip((.38+.2*drive-dist-1.14*w["age"])*7, 0, 1)
    pump *= np.where(back, .35*drive*answer, 1.)
    clap = w["clap"]
    rim = abs(w["roof"] - ((.93-1.25*clap) if answer else 1.25*clap))
    split = np.clip((.16+.04*hit-rim)*11, 0, 1)*max(0., 1.-clap*.98)
    split *= np.where(back, .33*drive*pair, 1.)
    # A moving column of ink shows the pressure even between two notes.
    u = w["u"]
    gap = abs(np.minimum(left, right) - (.19+.57*b))
    pressure = np.clip((.094+.043*drive+.025*hit-gap)*16, 0, 1)
    pressure *= np.where(back, .29*drive*answer, .62+.26*b)
    add(rgb, idx, c["glass"], pressure*(.65+.35*drive))
    add(rgb, idx, c["coil"], pump*(.36+.74*drive))
    add(rgb, idx, c["metal"], split*(.31+.51*drive))
    # Side reservoirs breathe in opposite directions. Hats open their valves.
    d = w["d"]
    inward = w["side"] ^ bool(answer) ^ (w["high"] & bool(pair))
    level = np.where(inward, b, 1-b)
    column = np.clip((.104+.05*hit-abs(d-(.12+.76*level)))*18, 0, 1)
    add(rgb, w["pipe"], c["coil"] if act in (1, 3) else c["glass"], column*(.27+.41*drive)*np.where(w['high'] == bool(answer), 1., hit))
    add(rgb, w["pipe"], c["metal"], (d < .105)*w["high"]*e.air*drive)
    if hit:
        # A solid slug with black vents, going round faster after each drop.
        phase = (u*(2 if s.drops >= 3 else 1) - t*(1+s.drops*.25)) % 2
        add(rgb, idx, c["glass"], (phase < .42)*hit*np.where(back, .46, .88))
    rgb *= alive*curtain*s.light*(1-.22*h.shine)
    add(rgb, idx, c["glint"], mercury*(.64+.09*hit)*alive*s.hero_light*curtain**.5)
    mouth = right if rev else left
    add(rgb, idx, c["glint"], (mouth < .08+.16*h.pitch)*(~back)*h.level*alive*s.hero_light*.86)
