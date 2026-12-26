"""System. Four teal elbows have to fit together before a pressurised pipe
can run. A pitched stab spins a valve, kicks slam opposed pistons and the
bass pumps indigo into the sight glasses. The last fitting clicks in at the
drop and a slug of molten orange ruptures the joints in sequence. After the
drain-down the pipe feeds from both ends, colliding on the lintel."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "System (Matrix & Futurebound Remix)", "artist": "Nu:Tone", "bpm": 174.0, "seconds": 425}
SWATCHES = {"pipe": "#00a8bc", "oil": "#4510fa", "charge": "#ff5000",
            "brass": "#ffce38", "steam": "#82ffed"}

# Four valve positions. Each line is a pair of connected ports, clockwise,
# anti-clockwise, return line or shut. The open ends have thick collars.
PORTS = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 1]], bool)


def setup(cube):
    x, y, z = cube.xyz01.T
    i = np.flatnonzero((z > .937) | ((z > .82) & cube.posts) |
                       (cube.rails & (z > .15) & (z < .82)) |
                       ((z < .1) & cube.diagonals))
    a, b, depth = x[i], y[i], z[i]
    back = depth < .15
    front = depth > .82
    # Signed distances from successive joints on the front. Each elbow
    # owns two half-edges and a third port running into the cube.
    joint = np.where(a < .5, b > .5, 3-(b > .5).astype(int)).astype(int)
    u = np.where(cube.posts[i], np.where(a < .5, b, 3-b),
                 np.where(b > .5, 1+a, 4-a))
    along = (u-joint+2) % 4-2
    pipe = np.where(front, (along < 0).astype(int), 2)
    dist = np.where(front, abs(along), 1-depth)
    hinge = cube.corners[i] & front
    u[hinge] = joint[hinge]
    dist[hinge] = 0.
    return dict(i=i, score=Score(), lead=Hero('lead', 345, 960), joint=joint,
                port=pipe, d=dist, u=u, front=front, hinge=hinge, back=back,
                cross=cube.diagonals[i], post=cube.posts[i], outside=depth > .937,
                grain=cube.rng.random(i.size).astype('f'), slot=np.array([0, 2, 3, 1]),
                key=0, time=0., kick=9., snap=9., valve=9., hit=0, bass=0.,
                beat=0, line=[], turns=0)


def lay(rgb, i, colour, amount):
    lit = np.flatnonzero(amount > .007)
    k, w = i[lit], amount[lit]
    for j in range(3):
        rgb[k, j] += colour[j]*w


def render(f, rgb):
    m, c = f.state, f.colour
    if f.discontinuity:
        m.update(kick=9., snap=9., valve=9., bass=0., time=0., line=[], turns=0,
                 slot=np.array([0, 2, 3, 1]), lead=Hero('lead', 345, 960), beat=0)
    h = m['lead']
    s = m['score'].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    m['time'] += dt
    for name in ('kick', 'snap', 'valve'):
        m[name] += dt
    if e.kick:
        m['kick'] = 0.
        m['hit'] ^= 1
    if e.snap:
        m['snap'] = 0.
    if s.drop:
        m.update(beat=0, line=[], valve=0., key=1 if s.drops == 1 else 2)
    elif e.beat:
        m['beat'] += 1
    n = m['beat']
    block, act = n//8, n//32 % 4
    if h.note and m['valve'] > .24:
        # Low, middle and high tones strike different fittings. If the same
        # tone repeats the elbow stays put and turns through another quarter.
        m['key'] = (int(3.99*h.pitch) + block//2) % 4
        m['slot'][m['key']] = (m['slot'][m['key']]+1) % 4
        m['valve'] = 0.
        m['turns'] += 1
    if e.beat and not n % 8:
        m['slot'] = np.roll(m['slot'], 1 if act < 2 else -1)
    burst = min(1., max(0., (14-s.since)/4))
    drive = max(burst, s.drive)
    joined = max(burst, min(1., max(0., (s.storm-.56)*2.6)))
    m['bass'] += (e.rumble-m['bass'])*(1-np.exp(-dt/.14))
    bass = m['bass']
    live = min(1., f.energy*3.6)
    squeeze = .22+.78*min(1., max(0., s.togo/8)) if s.since > 15 else 1.
    gain = live*s.light*squeeze*(.71+.21*burst)
    i, j, port, d = m['i'], m['joint'], m['port'], m['d']
    hinge, front, post, u = m['hinge'], m['front'], m['post'], m['u']
    metal = ~hinge & ~m['back']
    odd = ((j+block) % 2 == 1)
    hot = j == m['key']
    k = m['kick']
    # Fittings swing from one port to the next. A quarter turn briefly
    # closes the seat before admitting pressure at the other end.
    state = m['slot'][j]
    lock = (joined > .48) | ((s.togo < 16) & (j < (16-s.togo)/4))
    connected = np.where(lock, port != 2, PORTS[state, port])
    reach = .22+.11*drive+.07*odd+.075*joined
    if act == 1:
        reach = reach*(.68+.32*(port != 0))
    elif act == 2:
        reach = reach*(.66+.34*(port != 1))
    reach *= .58+.42*squeeze
    reach = np.where(hot & ~lock, reach*min(1., .22+4*m['valve']), reach)
    collar = (abs(d-reach)<.037) | (abs(d-.145)<.022)
    tube = connected & metal & (d < reach+.032) & (m['outside'] | ~front | collar)
    frame = hinge & ~m['cross'] & (lock | (state != 3))
    lay(rgb, i, c['pipe'], (tube | frame)*(.40+.18*drive+.20*collar)*gain)
    # Indigo manometers leave a dark gap between the fluid and its cap.
    level = .17+.25*bass+.06*odd
    cap = (abs(d-level)<.038)
    oil = post & ((d < level-.08) | cap) & (~m['outside'] | ~connected | cap)
    lay(rgb, i, c['oil'], oil*(.3+.48*bass)*gain)
    # Opposed ram heads close on the centre of the horizontals and rebound.
    piston = .14+.32*max(0., 1-abs(3.1*k-1))
    ram = abs(d-piston) < .106
    pressure = metal & ~post & (front | ((j % 2) == m['hit']))
    lay(rgb, i, c['charge'], pressure*ram*(.20+.59*max(0., 1-k)*drive)*gain)
    # Every backbeat blows a pair of diagonal pressure relief valves.
    vent = (j % 2 == (m['turns']+block) % 2)
    steam = abs(d-.05-1.24*m['snap'])
    jet = (steam < .12) | ((steam < .27) & (m['grain'] > .75))
    lay(rgb, i, c['steam'], jet*vent*(~front | m['outside'])*(.12+.41*drive)*gain)
    lay(rgb, i, c['charge'], m['cross']*front*(~connected | odd)*(.3+.53*bass)*gain)

    # The first packet opens the line. Later packets are metered by the
    # actual bass drum, with a longer slug on every fourth stroke.
    if s.drop or (joined > .25 and e.kick):
        m['line'].append((m['time'], 1.38 if s.drop else .64+.37*(n % 4 == 0),
                          -1 if block % 2 else 1, s.drops >= 2 or act == 3, act))
        m['line'] = m['line'][-3:]
    m['line'] = [p for p in m['line'] if m['time']-p[0] < 3.3]
    for born, length, sign, split, phase in m['line']:
        age = m['time']-born
        if not split:
            route = (sign*(u-.5*phase)+4) % 4
        else:
            route = abs((u+.5) % 4-2)
            route = 2-route if sign > 0 else route
        tail = 2.05*age+.25-route
        fire = (tail >= 0) & (tail < length) & front
        scale = joined*gain*(.85+.15*drive)
        # Molten fluid displaces the teal inside the glass. Its dark wake
        # keeps the front edge distinct even when two packets meet.
        wake = front & (tail > -.05) & (tail < length+.17)
        rgb[i[wake]] *= 1-.96*joined
        lay(rgb, i, c['charge'], fire*scale*1.09)
        lay(rgb, i, c['brass'], (abs(tail)<.074)*front*scale*.51)
        # Each broken seal sends a perpendicular jet into the return line.
        if not split:
            gap = (sign*(j-.5*phase)+4) % 4
        else:
            gap = abs((j+.5) % 4-2)
            gap = 2-gap if sign > 0 else gap
        blown = abs(2.05*age+.25-gap-1.27*d)<.18
        lay(rgb, i, c['charge'], blown*(~front)*scale)
    # The valve handle is picked out over everything else, including the
    # last beats when the pipe network contracts down to this one joint.
    valve = max(h.level, np.exp(-m['valve']*2.7))
    handle = hinge & (m['cross'] == bool(m['slot'][m['key']] % 2))
    key = hot & (handle | (metal & (d < .18+.26*valve) & (port == state % 3)))
    rgb[i[key]] *= .24
    lay(rgb, i, c['brass'], key*(.30+.68*valve)*live*s.hero_light)
