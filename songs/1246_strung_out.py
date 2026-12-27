"""A ball of copper draws a wire from the bottom left of the stage. Each sung
attack throws it further and the bass makes standing waves between the ends.
On the drop a violet arc severs the wire and the loose end whips after it.
The next break frees the counterweight, winding a second coil the other way."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Strung Out - Original Mix", "artist": "Calyx & TeeBee", "bpm": 172.0, "seconds": 207}
SWATCHES = {"wire": "#d74a09", "copper": "#ff871b", "sun": "#ffdf91",
            "arc": "#7822ff", "plasma": "#d3acff", "shadow": "#301497"}


def setup(cube):
    x, y, z = cube.xyz.T / 1.3
    # One turn around the front in four units, zero at the mooring.
    bridge = cube.rails & (abs(z) < abs(x))
    rim = ((np.arctan2(y, x) * (2/np.pi) + 1.5) % 4).astype(np.float32)
    outer = (np.maximum(abs(x), abs(y)) > .94) & (z > .94) & ~cube.diagonals
    front, back, beams = [np.flatnonzero(mask) for mask in
                          (~bridge & (z > 0), ~bridge & (z < 0), bridge)]
    return dict(hero=Hero("voice", 302, 650), score=Score(),
                face=(front, rim[front], outer[front]), far=(back, rim[back]),
                bridges=(beams, .5-.5*z[beams], (x[beams]*y[beams] > 0)),
                time=0., payout=.24, pull=0., head=.24, strike=9., crack=9.,
                note=9., side=False, coil=0., slack=0.)


def paint(rgb, ids, colour, level):
    select = np.flatnonzero(level > .01)
    if select.size:
        pick, a = ids[select], level[select]
        for j in range(3):
            rgb[pick, j] += colour[j]*a


def distance(v):
    return np.abs((v+2) % 4-2)


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["hero"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(time=0., payout=.24, pull=0., head=.24, strike=9., crack=9., note=9., coil=0., slack=0.)
    if s.drop:
        st.update(time=0., coil=0., head=2.2, strike=0., crack=0.)
    st["time"] += dt
    t = st["time"]
    eight = int(t//8)
    second = s.drops >= 2
    act = (eight//4 + int(second)) % 4
    go = max(s.drive, min(1., max(0., 10-s.since)))
    loud = min(1., 3.6*f.energy)
    st["strike"] = 0. if e.kick else st["strike"]+dt
    st["crack"] = 0. if e.snap else st["crack"]+dt
    if e.snap:
        st["side"] = not st["side"]
    st["note"] += dt
    if h.note:
        st["note"] = 0.
        st["pull"] = .26 + .43*h.pitch
    st["pull"] *= np.exp(-dt/(1.85 if h.on else .65))
    bass, kick, snap = e.rumble, st["strike"], st["crack"]
    force = max(0., 1-kick/1.35)
    flare = max(0., 1-snap/.9)
    arc = max(0., min(1., (10-s.since)/2))
    free = s.drops > 0 and s.calm < 6 and (s.storm > .67 or act in (1, 3))
    st["slack"] += (float(free)-st["slack"])*(1-np.exp(-dt/2.5))
    slack = st["slack"]
    # Momentum builds on low hits and the wire either winds or unwinds.
    st["coil"] += dt*(.063 + .19*go*(force+.55*bass))*(-1 if act == 3 else 1)
    length = .34 + min(1.,t/24)*(1.55 + .93*np.sin(.196*t)) + st["pull"]
    if s.calm > 6:
        length = 1.65+.86*np.sin(.115*t)+st["pull"]
    st["payout"] += (length-st["payout"])*(1-np.exp(-dt/.32))
    # Take the shortest path when reeling in, however many turns have unwound.
    target = 2.35+st["coil"]+.48*st["pull"] if free else st["payout"]
    error = (target-st["head"]+2) % 4-2
    st["head"] += error*(1-np.exp(-dt/.18))
    head = st["head"]
    lag = 1.12+.51*np.cos(t*.49)+.48*bass
    tail = head - ((1-slack)*st["payout"] + slack*lag)
    if s.since < 4:
        # The burnt end initially stands still. It catches up and overshoots.
        head = st["head"] = 2.2 + st["coil"] + .25*st["pull"]
        tail = .12 + (head-lag-.12)*(1-np.cos(s.since*np.pi/2)*np.exp(-s.since*.74))
    ids, u, strand = st["face"]
    if second:
        u = (4-u) % 4
    along = (head-u) % 4
    cable = along < max(.18, head-tail)
    field = (1-.26*h.level)
    paint(rgb, ids, c["wire"], strand*cable*(.64+.24*bass))
    # One long bow splits into short antinodes. The black nodes stay put
    # between attacks, so the fundamental and the overtones read differently.
    mode = (2, 4, 3, 5)[act] + (eight//2)%2
    standing = np.sin((u-tail)*mode*np.pi/4 + .25*np.sin(3*t))**2
    hum = standing > .94-.39*bass
    paint(rgb, ids, c["copper"], (cable & hum)*(.27+.52*bass)*field)
    paint(rgb, ids, c["arc"], (~cable & (standing > .97-.12*bass))*(.26+.43*bass)*go)
    # The kick travels from the mooring. A sharp hit discharges the opposite
    # way from the ball and divides across the two matching depth beams.
    pulse = distance(u-tail-(2.6 if eight%2 else -2.6)*kick)
    paint(rgb, ids, c["copper"], (pulse < .27)*force*go)
    paint(rgb, ids, c["plasma"], (abs(along-2.95*snap)<.19)*flare*go)
    if arc:
        release = distance(u-tail)
        paint(rgb, ids, c["arc"], (release < .68)*arc)
        paint(rgb, ids, c["plasma"], (release < .17)*arc)
    if second:
        other = distance(u+head-2)
        paint(rgb, ids, c["arc"], (other < .29)*(.37+.52*go))
        paint(rgb, ids, c["plasma"], (other < .08)*(.46+.49*h.level))

    rear, v = st["far"]
    if go > .12:
        mirror = distance(v+head if eight%2 else v-head)
        paint(rgb, rear, c["shadow"], (mirror < .31+.17*bass)*go*.69)
        paint(rgb, rear, c["arc"], (distance(v-2.65*kick-2)<.21)*force*go*.85)
    beam, z, positive = st["bridges"]
    diagonal = positive == st["side"]
    fork = np.abs(z-1.34*snap) < .24
    paint(rgb, beam, c["plasma"], (fork & diagonal)*flare*go*.95)
    if arc or go > .25:
        bends = np.cos(9.4*z-3.14*t+positive*2)
        paint(rgb, beam, c["arc"], (bends > .86-.4*arc)*(arc+.51*go*bass))
    build = .32+.68*min(1.,max(0.,s.togo/8))
    rgb *= loud*s.light*build
    # The metal ball has a hot core, a dark annulus and a fine outer rim.
    r = distance(u-head)
    radius = .145+.076*h.level+.075*max(0.,1-st["note"]/.55)
    shine = s.hero_light*loud*(.67+.33*build)
    paint(rgb, ids, c["copper"], ((r<radius) | (abs(r-radius-.076)<.026))*shine)
    paint(rgb, ids, c["sun"], (r<radius*.61)*shine*(.72+.47*h.level))
