"""Recess begins with a single chalk loop and a red rubber ball. Opposed ropes
bow into the roof and floor, the kick bounces the ball, and the shout hurls it
over the crossbar. At the bell they wind into a blue drum with white rims.
The playground empties for the break, then two balls play against one another."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Recess (with Kill The Noise, Fatman Scoop, and Michael Angelakos)",
        "artist": "Skrillex, Fatman Scoop, Kill The Noise, Michael Angelakos", "bpm": 104.0, "seconds": 237}
SWATCHES = {"chalk": "#fff6e3", "ball": "#ff0712", "rubber": "#ff6631",
            "tarmac": "#1234ff", "sky": "#40afff"}


def setup(cube):
    a = Place(cube)
    x, y, z = a.x, a.y, a.z
    near = np.flatnonzero(z > .8)
    # Distance on the inverted U between the two front feet.
    bridge = np.where(abs(x) > abs(y), np.where(x < 0, y+1, 5-y),
                      np.where(y > 0, 3+x, np.where(x < 0, -1-x, 7-x)))
    roof = np.flatnonzero(y > .79)
    floor = np.flatnonzero(y < -.79)
    return dict(hero=Hero('voice', 380, 980), score=Score(), x=x, y=y, z=z,
                bow=1.34-.66*x*x, delay=(1-z)*.91, near=near, bridge=bridge[near],
                visible=np.where(z > .78, 1., .51).astype(np.float32),
                posts=a.post, lead=(z>.3),
                roof=roof, high=abs(x[roof])+.66*(1-z[roof]),
                floor=floor, low=abs(x[floor])+.63*(1-z[floor]),
                phase=0., time=0., hop=8., foot=0, jump=0., serve=9., hit=9., clap=9.,
                pressure=0., grit=a.grain[roof])


def stripe(d, radius):
    return np.clip((radius-abs(d))*26, 0, 1)


def mark(rgb, tone, value, ids=None):
    hot = np.flatnonzero(value > .005)
    w = value[hot].astype(np.float32)
    where = hot if ids is None else ids[hot]
    for j in range(3):
        rgb[where, j] += tone[j]*w


def render(f, rgb):
    t, c = f.state, f.colour
    h = t['hero']
    s = t['score'].follow(f, h)
    e, db = s.ear, f.dt/s.span
    if f.discontinuity or s.drop:
        t.update(phase=0., time=0., hop=8., foot=0, jump=0., serve=9., hit=9., clap=9., pressure=0.)
    for key in ('time','hop','serve','hit','clap'):
        t[key] += db
    bell = max(0., min(1., (12-s.since)/3))
    power = max(s.drive, .62*e.drive, bell)
    t['pressure'] += (min(1., 1.4*e.rumble)-t['pressure'])*(1-np.exp(-8*db))
    bass = t['pressure']
    block = int(t['time']//8)
    cross = (block//2) % 2
    trick = (block//4 + s.drops) % 3
    if e.kick or s.drop:
        t['hit'] = 0.
    if e.snap:
        t['clap'] = 0.
    if (s.drop or (h.note and t['serve'] > 2.6 and h.pitch > .39 and power > .42)):
        t['serve'] = 0.
        t['foot'] ^= 1
    if h.note or e.kick:
        if t['hop'] > .42 and t['serve'] > 1.48:
            t['foot'] ^= int((block%2 == 0 or e.snap) and t['hop'] > .6)
            t['hop'] = 0.
            t['jump'] = .76 + .92*h.pitch + .27*power
    speed = (.115+.135*power + .25*bell + .125*(trick == 2)*power)
    t['phase'] += db * speed * 2*np.pi
    # Each rope spans the front with a belly which goes past the beam.
    # Offset the far handles in depth so a crossing rolls down the sides.
    x, y, z = t['x'], t['y'], t['z']
    p = t['phase']
    lean = .33*np.sin(p*.5)*x if cross else .12*x
    arc = t['bow']*(.88+.21*bass)
    a = y - arc*np.sin(p-t['delay']) - lean
    b = y + arc*np.sin(p+t['delay']+.58+.32*(block%2)) + lean
    two = min(1., max(bell, power, (t['time']-4)/5)) if s.calm < 5 else .0
    width = .092 + .025*power + .043*bell
    near = t['visible']
    # Blue barrel between the two moving rims. At half speed leave blue trails instead.
    if power > .08:
        band = np.minimum(abs(a), abs(b))
        body = stripe(band, width+.065+.21*bass)
        if bell or trick == 1:
            body = np.maximum(body, (a*b < 0)*(.5+.5*bell))
        mark(rgb, c['tarmac'], body * t["posts"] * ((z > 0) | (bell > .5) | (cross & (x > 0))) * near * power * (.38+.49*bass))
    rim = np.maximum(stripe(a, width), two*stripe(b, width)*(t['lead'] | (bell > .5)))
    if (not s.drops and block < 2) or s.calm > 5:
        rim *= z > 0
    mark(rgb, c['chalk'], rim * near * (.58+.23*power+.22*bell))
    # A kick spreads scuff rings across the ground. A clap cracks the chalk overhead.
    low = t['low']
    wave = stripe(low-2.6*t['hit'], .26+.075*bass)
    mark(rgb, c['tarmac'], wave*(.53+.47*power), t['floor'])
    mark(rgb, c['sky'], stripe(low-2.6*t['hit']-.21, .085)*power, t['floor'])
    high = t['high'] if block%2 else 2.2-t['high']
    burst = stripe(high-3.55*t['clap'], .265)*(.36+.64*(t['grit']>.34))
    mark(rgb, c['sky'], burst*(.28+.72*power), t['roof'])
    if t['serve'] < 1.6:
        mark(rgb, c['tarmac'], stripe(t['high']-2.7*(t['serve']-.42), .35)*power, t['roof'])
    light = min(1., 3.1*f.energy)
    hush = min(1., .28+.095*s.togo)
    rgb *= light*s.light*hush*(1-.24*h.shine)
    # A low parabolic hop or a serve up one post, over the top and down the other.
    flight = min(1., t['hop']/(.82+.33*h.pitch))
    loc = 4*flight*(1-flight)*t['jump']
    if t['serve'] < 1.5:
        loc = 6*(1-t['serve']/1.5)
    elif s.calm > 3:
        loc += .56+.41*np.sin(p)
    if t['foot']:
        loc = 6-loc
    edge = t['bridge']
    d = abs(edge-loc)
    if (s.drops >= 2 and power > .5) or (trick == 2 and block%2 and power > .6):
        d = np.minimum(d, abs(edge+loc-6))
    radius = .23+.066*power+.11*h.level+.10*e.thump
    ball = stripe(d, radius)
    ids = t['near']
    rgb[ids] *= (1-stripe(d, radius+.13))[:, None]
    shine = light*s.hero_light*(.55+.45*hush)
    mark(rgb, c['ball'], ball*shine*1.36, ids)
    mark(rgb, c['rubber'], stripe(d, .10+.08*h.level)*shine*(.36+.46*h.level), ids)
