"""Work It cuts between a lime L and its violet rewind. The kick puts the foot down,
the snare flips it to the ceiling and each syllable punches an ivory key out of its arm.
The second bar plays the actual gestures of the first backwards. On the hook the two
fit together, then on later hooks one cuts through the other like a scratch on vinyl."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Work It", "artist": "Missy Elliott", "bpm": 101.88, "seconds": 264}
SWATCHES = {"lime": "#aeff03", "reverse": "#a009ff", "key": "#fff9bf",
            "vinyl": "#5200d9", "cut": "#ff31bf"}


def setup(cube):
    g = Place(cube)
    # Signed distance round the front picture frame, one unit per side.
    x, y, z = g.x, g.y, g.z
    horizontal = abs(x) < abs(y)
    u = np.where(horizontal, np.where(y < 0, (1+x)/2, 2+(1-x)/2),
                 np.where(x > 0, 1+(1+y)/2, 3+(1-y)/2))
    front = np.flatnonzero(z > .79)
    back = np.flatnonzero(z < -.79)
    spine = np.flatnonzero(abs(z) <= .79)
    return dict(score=Score(), hero=Hero("voice", 340, 1040),
                front=front, back=back, spine=spine, z=z[spine],
                diag=(x*y)[spine], u=u[front], v=u[back],
                tape=[], tick=0., flip=0, shift=0, note=0, punch=8., hit=9., clap=9., low=0.)


def ink(rgb, ids, colour, amount):
    for j in range(3):
        rgb[ids, j] += amount * colour[j]


def wrap(x):
    return x - 4 * np.floor((x + 2) * .25)


def render(f, rgb):
    t, c = f.state, f.colour
    h = t['hero']
    s = t['score'].follow(f, h)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity or s.drop:
        t.update(tape=[], tick=0., flip=0, shift=0, note=0, punch=8., hit=9., clap=9., low=0.)
    t['tick'] += db
    t['punch'] += db
    t['hit'] += db
    t['clap'] += db
    if e.kick or s.drop:
        t['hit'], t['flip'] = 0., 0
        t['shift'] ^= 1
    if e.snap and not e.kick and not s.drop:
        t['clap'], t['flip'] = 0., 1
    if h.note:
        t['note'] = (t['note'] + 1) % 3
        t['punch'] = 0.
    t['low'] += (e.rumble - t['low']) * (1 - np.exp(-db*9))
    b = t['tick']
    turn = int(b//8)
    scene = (turn//4 + s.drops) % 4
    bass = min(1., t['low']*1.35)
    slam = max(0., min(1., (12-s.since)/3))
    go = max(s.drive, .56*e.drive, slam)
    side = (turn % 2) ^ (t['shift'] if scene in (0, 3) else 0)
    pivot = (3-side if t['flip'] else side)
    sense = (1 if side == t['flip'] else -1)
    key = (.24 + .23*t['note']) if scene < 2 else (.24 + .56*h.pitch)
    # Tape stores only joint positions and key pressures, in beats.
    live = (pivot, sense, .44 + .30*go + .19*e.thump,
            .31 + .23*bass + .23*e.crack + .14*go, key,
            max(h.level, np.exp(-8*t['punch'])))
    tape = t['tape']
    phase = b % 8
    if phase < 4:
        if tape and phase < tape[-1][0]:
            tape.clear()
        tape.append((phase, live))
    elif tape:
        while len(tape) > 1 and tape[-1][0] > 8-phase:
            tape.pop()
    rewind = phase >= 4 and bool(tape)
    pose = tape[-1][1] if rewind else live
    pivot, sense, foot, arm, key, pressure = pose
    main, twin = (c['reverse'], c['lime']) if rewind else (c['lime'], c['reverse'])
    # In the break, leave the hinge suspended. The reverse answer stays on the front.
    echo = max(slam, go*(.83 if turn%4 >= 2 or s.storm > .67 else .34))
    if not s.drops and turn == 0:
        echo = 0.
    u = t['u']
    lead = wrap((u - pivot)*sense)
    trail = wrap(lead - 2)
    if s.drops >= 2 and go > .45:
        trail = wrap(trail + .46*np.sin(np.pi*b) * (.6+.4*bass))
    length = .23*slam
    mask = ((lead > -arm-length) & (lead < foot+length))
    other = ((trail > -foot-length) & (trail < arm+length)) & ~mask
    # Chop negative space out of the front on the live beat, even during playback.
    heel = abs(lead - (.14 + 1.56*t['hit'])) < .135
    toe = abs(lead + (1.04 - 1.5*t['clap'])) < .16
    mask &= ~(heel | toe)
    other &= (abs(trail) < .36+.52*max(slam, e.crack, e.thump))
    other &= abs(trail + (.14 + 1.56*t['hit'])) > .14
    gain = .56 + .23*go + .18*slam
    ink(rgb, t['front'], main, mask*gain)
    ink(rgb, t['front'], twin, other*echo)
    # The back is a bass fader with a central slot. In the second half it stands upright.
    v = t['v']
    gap = np.abs(wrap(v - (.5 + (scene//2) + 2*t['flip'])))
    ink(rgb, t['back'], c['vinyl'] if not rewind else c['lime'],
        ((gap < .18 + .55*bass) & (gap > .075)) * go * (.33+.39*bass))
    # Kick drives the rails towards the crowd. The clap shears across the other diagonal.
    z = t['z']
    knee = t['diag'] > 0 if turn%2 else t['diag'] < 0
    knock = abs(z - (1.95*t['hit']-.59)) < .27+.14*slam
    split = abs(z - (.67-2.7*t['clap'])) < .41
    ink(rgb, t['spine'], main, knock * (.48+.39*knee)*go)
    ink(rgb, t['spine'], c['cut'], split * (.96-.54*knee)*go)
    if slam:
        ink(rgb, t['spine'], twin, (abs(z) < .4) * slam*.7)
    duck = .34+.66*min(1., s.togo/8)
    alive = min(1., 3*f.energy)
    rgb *= s.light * duck * alive * (1-.23*h.level)
    # Live vocal always cuts through, even when the previous bar is running backwards.
    punch = max(h.level, np.exp(-7*t['punch']))
    k = abs(lead + live[4])
    ivory = (k < .07+.11*punch) * (.24+.98*punch)
    if rewind or slam:
        ivory = ivory + (abs(trail-key) < .12) * pressure
    ink(rgb, t['front'], c['key'], ivory * alive * s.hero_light * (.4+.6*duck))
