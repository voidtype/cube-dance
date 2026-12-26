"""Complications. An iron burr puzzle with a jammed red crossbar, two ends
of a petrol-green sliding bolt and a nickel key cut to the synth line.
The kick hammers the bar, the open hat ticks its teeth and a clap knocks
the retaining pins through the corners. Each drop pulls the three rods
out along their own axes in a different order. The last one splits the key."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Complications", "artist": "deadmau5", "bpm": 128.0, "seconds": 592}
SWATCHES = {"rust": "#d41509", "hot": "#ff3621", "petrol": "#007a68",
            "cut": "#13efa9", "steel": "#6c6682", "nickel": "#eee5ff"}

# For each new knot: resting point of the bar, spacing of the two slides,
# direction of the rack and which pair of retaining pins catches first.
KNOTS = ((.31, .19, 1, 0), (.69, .30, -1, 1), (.52, .12, -1, 0),
         (.22, .35, 1, 1), (.76, .22, 1, 0), (.41, .31, -1, 1))


def setup(cube):
    x, y, z = cube.xyz01.T
    axes = []
    for mask, u in ((cube.rails & (z > .84), x), (cube.posts & (z > .5), y),
                    ((cube.rails & (z > .13) & (z < .84)) | (cube.corners & (z > .84)), 1-z)):
        i = np.flatnonzero(mask)
        axes.append((i, u[i], x[i] > .5, y[i] > .5, z[i] > .934,
                     cube.diagonals[i], cube.corners[i]))
    return dict(axes=axes, score=Score(), riff=Hero("lead", 282, 560),
                low=Hero("bass", 47, 169), kick=9., clap=9., hat=9., tone=9.,
                hammer=0, tooth=0, pin=0, pitch=.5, last=.5, side=0,
                beats=0, release=0, knot=0, position=.5, bass=0., latched=False, clock=0.)


def ink(rgb, i, colour, light):
    w = np.flatnonzero(light > .005)
    k, v = i[w], light[w]
    for j in range(3):
        rgb[k, j] += colour[j]*v


def render(f, rgb):
    m, c = f.state, f.colour
    if f.discontinuity:
        m.update(kick=9., clap=9., hat=9., tone=9., beats=0, release=0, knot=0, clock=0.,
                 position=.5, bass=0., latched=False, pitch=.5, last=.5,
                 riff=Hero("lead", 282, 560), low=Hero("bass", 47, 169))
    h, low = m['riff'], m['low']
    s = m['score'].follow(f, h)
    e, a, dt = s.ear, f.audio, f.dt/s.span
    low.hear(a, e, f.dt, s.span)
    m['clock'] += dt
    for key in ('kick', 'clap', 'hat', 'tone'):
        m[key] += dt
    if s.drop:
        # Count runs of choruses, so a cue into the last puzzle still gets
        # the broken key. Without a deck the drops heard so far suffice.
        release = s.drops
        if f.track and f.track.elapsed is not None and f.track.phrases:
            prior, count = False, 0
            for phrase in f.track.phrases:
                if phrase.time > f.track.elapsed+.22*s.span:
                    break
                now = phrase.kind == 'chorus'
                count += now and not prior
                prior = now
            release = max(count, release)
        m.update(beats=0, release=release, knot=(2*release-1) % len(KNOTS), kick=0., clap=0.)
    elif e.beat:
        m['beats'] += 1
        if not m['beats'] % 64:
            m['knot'] = (m['knot']+1) % len(KNOTS)
    n = m['beats']
    bias, spread, way, pin = KNOTS[m['knot']]
    answer, ratchet, invert = n//8 % 2, n//16 % 2, n//32 % 2
    mirror = bool(invert ^ pin)
    if ratchet:
        way = -way
    if answer:
        bias = 1-bias
    # Use the short transients as well as the sustained bass. A sharp high
    # onset halfway between two kicks is allowed to tick even without a clap.
    hits = {v.kind for v in (a.events or ()) if v.strength > .18}
    off = .32 < a.beat < .76
    if (e.kick or ('kick' in hits and not off)) and m['kick'] > .48:
        m['kick'] = 0.
        m['hammer'] ^= 1
    if ('snare' in hits or (e.snap and not off)) and m['clap'] > .57:
        m['clap'] = 0.
        m['pin'] ^= 1
    if ('hat' in hits or (off and e.snap) or (off and e.air > .22 and not m['latched'])) and m['hat'] > .23:
        m['hat'] = 0.
        m['tooth'] = (m['tooth']+way) % 6
    m['latched'] = off
    if h.note:
        m['tone'], m['side'] = 0., m['side'] ^ 1
        m['last'] = m['pitch']
        m['pitch'] = .18+.64*round(h.pitch*6)/6
    m['bass'] += (low.level-m['bass'])*(1-np.exp(-dt/.09))
    bass = .73*m['bass']+.27*e.rumble
    live = min(1., 3.7*f.energy)
    wide = min(1., max(0., (12-s.since)/3))
    drive = max(wide, s.drive)
    fade = min(1., max(0., s.togo/8)) if s.since > 17 else 1.
    gain = live*s.light*(.24+.76*fade)*(.81+.28*wide)
    ring = max(h.level, np.exp(-m['tone']*3.2))
    # First the rods punch clear, then rebound one by one into the next knot.
    # Each release starts on a different axis, in half-beat steps.
    order = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 0, 0))[(m['release']-1) % 4]
    out = [max(0., 1-abs((s.since-.48*q)-.72)/.72) for q in order]
    k, snap, hat = m['kick'], m['clap'], m['hat']
    strike = max(0., 1-k/.64)**2
    attack = max(0., 1-snap/.76)
    # X. Opposed slide hammers. The lower one hits on the kick and rebounds
    # against the stop, the upper only moves one notch on each new bass note.
    i, x, right, top, front, lace, corner = m['axes'][0]
    if low.note:
        m['position'] = .16+.68*round(5*low.pitch)/5
    pivot = .62*bias+.38*m['position']
    rebound = .43*strike-.095*np.sin(12*k)*np.exp(-5*k)
    centre = np.where(top == mirror, pivot, 1-pivot)
    hand = np.where(top == mirror, way, -way)
    if ratchet:
        hand *= 1 if m['hammer'] else -1
    offset = x-centre-hand*(.56*out[0]+rebound)
    split = (m['release'] == 4 and wide > 0) or (ratchet and invert)
    width = .124+.119*drive+.055*wide
    if split:
        # The snapped bar has two short ends moving in opposition.
        offset = abs(x-.5)-(.12+.18*strike+.09*bass)
        width *= .51
    bar = abs(offset)<width
    bite = abs(offset-hand*.083)<.038
    tread = (front | (top == mirror) | (wide > .01))
    rod = c['steel'] if split or (invert and answer) else c['rust']
    ink(rgb, i, rod, (bar & ~bite & tread)*(.42+.35*drive+.36*strike)*gain)
    ink(rgb, i, c['hot'], (abs(abs(offset)-width)<.038)*(.26+.59*drive)*gain)
    # Cut teeth run counter to the heavy bar, one opposing pair per open hat.
    mark = .18+.128*m['tooth']
    teeth = abs(x-np.where(top, mark, 1-mark))
    tick = ((teeth < .052) | (abs(teeth-.126)<.023)) & (front | (top == mirror))
    ink(rgb, i, c['nickel'], tick*max(0., 1-hat/.32)*(.26+.46*drive)*gain)
    if wide:
        ink(rgb, i, c['steel'], (abs(x-.5)<.22)*(~bar)*front*wide*gain)

    # Y. A pair of heavy green slides with a hard black mortise. They
    # converge on the bass, then scissor past one another in the next phrase.
    i, y, right, top, front, lace, corner = m['axes'][1]
    slope = np.where(right ^ mirror, 1., -1.)
    stop = .5+slope*(spread-.58*bass+.14*answer+.68*out[1])
    if ratchet:
        stop = np.where(right, 1-stop, stop)
    thick = .088+.103*drive+.046*wide
    bolt = abs(y-stop)
    flank = (bolt < thick) & (abs(y-stop+.065*slope) > .035)
    ink(rgb, i, c['petrol'], flank*(.69+.6*bass)*gain)
    edge = (abs(bolt-thick)<.041) & (front | (slope > 0))
    ink(rgb, i, c['cut'], edge*(.31+.65*bass)*gain)
    # Bright key. Each note leaves the previous cut behind as a dark slot.
    # In the breakdown it hangs free and rocks, with only the next pin showing.
    rest = .09*np.sin(m['clock']*.75)*(1-drive)
    point = m['pitch']+rest
    tooth = np.where(right == m['side'], point, 1-point if not invert else m['last'])
    notch = abs(y-tooth)
    head = notch < .050+.088*ring
    if m['release'] >= 4 or (answer and ratchet):
        head |= (abs(notch-.24)<.054) & front
    rgb[i[notch < .10+.104*ring]] *= .13
    ink(rgb, i, c['nickel'], head*(.28+.70*ring)*live*s.hero_light)
    ink(rgb, i, c['steel'], (abs(y-m['last'])<.053)*front*(~head)*(.32+.54*h.shine)*gain)

    # Z. The claps knock out the diagonal pair of shear pins. The kick
    # drives bright rust back into the opposite pair through the side rails.
    i, z, right, top, front, lace, corner = m['axes'][2]
    diagonal = (right ^ top) == bool(m['pin'] ^ pin ^ answer)
    cap = corner & (front | (lace & (wide > .01)))
    cross = cap & lace & (diagonal | (wide > .1))
    plate = cap & ~lace & ~diagonal
    ink(rgb, i, c['steel'], cross*(.45+.38*drive)*gain)
    ink(rgb, i, c['rust'], plate*(.37+.53*strike+.18*drive)*gain)
    eject = (abs(z-.10-1.18*snap)<.155) & diagonal & (~corner | front)
    pinhead = cap & diagonal
    ink(rgb, i, c['nickel'], (eject | pinhead)*attack*(.22+.42*drive)*gain)
    red = (abs(z-.72+1.04*k)<.13) & ~diagonal & (~corner | front)
    ink(rgb, i, c['hot'], red*drive*gain)
    if wide:
        freed = (abs(z-.21-.59*out[2])<.23) & ~corner
        ink(rgb, i, c['cut'], freed*wide*gain)
        ink(rgb, i, c['hot'], corner*front*wide*(.31+.40*strike)*gain)
