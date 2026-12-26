"""Remember Me. A rectangle of dry sand on wet pavement loses a corner at a time.
The sung notes switch on the headlamps of the absent car, each with a long, broken
reflection. Kicks hit puddles and snares shatter on the roof. At the chorus the
whole car stands up in its own footprint. After the lull its tail lights turn
towards us and the dry patch pulls away into the rain."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "High Contrast - Restoration - 02 - Remember Me", "artist": "", "bpm": 173.0, "seconds": 235}
SWATCHES = {"sand": "#ff7615", "pewter": "#2554b5", "rain": "#419bff",
            "lamp": "#fff7ce", "tail": "#ff2609", "spray": "#76c6ff"}


def setup(cube):
    x, y, z = cube.xyz01.T
    # On the pavement distance runs continuously from the front sill into the returns.
    floor = (cube.rails & (y < .5)) | (cube.corners & (y < .5))
    roof = (cube.rails | cube.corners) & (y > .5)
    side = np.abs(x - .5) > np.abs(z - .5)
    out = np.where(side, .5 + 1-z, abs(x-.5))
    grain = cube.rng.random(cube.n).astype('f')
    lane = np.zeros(cube.n, 'f')
    for run in cube.runs:
        lane[run] = cube.rng.random()
    groups = []
    for mask in (floor, cube.posts, roof):
        # Keep the visible outline and a thin return on the outer chords.
        outline = (z > .935) | ((abs(x-.5) > .445) & (z > .12) & ~cube.corners)
        outline |= (z < .065) & cube.posts & (abs(x-.5) > .44)
        i = np.flatnonzero(mask & outline)
        groups.append((i, x[i], y[i], z[i], out[i], grain[i], lane[i]))
    return dict(groups=groups, score=Score(), hero=Hero('voice', 275, 540),
                time=0., splash=9., burst=9., left=False, aim=.4, bass=0.,
                memory=0., return_trip=False, waiting=False, depart=99., sign=1)


def paint(rgb, i, colour, power):
    k = np.flatnonzero(power > .007)
    j, energy = i[k], power[k]
    for ch in range(3):
        rgb[j, ch] += energy * colour[ch]


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(splash=9., burst=9., memory=0., waiting=False, return_trip=False,
                  depart=99., time=0., bass=0., hero=Hero('voice', 275, 540))
    h = st['hero']
    s = st['score'].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    st['time'] += dt
    t = st['time']
    if s.drop:
        st.update(depart=0., return_trip=s.drops > 1)
    elif s.drops and s.calm > 6:
        st['waiting'] = True
    elif st['waiting'] and s.drive > .66 and (e.kick or e.beat):
        st.update(waiting=False, return_trip=True, depart=0.)
    st['depart'] += dt
    back = st['return_trip'] or (s.drops and s.scene % 3 == 2)
    rush = max(0., min(1., (13-st['depart'])/3))
    car = max(rush, min(1., (s.storm-.54)*2.4))
    drive = max(rush, s.drive)
    alive = min(1., f.energy*3.5)
    st['splash'] = 0. if e.kick else st['splash']+dt
    st['burst'] = 0. if e.snap else st['burst']+dt
    if e.snap:
        st['sign'] *= -1
    st['bass'] += (e.rumble-st['bass'])*(1-np.exp(-dt/.15))
    bass = st['bass']
    if h.note:
        st['left'] = not st['left']
        st['aim'] = .19+.53*h.pitch
        st['memory'] = 1.
    st['memory'] *= np.exp(-dt/.74)
    note = max(st['memory'], h.level)
    block = e.beats//8
    wet = (block % 4 + min(1., (e.beats % 8)/7))*.21
    skew = 1 if block % 2 else -1
    retreat = min(1., max(0., (st['depart']-10)/6)) if back else 0.
    fade = alive*s.light*(.32+.68*min(1., max(0., s.togo/8)) if s.since > 16 else 1.)
    strength = fade*(.74+.19*drive+.21*rush)*(1-.21*note)
    lamp = c['tail'] if back else c['lamp']
    foot, pillars, canopy = st['groups']

    # The oblong erodes asymmetrically, leaving just the two bars on the front curb.
    i, x, y, z, d, noise, lane = foot
    rim = .95 - wet*.78 + skew*(x-.5)*wet*.53
    dry = ((d < rim+.04*noise) & (z > .14)) | ((z < .12) & (d < .46-wet*.64))
    dry |= (car > .6) & (z > retreat*.72) & (y < .065)
    paint(rgb, i, c['sand'], dry * (.45+.18*bass+.19*car)*strength)
    pools = (noise < .14+.27*bass+.14*np.sin(21*d-t*2)) & ~dry
    paint(rgb, i, c['pewter'], pools * (.43+.53*drive)*strength)
    # Two rings radiate from the tyre contact points. The second has a black centre.
    radius = np.abs(d-.48)
    wave = radius - .82*st['splash']
    paint(rgb, i, c['spray'], ((abs(wave)<.08) | (abs(wave+.23)<.036)) *
          (z > .12) * drive*strength)
    mirror = abs(d-(.15+.48*st['aim']))
    paint(rgb, i, lamp, (mirror < .055+.075*note)*(z > .55)*(noise < .68) *
          (.12+.56*note)*alive*s.hero_light)

    # Rain runs at a different speed on each chord. Bass pushes the tyre arches
    # apart, leaving a slit of night beneath the bodywork.
    i, x, y, z, d, noise, lane = pillars
    front = z > .5
    u = (1-y) if back and block % 4 >= 2 else y
    drop = (u + t*(.17+.18*lane+.28*drive) + lane*3) % .58
    rain = (drop < .05+.074*drive)*(lane < .45+.46*drive)
    paint(rgb, i, c['rain'], rain*(.45+.38*front)*strength)
    arch = .13+.42*bass+.18*e.thump
    wheel = (abs(y-arch) < .037+.067*drive) | (abs(y-arch+.24)<.044)
    body = ((x+z > 1.90) | (z-x > .90) | ((z < .06) & (y < .7))) & (z < 1.14-retreat*.58)
    paint(rgb, i, c['sand'], np.maximum(wheel*(.18+.53*drive), body*car) * strength)
    # A note jumps in pitch, then sinks into the puddle. A weaker mirror answers.
    top = st['aim']+.13*car-.24*(1-st['memory'])
    head = np.where((x < .5) == st['left'], top, top if rush else .77-top*.6)
    bar = (abs(y-head)<.067+.062*note) | (abs(y-head+.21)<.025)
    paint(rgb, i, lamp, bar*front*(.24+.8*note)*s.hero_light*alive)
    kick = y-.95*st['splash']
    paint(rgb, i, c['pewter'], (abs(kick)<.125)*(1-.75*y)*drive*strength)

    # The snare splits across the windscreen and fans out over the roof.
    i, x, y, z, d, noise, lane = canopy
    angle = (x-.5)*st['sign']
    sweep = (d if s.scene % 2 else abs(angle-.36)+.58*(1-z)) - 1.47*st['burst']
    foam = (abs(sweep)<.132) | ((sweep < -.18) & (sweep > -.49) & (noise < .44))
    paint(rgb, i, c['spray'], foam*(.26+.52*drive)*strength)
    drip = ((noise+t*.14)%1 < .045+.085*e.air) & (z > .36)
    paint(rgb, i, c['rain'], drip*(.36+e.air*.7)*strength)
    # The roof lifts out of the ground on the downbeat, then slides away in strips.
    roof = ((z > .88) | (d < .84) | (y > .97)) & ((z < 1.1-retreat*.5) | (d < .73-retreat*.5))
    paint(rgb, i, c['sand'], roof*car*strength*(1-.72*foam)*(.55+.22*bass))
    if rush:
        spray = (abs(d-.13-(st['depart']*.54) % 1.28)<.18) & (noise < .82)
        paint(rgb, i, c['lamp'], spray*strength*rush)
