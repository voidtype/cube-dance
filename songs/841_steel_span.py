"""Carry Me On. The two ways around the front of the truss are the two strands
of a zip line across an emerald gorge. Each vocal attack clips a hot orange
rider to the steel, with an elastic rope behind them. Bass heaves the cliff
ledges up and the snare kicks sparks down the guy wires. On the first drop
the line breaks and catches at the bottom, on the second two riders cross."""
import numpy as np
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "9746998_Carry_Me_On_feat__Chrom3_Club_Mix", "artist": "", "bpm": 175.0, "seconds": 254}
SWATCHES = {"carabiner": "#ff2500", "glint": "#ffb909", "wire": "#5d7599",
            "pine": "#009939", "ledge": "#29fb78", "steel": "#16566c"}


def setup(cube):
    x, y, z = cube.xyz01.T
    # Unfold a pair of elbows spanning opposite corners. A strand can be
    # released at any corner and re-rigged with either handedness.
    front = np.flatnonzero((z > .935) | ((z > .82) & cube.posts))
    paths = []
    for flip in (False, True):
        a = 1-x[front] if flip else x[front]
        b = 1-y[front]
        across = abs(a-.5) < abs(b-.5)
        along = np.where(across, np.where(b < .5, a, 1+a), np.where(a < .5, b, b+1))
        branch = a > b
        paths.append((along.astype('f'), branch))
    i = np.flatnonzero((z <= .82) & ((cube.posts & (z < .066)) | (cube.rails & (z > .15)) | (cube.diagonals & (y < .5))))
    return dict(hero=Hero("voice", 355, 1110), score=Score(), paths=paths, front=front,
                outer=z[front] > .94, clips=cube.diagonals[front],
                rock=(i, x[i], y[i], z[i], cube.posts[i], cube.top[i]),
                riders=[], kick=9., snap=9., side=0, time=0., bass=0., clip=9., anchor=0,
                shots=0, crossing=0)


def add(rgb, i, colour, v):
    on = np.flatnonzero(v > .006)
    k = i[on]
    for j in range(3):
        rgb[k, j] += colour[j]*v[on]


def render(f, rgb):
    m, c = f.state, f.colour
    if f.discontinuity:
        m.update(riders=[], kick=9., snap=9., time=0., clip=9., bass=0.,
                 hero=Hero("voice", 355, 1110), shots=0, crossing=0)
    h = m['hero']
    s = m['score'].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    m['time'] += dt
    t = m['time']
    for key in ('kick', 'snap', 'clip'):
        m[key] += dt
    if e.kick:
        m['kick'] = 0.
        m['side'] ^= 1
    if e.snap:
        m['snap'] = 0.
    if s.drop:
        m.update(riders=[], crossing=s.drops % 2 == 0, anchor=0)
    m['bass'] += (e.rumble-m['bass'])*(1-np.exp(-dt/.12))
    bass = m['bass']
    rush = min(1., max(0., (12-s.since)/3))
    go = max(rush, s.drive)
    block = int(s.since//8) if s.drops else e.beats//8
    twin = m['crossing'] if rush else (block % 4 == 3 and go > .55)
    flip = (block//2+s.scene+s.drops) % 2
    slack = (block % 2 == 1)
    live = min(1., f.energy*3.6)
    hold = .26+.74*min(1., max(0., s.togo/8)) if s.since > 16 else 1.
    gain = s.light*live*hold*(.76+.31*rush)
    # One shuttle held for a vowel. Repeated syllables launch from the last
    # landing, with the higher notes taking the fast line over the top.
    if (h.note and m['clip'] > .51 and s.since > 1.35) or s.drop or (
            m['clip'] > 2.2 and e.kick and go > .4):
        m['clip'] = 0.
        m['shots'] += 1
        m['anchor'] ^= 1
        upper = h.pitch > .45 if not slack else bool(m['shots'] % 2)
        if s.drop:
            upper = False
        speed = .86 if s.drop else 1.18+.73*(1-h.pitch)+.46*(1-go)
        m['riders'].append((t, flip, upper, bool(m['anchor'] and not s.drop), speed, s.drop))
        if twin:
            m['riders'].append((t, flip, not upper, not m['anchor'] or s.drop, speed, s.drop))
        m['riders'] = m['riders'][-4:]
    # Steep strata on the far rock face. The kick travels out of the chasm
    # along the floor, jumps the gap and slams the nearest pair of pitons.
    i, x, y, z, post, high = m['rock']
    alt = (x > .5) == m['side']
    ridge = y+.13*alt-.44*bass
    ledge = (abs(ridge-.14)<.09) | (abs(ridge+.15)<.045)
    bank = (abs(z-.22-.37*bass-.13*alt)<.095+.13*go) & ~high
    add(rgb, i, c['pine'], (bank | (post & ledge))*(.36+.65*go)*gain)
    kick = m['kick']
    travel = np.where(post, .83-y, z) - 1.55*kick + .22*alt
    add(rgb, i, c['ledge'], (abs(travel)<.22)*(~high | post)*go*gain)
    snap = m['snap']
    guy = abs((1-z)-1.45*snap+.19*alt)
    add(rgb, i, c['wire'], high*(guy < .21)*(.25+.72*go)*gain)
    if rush:
        catch = (abs(z-.55-.31*np.cos(t*3.14))<.24) & high
        add(rgb, i, c['carabiner'], catch*rush*gain)

    i = m['front']
    u, strand = m['paths'][flip]
    outer, clips = m['outer'], m['clips']
    home = strand == (m['anchor'] == 1)
    # Steel strand and shadow. The sag widens towards midspan. As the cable
    # vibrates the steel stripe changes chords, leaving the other side black.
    bend = .18*np.sin(1.57*u)*np.cos(4*t)*(.35+bass)
    rope = (outer == (bend > 0 if slack else True)) & (home | twin)
    if s.since < 1.25:
        rope = rope & (abs(u-1.) > .79-.46*s.since)
    rope &= (~clips & ((u < .82) | (u > 1.18) | (go > .55)))
    add(rgb, i, c['wire'], rope*(.32+.21*go)*gain*(1-.32*h.level))
    teeth = abs(u-(.25+.12*bass+.075*np.sin(t*3)))
    teeth = np.minimum(teeth, abs(u-1.65+.18*bass))
    add(rgb, i, c['steel'], (~home)*(teeth < .105+.10*go)*gain*(.4+.65*bass))
    # A snare plucks both halves of the wire. Kick wedges force apart the
    # anchor plates and hats catch the crossed steel of the clips.
    span = abs(u-1.)
    shock = abs(span-1.36*snap)
    add(rgb, i, c['wire'], (shock < .11)*(home | outer)*(.27+.5*go)*gain)
    piton = (abs(span-.91+.81*kick)<.14) & (outer | clips)
    add(rgb, i, c['ledge'], piton*go*.72*gain)
    add(rgb, i, c['glint'], clips*(span > .66)*(.10+.32*e.air)*gain)
    if rush:
        hooks = (span < .17+.13*bass) & (outer | twin)
        add(rgb, i, c['carabiner'], hooks*gain*rush)

    # Loaded cable. The rider falls freely until caught, overshoots and
    # swings back. Two warm wheels ride ahead of a long orange harness.
    m['riders'] = [r for r in m['riders'] if t-r[0] < r[4]+.78]
    for start, route, top, reverse, length, free in m['riders']:
        age = t-start
        part = min(1., age/length)
        u, strand = m['paths'][route]
        p = 2-u if reverse else u
        if free:
            centre = 1.22*(part/.6)**2 if part < .6 else 1.22+.78*np.sin((part-.6)*3.93)
        else:
            centre = 2*part**1.36+.06*np.sin(11*part)
        centre -= .19*np.sin(9*max(0., age-length))*np.exp(-3*max(0., age-length))
        distance = centre-p
        visible = (strand == top) | (p < .16) | (p > 1.84)
        glow = min(1., max(0., 1-(age-length)/.74))*s.hero_light*live
        harness = np.clip((.36+.15*go-distance)*3.1, 0, 1)*(distance > -.19)
        # Cut a black notch around the moving rider so its two wheels never
        # get lost in a lit section of cable or a snare travelling the other way.
        clear = visible & (distance > -.31) & (distance < .5+.17*go)
        rgb[i[clear]] *= 1-.97*glow
        add(rgb, i, c['carabiner'], visible*harness*glow*1.27)
        wheel = (abs(distance+.07)<.064) | (abs(distance-.14)<.026)
        add(rgb, i, c['glint'], visible*wheel*glow*(.73+.25*h.level))
