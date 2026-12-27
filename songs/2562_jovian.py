"""Seven weekday planets, folded onto the uprights at different heights. A pewter
stroke skips two at a time and catches on the rust belt of Jupiter. The ring tips
towards the crowd as a seven-toothed wheel, with a bolt hammered out of each
tooth by the break. On the return two wheels shear past one another."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Thursday", "artist": "Noisia", "bpm": 172.0, "seconds": 225}
SWATCHES = {"pewter": "#85b5bf", "storm": "#006d8d", "ochre": "#ffb400",
            "rust": "#d22104", "spark": "#e2ffff"}


def setup(cube):
    x, y, z = cube.xyz.T/1.3
    depth = cube.rails & (abs(z) < abs(x))
    rim = np.flatnonzero(~depth & (z > 0))
    spokes = np.flatnonzero(depth)
    posts = np.flatnonzero(cube.posts)
    # Unroll the horizontal ring onto the four uprights. There are
    # three pairs and a big solitary Jupiter on the front right.
    slot = np.where(z>0, np.where(x>0, 2, np.where(y>0, 3, 4)),
                    np.where(x>0, np.where(y>0,1,0), np.where(y>0,5,6)))
    lat = np.where(slot==2, 0., np.sign(y)*.36)
    phase = np.arctan2(y[rim],x[rim])*(7/(2*np.pi))+2
    return dict(score=Score(), hero=Hero("lead", 284, 668), bass=Hero("bass",45,185),
                disc=(rim, phase, cube.corners[rim], cube.diagonals[rim]),
                planets=(posts, slot[posts], (y-lat)[posts].astype(np.float32),
                         z[posts]>0, y[posts], x[posts]>0),
                rays=(spokes, (1-z[spokes])*.5, x[spokes]*y[spokes]>0),
                clock=0., beat=0, turn=0., strike=9., split=9., roll=9., ping=9.,
                chosen=2, flip=False, tilt=0.)


def light(rgb, ids, tone, amount):
    sel = np.flatnonzero(amount>.005)
    if sel.size:
        where, value = ids[sel], amount[sel]
        for k in range(3):
            rgb[where,k] += tone[k]*value


def render(f, rgb):
    st, c = f.state, f.colour
    h, b = st["hero"], st["bass"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    if f.discontinuity:
        st.update(clock=0., beat=0, turn=0., strike=9., split=9., roll=9., ping=9., tilt=0.)
    if s.drop:
        st.update(clock=0., beat=0, strike=0., split=0., turn=0.)
    elif e.beat:
        st["beat"] += 1
    st["clock"] += dt
    n = st["beat"]
    bar, eight, act = n//4, n//8, n//32%4
    t = st["clock"]
    second = s.drops >= 2
    surge = max(0., min(1., (10-s.since)*.5))
    go = max(s.drive, surge)
    live = min(1., 3.3*f.energy)
    st["strike"] = 0. if e.kick else st["strike"]+dt
    st["split"] = 0. if e.snap else st["split"]+dt
    st["roll"] = 0. if b.note else st["roll"]+dt
    st["ping"] += dt
    if e.snap:
        st["flip"] = not st["flip"]
    if h.note:
        st["chosen"] = (st["chosen"]+3) % 7
        st["ping"] = 0.
    kick, snap = st["strike"], st["split"]
    attack = max(0.,1-kick/1.2)
    crack = max(0.,1-snap/.93)
    bite = max(b.level, max(0.,1-2*st["roll"]))
    note = max(h.level, max(0.,1-st["ping"]/.62))
    # Monday, Tuesday, Wednesday, then Jupiter. Hold that last stroke
    # while the other six dim. In the verses the skip resumes backwards.
    stroke = min(3,bar%8) if not s.drops else bar%7
    focus = 3*stroke%7
    if s.togo < 8:
        focus = 2
    speed = (.09+.14*b.pitch+.25*attack+.16*bite)*go
    wheel = s.drops > 0 and (s.calm<4 or surge>0)
    st["tilt"] += (float(wheel)-st["tilt"])*(1-np.exp(-dt/(.24 if wheel else 3)))
    tilt = st["tilt"]
    # The second thirty-two beats reverse the bite of the teeth.
    sign = -1 if (eight//2 + second)%2 else 1
    st["turn"] += dt*sign*speed*tilt
    u = st["turn"]

    # Seven beads and a moving rust band. A kick throws the band out of
    # Jupiter into a high and a low fork, reversing on every second bar.
    ids, order, dy, front, y, right = st["planets"]
    r = abs(dy-.09*np.sin(t*.78+order*.9))
    mass = .085+.08*bite+.145*(order==focus)
    rock = (r<mass) & (order!=2)
    light(rgb,ids,c["pewter"],rock*(.31+.43*(order==focus))*(1-.72*tilt))
    belt = abs(dy-.21*np.sin(t*.8)-.11*b.pitch)
    planet = (order==2) & (belt < .28+.23*bite)
    light(rgb,ids,c["ochre"],(planet & (belt>.125))*(.62+.27*(focus==2))*(1-.84*tilt))
    light(rgb,ids,c["rust"],planet*(belt<.087)*1.12*(1-.76*tilt))
    if attack:
        reach = kick*1.28
        fork = abs(abs(y+.14*(right!=st["flip"]))-reach)
        light(rgb,ids,c["ochre"],(fork<.135+.073*bite)*attack*go*(.44+.56*front))
    if tilt>.2:
        level = .58*np.sin(u*3.14+right*np.pi)
        light(rgb,ids,c["rust"],(~front & (abs(y-level)<.12+.15*bite))*go*.92)

    # The tips of the heptagram intersect the front frame. One edge of
    # each tooth cuts clean, the other trails off into a blue steel burr.
    ids, angle, corner, cross = st["disc"]
    a = (angle-u)%7
    tooth = (a+.5)%1-.5
    drift = tooth*sign
    open_at = .046+.127*bite+.137*surge
    tempered = (drift>-.06) & (drift<open_at)
    steel = (.38+.44*tilt+.17*surge)*(.65+.35*go)
    light(rgb,ids,c["storm"],tempered*steel*(.6+.73*tilt))
    light(rgb,ids,c["pewter"],((drift>-.06)&(drift<.025+.08*bite))*steel)
    if second or (act==2 and tilt>.5):
        counter = (angle+u*.63+.5)%1-.5
        light(rgb,ids,c["rust"],(abs(counter)<.094+.042*bite)*go*.86)
    # For one bar a bright stroke spans three intervals of the seven,
    # a narrow moving point followed by a serrated afterimage.
    stroke_at = focus-3+3*min(1.,(n%4+f.audio.beat)/2.8) if bar%8<4 or s.drops else focus
    off = (stroke_at-a+3.5)%7-3.5
    light(rgb,ids,c["ochre"],((off>-.17)&(off<.22+.35*bite))*(.57+.3*go))
    light(rgb,ids,c["rust"],((off>.29)&(off<1.94)&(tooth<-.27))*(.55+.34*go))
    # A clap splits a pair of teeth and travels back along opposite rays.
    if crack:
        lightning = abs((a+snap*1.8+1.75)%3.5-1.75)
        light(rgb,ids,c["spark"],(lightning<.3)*crack*go)
    if surge:
        light(rgb,ids,c["ochre"],(corner & ~cross)*surge*.91)
    beams, depth, pair = st["rays"]
    light(rgb,beams,c["ochre"],(abs(depth-1.3*snap)<.22)*(pair==st["flip"])*go*crack)
    if go>.15:
        shards = abs(depth - (.12+.52*bite+.15*np.sin(t*1.57+pair*3.14)))
        light(rgb,beams,c["storm"],(shards<.058+.096*surge)*go*(.71+.5*surge))
    dim = .15+.85*min(1.,max(0.,s.togo/8))
    rgb *= dim*s.light*live*(1-.24*note)
    # Each new lead note skips two teeth. Its pitch cuts a deeper notch.
    star = abs((a-st["chosen"]+3.5)%7-3.5)
    light(rgb,ids,c["spark"],(star<.12+.27*h.pitch)*note*s.hero_light*live)
