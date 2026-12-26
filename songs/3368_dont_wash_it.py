"""Don't Go. A raccoon lowers an enormous wad of candyfloss into a slate pool.
It vanishes in a curl of pink and the little silver paws pat the water three
times. At the drop they catch it high above the rising tide. Every plea lets
a thread go, and on the return there's a puff in each paw, trading threads."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Don't Go - Dusky Remix", "artist": "Justin Martin/Dusky", "bpm": 123.0, "seconds": 390}
SWATCHES = {"floss": "#ff279e", "sugar": "#ffd2f6", "pool": "#2447b3",
            "wave": "#488eff", "paw": "#adbad0", "berry": "#b11680"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # A path from the centre of the lintel down either cheek to the pool.
    paths = []
    for sign in (-1, 1):
        side = sign*x
        u = np.where(cube.posts, 2-y, np.where(y > 0, side, 4-side))
        u = np.where(cube.corners, 2-np.sign(y)+np.sign(y)*(side-abs(y))*.52, u)
        mask = (z>.74) & ((side>0) | cube.rails) & ((abs(x)<.77) | ~cube.rails)
        near = np.flatnonzero(mask)
        paths.append((near, u[near], g.grain[near], z[near], g.lane[near].astype('f')))
    low = cube.rails & (y<0)
    dist = np.hypot(x, z-.88)
    return dict(score=Score(), voice=Hero("voice", 360, 705), paths=paths, x=x, z=z, y=y,
                low=low, dist=dist, shore=cube.posts | (cube.corners & (y<0)),
                front=z>.74, glitter=g.grain, crown=cube.rails & (y>0) & (abs(x)>.74),
                start=0, t=0., kick=9., clap=9., hand=0, loose=[], bloom=9.,
                side=0, level=0., note=9., last=0., off=0., air=0., due=99., caught=99.)


def tint(rgb, col, strength, ids=None):
    if ids is None:
        for k in range(3):
            rgb[:, k] += col[k]*strength
    else:
        for k in range(3):
            rgb[ids, k] += col[k]*strength


def render(f, rgb):
    d, c = f.state, f.colour
    h = d["voice"]
    s = d["score"].follow(f, h)
    e, step = s.ear, f.dt/s.span
    if f.discontinuity:
        d.update(start=0, t=0., kick=9., clap=9., hand=0, loose=[], bloom=9.,
                 side=0, level=0., note=9., last=0., off=0., air=0., due=99., caught=99.)
    # Catch the opening transient even when the chorus marker lands
    # between two deck beats. Score may confirm on the following beat.
    d["caught"] += step
    entered = (d["due"] < 1 and s.togo > 8 and f.track and f.track.phrase
               and f.track.phrase.kind == "chorus" and f.energy > .15)
    d["due"] = s.togo
    if (s.drop or entered) and d["caught"] > 2:
        d.update(start=e.beats, loose=[], bloom=0., t=0., caught=0.,
                 side=(s.drops+int(not s.drop))%2)
    d["t"] += step
    d["note"] += step
    d["bloom"] += step
    d["kick"] = 0. if e.kick or s.drop else d["kick"]+step
    d["clap"] += step
    if e.snap:
        d.update(clap=0., hand=1-d["hand"])
    d["level"] += (e.rumble-d["level"])*(1-np.exp(-step/.28))
    d["off"] = max(d["off"]-step*4, 0.)
    if .32 < f.audio.beat < .8 and e.air > d["air"]+.045:
        d["off"] = 1.
    d["air"] += (e.air-d["air"])*min(1., step*3.4)
    n = max(0, e.beats-d["start"])
    block, act = n//8%4, n//32%4
    t = d["t"]
    phase = t%16
    since = min(s.since, d["caught"])
    surge = min(1., max(0., (11-since)/3))
    landed = max(0., 1-d["caught"]/1.5)
    go = max(s.drive, surge)
    safe = (since < 24 or (s.drops and s.calm < 4 and act != 2))
    pair = safe and (s.drops >= 2 or act == 3) and (block != 2 or surge)
    if not safe and phase >= 8 and d["last"] < 8:
        d["bloom"] = 0.
    d["last"] = phase
    main = (int(t//16)+d["side"])%2
    gift = not safe and phase > 11.5
    if gift:
        main = 1-main
    if h.note:
        d["note"] = 0.
        if safe:
            d["loose"] = d["loose"][-4:] + [[main, 0., h.pitch]]
    # The kick puts a hollow ring through the pool, with a displaced
    # reflection on the far side. The bass rocks the entire waterline.
    x, y, z = d["x"], d["y"], d["z"]
    k, sub = d["kick"], d["level"]
    rock = .18*np.sin(t*np.pi/2+2*x+z)+.10*np.sin(t*.78-z*4)
    height = -.89+go*(.18+.56*sub)+.32*surge+.19*np.exp(-k*3)+rock
    if act%2:
        height += .18*x*np.sin(t*.8)
    water = height-y
    foam = np.clip((.098+.042*go-abs(water))*25, 0, 1)*d["shore"]
    body = np.clip(water*9, 0, 1)*d["shore"]*(d["glitter"]<.42+.21*sub)
    body *= np.where(d["front"], 1., .21)
    tint(rgb, c["pool"], body*(.45+.34*go+.21*surge))
    tint(rgb, c["wave"], foam*(.48+.39*go))
    ring = abs(d["dist"]-.14-k*1.95)
    ripples = np.clip((.26+.10*surge-ring)*12, 0, 1)*d["low"]
    curl = .5+.5*np.sin(7*d["dist"]-3*t+rock*4)
    tint(rgb, c["pool"], d["low"]*(curl>.59)*(.38+.49*sub))
    tint(rgb, c["wave"], ripples*(.32+.66*go))
    # Dissolved sugar curls out on both sides of the dip.
    b = d["bloom"]
    if b < 4:
        radius = .16+.62*b
        dist = np.hypot(x+(.92 if main == 0 else -.92), z-.89)
        pink = np.clip((.57-abs(dist-radius))*8, 0, 1)*d["low"]
        tint(rgb, c["floss"], pink*(.4+.6*d["glitter"])*min(1., 4-b))
    if d["off"] or surge:
        beads = d["crown"]*(d["glitter"]>.60-.20*surge)
        tint(rgb, c["paw"], beads*(.52*d["off"]+.47*surge))
    rgb *= max(s.light, landed)*min(1., .23+.096*s.togo)
    # A new gift comes in from above, slows as it touches the water and
    # implodes. When held tight the puff rolls back from the brink instead.
    if safe:
        centre = .89+.28*np.sin(t*.69)+.17*np.sin(t*1.56)+.42*(block==2)
        size = .39+.12*sub+.14*surge
    elif gift:
        centre = -.62+.78*(phase-11.5)/4.5
        size = .34*min(1., (phase-11.5)*.8)
    else:
        progress = min(1., phase/8)
        centre = .16+2.88*(progress*progress*(3-2*progress))
        size = .48*min(1., max(0., (8.45-phase)*1.55))
    flash = max(h.level, np.exp(-d["note"]*3.))
    for i, (ids, u, grain, depth, lane) in enumerate(d["paths"]):
        active = main == i or pair
        at = centre if main == i else 1.94-centre
        if active and size > .01:
            # Fine strands unwind at different speeds on adjacent strips.
            fuzz = .08*np.sin(t*2.1+lane*8+u*5)+.105*grain
            gap = abs(u-at)+.30*(1-depth)-fuzz
            ball = np.clip((size-gap)*18, 0, 1)
            floss = ball*(.55+.45*grain)
            heart = np.clip((size*.51-gap)*22, 0, 1)
            tint(rgb, c["floss"], floss*(.77+.38*flash), ids)
            tint(rgb, c["sugar"], heart*(.06+.34*flash), ids)
            # Clutch the puff on either side.
            fingers = abs(abs(u-at)-size-.11)
            tint(rgb, c["paw"], (fingers<.078)*(.67+.28*go), ids)
        # Three pats left-right-left, then the snare sends the paws
        # skipping higher. In the chorus they almost meet in the middle.
        pat = 9.
        if not safe and 8.5 < phase < 11.5 and i == (main+int(phase-8.5))%2:
            pat = (phase-8.5)%1
        if i == d["hand"]:
            pat = min(pat, d["clap"])
        if pat < 1.12:
            paw = 3.16 + (.66 if safe else .48)*np.sin(np.pi*min(1.,pat))-.38*pat
            toes = abs(u-paw+.13*lane)
            tint(rgb, c["paw"], (toes<.19)*(.9-.34*pat), ids)
        for side, age, pitch in d["loose"]:
            if side == i:
                end = 1.12+age*age*(.47+.28*pitch)
                tail = end-u+.16*lane
                strand = np.clip(1-tail/.73, 0, 1)*(tail>0)
                tint(rgb, c["floss"], strand*(.61+.34*grain), ids)
        if surge:
            tint(rgb, c["berry"], (abs(u-2.12)<.24)*surge, ids)
    for thread in d["loose"]:
        thread[1] += step
    d["loose"] = [thread for thread in d["loose"] if thread[1]<2.75]
    rgb *= max(s.hero_light, landed)*min(1., 3.7*f.energy)*min(1., .54+.062*s.togo)
