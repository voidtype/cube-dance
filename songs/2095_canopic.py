"""A bronze embalmer's hook catches a coral thread behind a nodding brow.
Each midrange stab pulls another loop across the lintel and down into a
turquoise jar. On the drop the loose end whips into the jar, which jumps
on the bass. The second extraction changes hands, the third splits in two."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Bye Bye My Brain - Ahmet Sendil Remix", "artist": "Nihil Young", "bpm": 128.0, "seconds": 421}
SWATCHES = {"bronze": "#c66910", "gold": "#ffda70", "nerve": "#ff3941", "tip": "#ffe6be",
            "glaze": "#00ded3", "deep": "#006b87", "shard": "#99ffe3"}


def setup(cube):
    g = Place(cube)
    worlds = []
    for sign in (1, -1):
        x, y, z = sign*g.x, g.y, g.z
        # Unwrap the two bends from the temple to the neck of the vessel.
        face = z > .77
        path = np.flatnonzero(face & ((y>.77) | (g.post & (x>0)) | ((x>.77) & g.corner)))
        u = np.where(y[path]>.77, .5*(1+x[path]), 1.5-.5*y[path])
        u = np.where(g.post[path], 1.5-.5*y[path], u)
        shaft = np.flatnonzero((x<-.76) & ((z>.76) | ((y>.78) & ~g.post)))
        a = np.where(g.post[shaft], g.up[shaft], 1. + .5*(1-z[shaft]))
        brain = np.flatnonzero(g.near==(3 if sign==1 else 7))
        jars = []
        for k in ((5,1,4) if sign==1 else (1,5,0)):
            i = np.flatnonzero(g.near==k)
            way = np.abs(cube.xyz[i]-cube.corner_xyz[k]).argmax(axis=1)
            jars.append((i, g.arm[i], (way-1).astype(np.float32)))
        worlds.append(((path, u, g.lane[path].astype(np.float32)), (shaft, a), (brain,g.arm[brain]), jars))
    ribs = np.flatnonzero((g.z<-.73) & (g.post | (g.y>.78)) | ((g.y>.78) & (abs(g.x)>.78) & (abs(g.z)<.73)))
    # One echo of each tug travels round the two rear shoulders.
    ridge = np.where(g.post[ribs], 1-g.up[ribs], -.5*(1+g.z[ribs])-.56*(1-np.abs(g.x[ribs])))
    bass = np.flatnonzero((g.y < -.8) & ~g.post & ~g.corner)
    hats = np.flatnonzero((g.y > .79) & (g.z < .73) & ~g.post)
    return dict(score=Score(), riff=Hero("lead",290,740), worlds=worlds,
                ribs=(ribs, ridge, np.sign(g.x[ribs])), chapter=0, floor=(bass,g.arm[bass],g.z[bass]), roof=(hats,g.arm[hats],g.x[hats]),
                kick=9., snap=9., twang=9., loop=0., pitch=.4, length=.28,
                t=0., sub=0., prev=0., peak=.01, pulls=0, hand=0)


def lay(rgb, i, colour, value):
    j = np.flatnonzero(value>.01)
    if j.size:
        p, v = i[j], value[j].astype(np.float32)
        for k in range(3):
            rgb[p,k] += colour[k]*v


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(riff=Hero("lead",290,740), kick=9., snap=9., twang=9., loop=0., pitch=.4,
                  chapter=0, length=.28, sub=0., prev=0., peak=.01, pulls=0, hand=0)
    h = st["riff"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    st["t"] += dt
    t = st["t"]
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["twang"] += dt
    # Catch the short interlocking answers that have no gap in the sustained tone.
    attack = h.note
    wave = f.audio.wave
    if wave is not None and len(wave)>=64:
        w = np.mean(wave, axis=1)
        spec = np.abs(np.fft.rfft(w*np.hanning(len(w)), 1024))/len(w)
        mid = np.linalg.norm(spec[68:166])
        st["peak"] = max(.012, mid, st["peak"]*np.exp(-dt/7))
        attack |= mid > .39*st["peak"] and mid-st["prev"] > .23*st["peak"]
        st["prev"] = mid
        body = np.linalg.norm(spec[20:47])
        st["sub"] += (min(1., body*5.)-st["sub"])*(1-np.exp(-dt/.13))
    else:
        st["sub"] = e.rumble
    if s.drop or f.discontinuity:
        ph = getattr(f.track, "phrases", ())
        st["chapter"] = max(s.drops, sum(p.kind == "chorus" and (not j or ph[j-1].kind != "chorus")
                                        and p.time <= (f.track.elapsed or 0)+.3*s.span for j,p in enumerate(ph)))
        st["hand"] = max(0, st["chapter"]-1)%2
    if s.drop:
        st["length"] = 1.94
    if attack and st["twang"] > .15:
        st["twang"] = 0.
        st["pitch"] = h.pitch
        st["pulls"] += 1
        st["loop"] += 1.7+.75*h.pitch
        st["length"] += .16+.18*h.pitch
        if st["length"] > 2.14 and s.since > 4 and s.togo>8:
            st["length"] = .38
    beat = int(s.since) if s.drops else e.beats
    flip = (beat//16)%2
    act = (s.scene + st["chapter"])%4
    hand = st["hand"] ^ (s.scene%4 == 2)
    path, shaft, skull, jars = st["worlds"][hand]
    blast = max(0., min(1., (12-s.since)/4))
    go = max(s.drive, blast)
    alive = min(1., .24+f.energy*3.)
    clamp = .29+.71*max(0., min(1.,s.togo/8))
    jab = np.exp(-st["twang"]/.19)
    k = st["kick"]
    # Heavy hollow skull nods into the hook. Its teeth split away on each clap.
    i, d = skull
    nod = .19+.21*go+.22*np.sin(min(1.,k*1.4)*np.pi)+.22*blast
    shell = (d<nod) & (d>nod*.48)
    lay(rgb, i, c["bronze"], shell*(.56+.41*go))
    lay(rgb, i, c["gold"], (np.abs(d-nod)<.071) * (.42+.57*e.thump))
    i, a = shaft
    tip = .89+.07*np.sin(t*1.6)+.18*jab
    rod = (a < tip) & (a > tip-(.26+.34*go)) & (a < 1.)
    lay(rgb, i, c["bronze"], rod * (.6+.34*e.thump))
    barb = np.abs(a-tip)
    lay(rgb, i, c["gold"], ((barb<.065) | (np.abs(barb-.15)<.025)) * (.54+.4*jab))
    strike = np.abs(a-1.) - .145 - 1.35*st["snap"]
    lay(rgb, i, c["tip"], np.clip(1-np.abs(strike)/.25,0,1)*go*.93)
    # Off-beat cuts in the lid. The shadow on the floor flexes with the syncopated low line.
    i, a, x = st["roof"]
    hat = np.exp(-abs(f.audio.beat-.52)*9)*min(1., 3.5*e.air)
    teeth = (np.abs(a-.35-.31*hat)<.12) & ((x>0)==bool((beat//8)%2))
    lay(rgb, i, c["shard"], teeth*go*(.29+.7*hat))
    i, a, z = st["floor"]
    sub = .71*st["sub"]+.29*e.rumble
    p = a if not flip else 1-a
    zig = (p < .28+.57*sub) & (np.abs(p-.28)>.075)
    lay(rgb, i, c["deep"], zig*go*(.74+.52*sub))
    wavefront = np.abs(a-1.48*k)
    lay(rgb, i, c["gold"], np.clip(1-wavefront/.24,0,1)*go*(.59+.35*z))
    i, r, side = st["ribs"]
    crest = .32+.35*np.sin(1.55*t + 2.5*side) - .48*jab
    if act%2:
        crest = -crest
    distance = np.abs(r-crest)
    rib = (distance < .26+.13*sub+.15*blast) & (distance > .09)
    lay(rgb, i, c["deep"], rib * go * (.62+.31*sub))
    lay(rgb, i, c["nerve"], (distance < .075) * go * (.33+.49*jab))
    if blast and st["chapter"]>=3:
        # Two vessels tipped mouth to mouth. A wave of glaze runs UP the pillars.
        toss = np.abs(r - (s.since%2)*.85 + .24)
        lay(rgb, i, c["glaze"], (toss<.32)*blast*.8)
    # The jar rocks about its foot. A second vessel answers in alternate eights.
    many = 3 if blast and st["chapter"]>=3 else 2 if blast or (beat//8%2 and go>.5) else 1
    for j, (i, d, tilt) in enumerate(jars[:many]):
        swing = np.sin((t+j)*np.pi*(.5 if not flip else 1.))
        a = d + tilt*swing*(.065+.11*go)
        centre = .31 + .17*sub + .24*blast + .15*swing*go
        if blast and st["chapter"]>=3:
            a = 1-a
        wall = (a < centre) & (a > centre*.29)
        lip = np.abs(a-centre-.093)<.055
        power = (1 if not j else .71)*(.52+.38*go+.22*blast)
        lay(rgb, i, c["glaze"], wall*power)
        lay(rgb, i, c["shard"], lip*power*(.57+.39*sub))
        lay(rgb, i, c["nerve"], (a<centre*.24)*power*(.26+.74*blast))
    rgb *= s.light*alive*clamp*(1-.23*h.shine)
    # One bright knot per attack, trailing an unevenly wound filament.
    # For the first two beats the last strand is being swallowed from above.
    i, u, lane = path
    end = min(1.91, st["length"] + .08*jab)
    if s.togo < 8 or s.since<2:
        end = 1.95
    start = s.since*.92 if s.since<2 else 0.
    if flip and s.since>3:
        u = 2-u
    pitch = st["pitch"]
    phase = u*(12 + 3*(act%2)) - st["loop"] - t*(1.5+2*go) + lane*1.15
    coil = np.sin(phase) > (.12-.45*blast)
    thread = (u<end) & (u>start) & coil
    strength = alive*s.hero_light*(.55+.45*clamp)
    lay(rgb, i, c["nerve"], thread*(.70+.22*go+.28*jab)*strength)
    knot = np.abs(u - (end-.09-.1*pitch))
    lay(rgb, i, c["tip"], (knot<.08+.09*jab) * strength*(.57+.49*jab))
    if s.since<2:
        lay(rgb, i, c["gold"], (np.abs(u-start)<.15)*strength)
