"""A trick box with vermilion and turquoise sliding panels. The singer keeps
moving the ivory tongue just as the two sets of notches come into register.
Kick pushes the bolts in, clap flicks the lid sideways. In the break only
the inlays move. The first release throws the lid back down two runners,
the second sends the side panels after it, opening like concertinas."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "COMPLICATED", "artist": "JEV", "bpm": 130.0, "seconds": 105}
SWATCHES = {"lacquer": "#ff3913", "jade": "#00cfb2", "ivory": "#ffe5aa"}
KNOBS = {"throw": Knob(1., .35, 1.45), "inlay": Knob(1., .45, 1.6)}
PADS = {"unlock": Pad("fire", "ivory"), "jam": Pad("hold", "lacquer")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    post = np.flatnonzero(cube.posts)
    rail = cube.rails & (abs(z) > abs(x))
    runners = np.flatnonzero(cube.rails & ~rail)
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("voice", 305, 890),
                posts=(post, y[post], np.sign(x[post]), z[post] > 0),
                bars=[(i, x[i], z[i] > 0) for i in
                      (np.flatnonzero(rail & (y < 0)), np.flatnonzero(rail & (y > 0)))],
                runners=(runners, z[runners], y[runners] > 0, np.sign(x[runners])),
                corners=(corners, x[corners]*y[corners] > 0, z[corners] > 0, cube.diagonals[corners]),
                age=99., kick=9., clap=9., note=9., tongue=0., target=0., last=.5,
                slide=0., turns=0, side=1, start=0, time=0., second=False, bass=0.)


def bar(d, w):
    return np.clip((w - np.abs(d))*40 + .5, 0, 1)


def paint(rgb, i, a, tone):
    for k in range(3):
        rgb[i,k] += a*tone[k]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,890), age=99., kick=9., clap=9., note=9.,
                 tongue=0., target=0., slide=0., turns=0, start=0, time=0., second=False)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["age"] += dt
    if s.drop or f.pad["unlock"].pressed:
        v.update(age=0., start=e.beats, slide=0., target=0., tongue=0.)
        v["second"] = s.drops % 2 == 0
        if f.track and f.track.phrase and s.drop:
            v["second"] = any(p.kind == "chorus" and p.end <= f.track.phrase.time
                              for p in f.track.phrases)
    age = v["age"]
    free = min(1., max(0., (10-age)*.5))
    n = e.beats - v["start"]
    swap = n//8 % 2
    fold = n//16 % 2
    cut = (s.scene + int(v["second"])) % 3
    drive = max(s.drive, free)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["clap"] = 0. if e.snap or s.drop else v["clap"]+dt
    if e.snap:
        v["side"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    low = v["bass"]
    v["note"] += dt
    if h.note or (h.on and abs(h.pitch-v["last"]) > .17 and v["note"] > .26):
        v["turns"] += 1
        stop = round(h.pitch*4)-2
        if abs(stop*.27-v["target"]) < .05:
            stop += 1 if stop < 2 else -1
        v.update(target=.27*stop, note=0., last=h.pitch)
    if not f.pad["jam"].held:
        v["tongue"] += (v["target"]-v["tongue"])*(1-np.exp(-dt/.068))
        goal = ((0, 1, -1, 2, -2, 1, 0, -1)[n%8]*.135 + .31*(low-.38))
        v["slide"] += (goal-v["slide"])*(1-np.exp(-dt/.11))
    lock = min(1., max(0., (8-s.togo)/7))
    key = v["tongue"]*(1-lock)
    kick, clap = v["kick"], v["clap"]
    red, jade, ivory = c["lacquer"], c["jade"], c["ivory"]
    if swap:
        red, jade = jade, red

    # Four tall panels. The dark mortise runs through the middle of a
    # painted tenon. On the second release the wood folds out from centre.
    i, y, hand, front = v["posts"]
    delta = (v["slide"]*drive + .11*np.sin(v["time"]*.83))*(1-lock)*f.knob["throw"]
    u = abs(y)-.41 if fold or (v["second"] and free) else y
    pitch = (.66, .51, .80)[cut]
    p = (u-key-hand*delta)/pitch
    d = np.abs(p-np.rint(p))
    wood = bar(d, .217+.062*low+.05*free)
    deep = np.where(front, 1., (.43-.23*free)*drive if n>=8 or free else .04)
    fill = wood * deep * (.36+.36*drive+.27*free)
    lip = bar(d-.205, .032)*deep*(.33+.24*drive)
    left = hand > 0
    paint(rgb,i,fill*left+lip*(~left),red)
    paint(rgb,i,fill*(~left)+lip*left,jade)

    if free:
        # The lip peels away from the roof, exposing the interior.
        opening = min(1., (age%2)*.78)
        rim = abs(y) if v["second"] else y
        off = rim - .87 + (.85 if v["second"] else 1.65)*opening
        band = bar(off,.19)*front*free
        rgb[i] *= 1-band[:,None]
        paint(rgb,i,band,jade)
        paint(rgb,i,bar(off+.14,.046)*front*free,ivory)

    # The lower bolts meet with a kick. The lid slips left or right with
    # the snare, retaining a strip of coloured wood until the next one.
    for top, (j, x, face) in enumerate(v["bars"]):
        if top:
            a = v["side"]*x
            stroke = 1-min(1.,clap*1.42)
            dist = (abs(a)*2-1 if fold else a) - .65 + 1.29*stroke**2
            block = bar(dist,.28+.18*drive)
            tip = bar(dist-.235,.047)
            if free:
                dist = abs(x)-(.12+.68*min(1.,(age%2)*1.6)**.5)
                block = bar(dist,.19)
                tip = bar(dist+.125,.043)
            punch = stroke
        else:
            stroke = max(0.,1-kick*1.48)
            centre = .12+.60*(1-stroke)**2
            dist = abs(x)-centre
            block = bar(dist,.14+.115*low+.06*free)
            tip = bar(dist+.14,.046)
            punch = stroke
        amount = np.where(face,1., .24*drive+.14*free)*(.35+.4*drive+.25*free)
        paint(rgb,j,block*amount*(.73+.42*punch), jade if top else red)
        paint(rgb,j,tip*amount*(.36+.6*punch),ivory)
    # The lid slides into depth. The underside is striped, only visible
    # while open. Offbeat metal catches between the runners.
    j, z, top, side = v["runners"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else kick%1
    hat = min(1., e.air*3)*max(0.,1-abs(phase-.54)*5.6)
    travel = age if age < 2 else (age-2)%2
    pos = .86-1.72*min(1., travel/.88)**.65
    if v["second"]:
        pos = pos*side
    track = top | v["second"]
    lid = bar(z-pos,.32)*track*free
    ribs = bar(np.abs(z)*2.2-1.,.26)
    paint(rgb,j,lid + (1-lid)*ribs*free*.74, jade)
    paint(rgb,j,bar(z-pos-.05,.069)*track*free+hat*ribs*top*.54, ivory)
    pull = .64-.75*low+.22*side*(1-2*swap)
    paint(rgb,j,bar(z-pull,.18+.1*drive)*(~top)*drive*.66, red)

    j, pair, face, wire = v["corners"]
    latch = pair == bool((n//2+swap)%2)
    paint(rgb,j,latch*(wire | ((free>.4) & face))*np.where(face,.44+.39*drive,.49*free), red)
    paint(rgb,j,(~latch)*face*(~wire)*(drive>.38)*(.29+.47*e.crack+.22*free), jade)
    rgb *= s.light*(1-.76*lock)*(.87+.2*free)
    # An ivory key with one thick shoulder and a pair of fine teeth.
    edge = (hand == (1 if v["turns"]%2 else -1))
    gap = y-key
    accent = max(h.level, np.exp(-v["note"]/.35))
    size = f.knob["inlay"]
    shape = bar(gap,.10*size+.10*accent)*edge + bar(abs(gap)-.12,.05*size)*(~edge)
    power = (.50+.56*accent)*s.hero_light
    paint(rgb,i,shape*front*power,ivory)
    rgb *= min(1.,.14+3*f.energy)
