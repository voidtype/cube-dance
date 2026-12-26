"""Ready For Your Love. Each post is a radio valve. The orange heaters take turns
trying to start, a coil at a time. MNEK's syllables strike a tuning fork of light
at the height of his voice. Kick drives the sockets, bass moves the copper contacts
and claps spit sparks out of the caps. Blue gas catches all four tubes on the first
drop, folds into opposing arcs on the second and strikes both ends on the last.
In the long break the glass cools, leaving the singer and two pilot lights."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ready For Your Love", "artist": "Gorgon City Feat. MNEK", "bpm": 122.0, "seconds": 198}
SWATCHES = {"heater": "#ff4607", "pin": "#ffae36", "gas": "#4322ff",
            "arc": "#4984ff", "voice": "#cefcff", "grid": "#a14cff"}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).T
    post = np.flatnonzero(cube.posts)
    height = y[post] * .65 + .5
    # The truss has four parallel wires. Wind the heater around them.
    turn = np.arctan2(abs(x[post]) - .88, abs(z[post]) - .88)
    coil = height * 6.0 * np.pi * 2 + turn
    right_side = (x[post] > 0).astype(np.float32)
    bases = np.flatnonzero(cube.corners & (y < 0) & (z > 0) & ~cube.diagonals)
    caps = np.flatnonzero(cube.corners & (y > 0) & cube.diagonals)
    beams = []
    for side in (-1, 1):
        i = np.flatnonzero(cube.rails & (side*y > 0) & ((z > .75) | (abs(x) > .75) & (abs(y) > .91)))
        cross = abs(z[i]) > abs(x[i])
        u = np.where(cross, x[i], z[i]) * 1.30
        beams.append((i, u, cross, np.where(cross, z[i] > 0, x[i] > 0)))
    return dict(score=Score(), singer=Hero("voice", 270, 840),
                post=post, y=height, right=x[post] > 0, front=z[post] > 0, coil=coil, swing=coil*.33 + 3*right_side,
                socket=bases, contact=abs(y[bases]), cap=caps, face=z[caps] > 0,
                mesh=abs(x[caps]) > .87, foot=beams[0], head=beams[1],
                beat=0., shot=8., spit=8., side=0, tune=.4, count=0, start=0)


def put(rgb, i, amount, colour):
    lit = np.flatnonzero(amount > .005)
    if not len(lit):
        return
    i, amount = i[lit], amount[lit].astype(np.float32, copy=False)
    for channel in range(3):
        rgb[i, channel] += amount * colour[channel]


def cut(distance, radius):
    return np.clip((radius - abs(distance)) * 52 + .5, 0, 1)


def render(f, rgb):
    w, c = f.state, f.colour
    voice = w["singer"]
    s = w["score"].follow(f, voice)
    e, db = s.ear, f.dt / s.span
    if f.discontinuity:
        w.update(beat=0., shot=8., spit=8., side=0, tune=.4, count=0, start=0)
    if s.drop:
        w["start"] = e.beats
    w["beat"] += db
    w["shot"] = 0. if e.kick or s.drop else w["shot"] + db
    w["spit"] = 0. if e.snap or s.drop else w["spit"] + db
    if voice.note:
        w["count"] += 1
        w["tune"] = voice.pitch
        w["side"] = w["count"] % 2
    if voice.on:
        w["tune"] += (voice.pitch - w["tune"]) * min(1., 4*db)
    age = voice.since / s.span
    alive = min(1., 3.5*f.energy)
    t, k, a = w["beat"], w["shot"], w["spit"]
    block = (e.beats - w["start"]) // 8
    hot = min(1., max(0., 12 - s.since))
    drive = max(s.drive, hot)
    gas = max(hot, min(1., s.storm*1.3) * drive) if s.drops else 0.
    mood = (max(0, s.drops-1) + s.scene) % 3
    bass = min(1., .52*f.audio.bass + .73*e.rumble)
    supply = min(1., .16 + .84*max(0., s.togo)/8) if s.since > 16 else 1.

    # Bass closes the split tracks beneath the valves. The kick hits the socket
    # and a narrow compression travels through the coil before it rebounds.
    i, u, across, near = w["foot"]
    shift = (1 - bass)*.64 + .13
    if block % 4 >= 2:
        shift = .94 - shift
    rails = cut(abs(u) - shift, .115 + .115*bass + .035*hot)
    put(rgb, i, rails * (.36+.55*bass) * (.38+.62*drive) * np.where(across & near, 1., .72), c["heater"])
    strike = max(0., 1 - k*1.65)
    put(rgb, i, cut(abs(u) - (1.-1.55*k), .14) * strike * drive, c["pin"])
    socket = (w["contact"] > .91 - .19*strike) | (w["contact"] < .806)
    put(rgb, w["socket"], socket * (.21 + .27*drive + .48*strike), c["heater"])
    i, y, front, right = w["post"], w["y"], w["front"], w["right"]
    pair = (right == bool(w["side"])) if block % 2 == 0 else ((right == front) == bool(w["side"]))
    power = np.where(front, 1., .57).astype(np.float32)
    heat = min(1., .15 + s.opened/55 + .32*e.lift)
    limit = (.12 + heat*(.54 + .14*np.sin(.8*t + 3*right)) + .23*bass) * (.52 + .48*drive)
    winding = np.sin(w["coil"] - t*1.6 - 2*bass)
    filament = (winding > .08) * np.clip((limit - y)*36, 0, 1)
    put(rgb, i, filament * (.42 + .48*bass) * (1-.81*gas) * power, c["heater"])
    piston = cut(y - (k*1.55+.03), .11 + .03*hot) * (front | pair)
    put(rgb, i, piston * drive * power * (.94-.62*gas), c["pin"])

    # The glass ionises. A standing wave around the sung pitch, then its
    # inverted image, then the two waves beating against one another.
    tone = .16 + .68*w["tune"]
    centre = np.where(pair, tone, 1-tone) if mood == 1 else tone
    if gas > .01:
        wave = .10*np.sin(w["swing"] - t*4) * (.3+voice.shine)
        offset = abs(y - centre - wave)
        if mood == 2:
            offset = np.minimum(offset, abs(y - (1-centre) + wave))
        elif mood == 1:
            offset = abs(offset - .21*(1 - e.thump))
        cloud = cut(offset, .075 + .095*bass + .055*hot + .035*pair)
        grid = np.clip(.68 + .65*np.sin(w["coil"] + 6*t + 4*voice.level), .22, 1)
        put(rgb, i, cloud * grid * power * gas * 1.62, c["gas"])
        put(rgb, i, cut(offset - .19 - .09*e.thump, .036) * gas * power * pair, c["arc"])

    # Crossed wires in the caps conduct on the hats. A clap bridges the gap
    # between their terminals, first on the front, then down both sides.
    i, u, across, near = w["head"]
    arc = cut(abs(u) - abs(1.-a*2.1), .16 + .03*hot)
    crest = arc * np.maximum(0., 1.-a) * np.where(across & near, 1., .68)
    put(rgb, i, crest * drive, c["arc"] if s.drops else c["pin"])
    if gas > .02:
        balance = .5 + .32*np.sin(1.57*t) if block % 2 else .84 - .64*bass
        put(rgb, i, cut(abs(u)-balance, .10+.035*hot) * gas * np.where(near, .88, .46), c["grid"])
    cap = np.where(w["mesh"], .33*gas + e.air, (.28*gas + .62*e.crack)*drive)
    put(rgb, w["cap"], cap*np.where(w["face"], 1., .54), c["grid"] if s.drops else c["heater"])
    gain = s.light * supply * (.8 + .2*hot - .2*voice.shine) * alive
    rgb *= float(gain)

    # Each syllable strikes a bright collar. Its overtones peel off in opposite
    # directions in the other glass. The rear pair only sing after ignition.
    hit = max(0., 1.-age*1.65)
    width = .041 + .043*voice.level + .028*hit
    fork = np.where(pair, cut(y - centre, width), cut(abs(y - centre)-min(.38, age*.57), width*.53))
    sing = max(voice.level, .86*hit, .44*voice.shine)
    put(rgb, w["post"], fork * np.where(front, 1., .18*gas) * (1.1*sing+.08) *
        s.hero_light * alive * (.5+.5*supply), c["voice"])
