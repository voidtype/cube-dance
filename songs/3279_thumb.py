"""Thumbs Up. A blue hose coughs at the front left foot. A bubblegum thumb
pinches it down on the riff, shooting a silver fan through the narrowing gap.
The sub bends the hose, kicks pump a bolus through it and the snare sprays
water over the side rails. At the drop the nozzle breaks free and bucks up
the left post. It starts on the far lip for the reprise, then both ends fight
over the same jet. In the pauses, beads of water run back down to the grass."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Thumbs Up (For Rock N' Roll)", "artist": "Kill The Noise, Feed Me",
        "bpm": 125.72, "seconds": 271}
SWATCHES = {"hose": "#103aff", "water": "#009fff", "spray": "#b3edff",
            "thumb": "#ff209b", "nail": "#ffa8cf"}


def setup(cube):
    x, y, z = cube.xyz.T
    frame = np.flatnonzero((z >= .99) & (cube.corners | cube.posts |
                          np.isin(np.arange(cube.n), np.concatenate([cube.paths[1], cube.paths[3]]))))
    x1, y1 = x[frame], y[frame]
    # Distances around the front square. Zero is the left foot. Along the
    # left post it increases to one, then along the roof it increases to two.
    u = ((np.arctan2(y1, x1)+np.pi*.75)*(-2/np.pi))%4
    lane = np.zeros(cube.n, 'f')
    for r in cube.runs:
        lane[r] = cube.rng.uniform(-1, 1)
    sides = np.concatenate(cube.paths[8:])
    rear = np.flatnonzero(cube.posts & (z < 0))
    return dict(score=Score(), hero=Hero("lead", 275, 1280),
                frame=frame, u=u, opposite=(x1 > .98) & (abs(y1) < 1),
                height=(1+y1)*.5, lane=lane[frame], fleck=cube.rng.random(len(frame)).astype('f'),
                sides=sides, z=(1-z[sides])*.5, high=y[sides]>0, rhs=x[sides]>0,
                ripple=lane[sides], rear=rear, fall=(1-y[rear])*.5, bead=lane[rear],
                time=0., kick=8., snap=8., bass=0., clamp=0., jet=[], arm=1,
                pos=0., angle=0., version=0)


def colour(rgb, pixels, level, tint):
    keep = np.flatnonzero(level > .006)
    pix, val = pixels[keep], level[keep]
    for k in range(3):
        rgb[pix, k] += val*tint[k]


def wrap(d):
    return (d+2)%4-2


def render(f, rgb):
    t, c = f.state, f.colour
    if f.discontinuity:
        t.update(kick=8., snap=8., clamp=0., arm=1, jet=[], bass=0., angle=0., version=0,
                 pos=0., hero=Hero("lead", 275, 1280))
    h = t["hero"]
    s = t["score"].follow(f, h)
    e, db = s.ear, f.dt/s.span
    t["time"] += db
    t["kick"] = 0. if e.kick else t["kick"]+db
    if e.snap:
        t["arm"] *= -1
        t["snap"] = 0.
    else:
        t["snap"] += db
    t["bass"] += (e.rumble-t["bass"])*(1-np.exp(-db/.14))
    sub = t["bass"]
    if s.drop:
        part = f.track.phrase if f.track else None
        v = s.drops
        if part:
            if part.name == "Chorus 2":
                v = 3
            elif any(p.kind == "down" and p.end <= part.time for p in f.track.phrases):
                v = 2
        t.update(version=v, angle=0., jet=[], kick=0.)
    v = t["version"]
    throw = min(1., max(0., (13-s.since)/5))
    go = max(throw, s.drive)
    live = min(1., 3*f.energy)
    act = int(s.since if v else e.beats)//8
    recoil = .23*e.thump*go
    t["clamp"] += (h.level-t["clamp"])*(1-np.exp(-db/.095))
    pinch = t["clamp"]
    t["angle"] += db*(.48+1.65*go*sub+.72*go*e.crack)
    phase = t["angle"]
    # Hose wriggles at the foot until the pressure tears it loose. On
    # alternate phrases it swings off the roof or coils on the ground.
    way = -1 if v == 2 or (act%4 == 3 and not throw) else 1
    anchor = 3. if v == 2 else 0.
    flex = .1*np.sin(phase)+.22*sub-.14-recoil
    if v:
        flex += go*((.82 if act%4 < 2 else .3)+.72*np.sin(phase)+.29*np.sin(phase*2.1))
    elif act%4 >= 2:
        flex += .48*go*np.sin(phase*.65)
    target = anchor+way*flex
    t["pos"] += float(wrap(target-t["pos"]))*(1-np.exp(-db/(.11 if throw else .24)))
    p, u, lane = t["frame"], t["u"], t["lane"]
    d = wrap(u-t["pos"])*way
    # A thick continuous blue elbow; on the sub, a kink and a pulse
    # of pale water run through its separate strands.
    tail = .38+.43*sub+.26*go+.27*throw
    kink = d+lane*(.065+.105*go*np.sin(phase+5*d))
    tube = (kink < -.06) & (kink > -tail)
    colour(rgb, p, tube*(.79+.23*sub), c["hose"])
    pump = t["kick"]*2.45-tail+.15
    bubble = np.clip(1-abs(kink-pump)/(.14+.23*go), 0, 1)
    colour(rgb, p, bubble*(.47+.6*go), c["water"])
    # Loose stream at low pressure, pinched to a ribbon on the upper strings.
    length = .29+.29*sub+.35*e.thump+pinch*(.37+.46*go)
    fan = d+lane*(.28-.19*pinch)*np.maximum(d, 0)
    cord = (fan > .09) & (fan < length) & (lane < 1-.75*pinch)
    colour(rgb, p, cord*(.53+.37*sub), c["water"])
    # Each backbeat sprays a pair of rails on opposite sides of the nozzle.
    z = t["z"]
    pair = t["high"] ^ t["rhs"]
    back = (pair == (t["arm"] > 0))
    distance = z*(1+.27*t["ripple"])
    wave = 1.75*t["snap"]-distance
    spray = np.clip(1-abs(wave)/.31, 0, 1)
    colour(rgb, t["sides"], spray*(back | (throw > .1))*(.19+.81*go), c["spray"])
    # The opposite post catches the backbeat as a burst of spray.
    # A high, narrow splash breaks into droplets which fall back together.
    height = min(1., t["snap"]*1.68)
    reach = (.42+.49*sub)*4*height*(1-height)
    splash = abs(t["height"]-reach-.15*lane)
    beads = t["opposite"]*(.39+.61*(t["fleck"] > .53))*(height < 1)
    colour(rgb, p, beads*np.clip((.28-splash)*7, 0, 1)*go, c["water"])
    colour(rgb, p, beads*(splash < .067)*go, c["spray"])
    # Runoff follows the roof line into the depth of the cube.
    wet = abs(distance-(.36+.26*np.sin(phase*1.4))) < .085+.175*sub
    colour(rgb, t["sides"], wet*(t["high"] == bool(act%2))*(.23+.58*go), c["hose"])
    bead = (t["fall"]-t["time"]*(.21+.07*t["bead"])+t["bead"])%1
    colour(rgb, t["rear"], np.clip(1-bead/.19, 0, 1)*(.25+.39*go), c["water"])
    # At release the jet snaps in a wide arc. Last chorus, a second
    # nozzle bucks against the first from two edges away.
    if throw or v >= 3:
        bounce = wrap(u+t["pos"]-2)
        arc = np.abs(bounce+.26*np.sin(phase*2.2)+.23*lane)
        coat = np.clip((.65-arc)*7, 0, 1)*max(throw, .65*go)*(arc > .095)
        colour(rgb, p, coat, c["water"])
        colour(rgb, p, coat*(t["fleck"] > .62)*.85, c["spray"])
        if v >= 3:
            colour(rgb, p, (abs(bounce)<.14)*go, c["thumb"])
    shut = min(1., max(.19, s.togo/8))
    rgb *= live*shut*s.light*(1-.3*h.shine)*(1+.34*throw)
    # The thumb and its nail. The jet leaves the nozzle where it was
    # when the note struck and travels independently after that.
    press = d-.2*(1-pinch)-.04*lane
    skin = abs(press) < .13+.086*pinch
    power = live*(.4+.6*shut)*s.hero_light
    rgb[p[skin]] *= .16
    colour(rgb, p, skin*(.64+.46*pinch)*power, c["thumb"])
    colour(rgb, p, (abs(press+.07)<.044)*power, c["nail"])
    if h.note or s.drop:
        t["jet"] = t["jet"][-2:]+[[t["pos"], way, float(h.pitch), 0.]]
    for jet in t["jet"]:
        start, sign, pitch, age = jet
        jet[3] += db
        speed = 1.78+1.33*pitch+.57*go
        edge = wrap((u-start)*sign-.26-speed*age+age*lane*(.77-.57*pitch))
        foam = np.clip(1.4-abs(edge)/(.235-.112*pitch), 0, 1)
        bright = min(1., max(0., 1.35-age*1.45))
        colour(rgb, p, foam*power*bright*1.22*~skin, c["spray"])
    t["jet"] = [j for j in t["jet"] if j[3] < .93]
