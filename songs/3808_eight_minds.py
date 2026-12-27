"""Brains. Eight mauve nerve knots reach out with rows of lime suckers.
The sung line jumps from grip to grip on the front. An ivory command from
the rear crown goes unanswered until four arms wind the front into a knot.
At the next drop all eight obey, grab in pairs and wring the bars between
them. The arms tire at different rates and slip loose one by one."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Brains", "artist": "The Presets", "bpm": 128.0, "seconds": 117}
SWATCHES = {"skin": "#c147dc", "sucker": "#afff14", "order": "#fff7df"}
KNOBS = {"reach": Knob(1., .45, 1.4), "suckers": Knob(4., 2., 7.)}
PADS = {"clench": Pad("fire", "sucker"), "obey": Pad("hold", "order")}


def setup(cube):
    # Coordinates along each possible arm, excluding the corner cages.
    arms = {}
    for j in range(8):
        for bit in (1, 2, 4):
            i, u = cube.route(j, j ^ bit)
            i, u = i[cube.edges[i]], u[cube.edges[i]]
            if not j & 1:  # one lit tendon on the rear arms
                axis = (4,2,1).index(bit)
                outside = np.abs(np.delete(cube.xyz[i], axis, axis=1)).sum(axis=1)
                keep = outside > outside.max()-.08
                i, u = i[keep], u[keep]
            arms[j, bit] = i, ((u-u.min())/np.ptp(u)).astype(np.float32)
    i = np.flatnonzero(cube.corners)
    node = np.argmin(np.linalg.norm(cube.xyz[i,None]-cube.corner_xyz, axis=2), axis=1)
    lamp, u = arms[2, 4]
    return dict(hero=Hero("voice", 365, 900), score=Score(), arms=arms, joints=i,
                node=node, cross=cube.diagonals[i], lamp=lamp, mid=abs(u-.5)*2,
                rate=1/np.array([5., 3., 7., 4.5, 6., 3.5, 5.5, 2.5]),
                delay=np.array([3., 1., 5., 2., 6., 4., 7., 0.]),
                age=np.full(8, 9.), grip=np.zeros(8), time=0., manual=False, call=99.,
                lock=99., mark=1, side=0, pitch=.5, voice=9., start=0, drop=0)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 365, 900), time=0., call=99., lock=99., manual=False,
                 voice=9., start=0, drop=0)
        v["grip"][:] = 0
        v["age"][:] = 9
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["age"] += dt
    v["call"] += dt
    v["lock"] += dt
    v["voice"] += dt
    if s.drop:
        v.update(start=e.beats, drop=s.drops, lock=0., manual=False)
        if f.track and f.track.phrase:
            v["drop"] = max(s.drops, sum(p.kind == "chorus" and
                (not n or f.track.phrases[n-1].kind != "chorus")
                for n,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
    if f.pad["clench"].pressed:
        v["lock"], v["manual"] = 0., True
    n = e.beats-v["start"]
    second = v["drop"] >= 2 or v["manual"]
    if e.beat and n % 16 == 8 or s.togo < 4 and v["call"] > 5:
        v["call"] = 0.
    if e.kick:
        v["age"][[0,1,4,5]] = 0.
    if e.snap:
        v["age"][[2,3,6,7]] = 0.
    if h.note or h.on and abs(h.pitch-v["pitch"]) > .23 and v["voice"] > .34:
        v["side"] ^= 4
        v.update(mark=1+v["side"]+2*int(h.pitch>.32), pitch=h.pitch, voice=0.)
        v["age"][v["mark"]] = 0.
    if f.pad["obey"].held:
        v["lock"] = min(v["lock"], 1.)
        second = True
    # The mouths meet only while the order holds. Each ganglion then
    # reverts to its own cycle of extension, suction and fast recoil.
    release = np.clip((8.+v["delay"]-v["lock"])*1.6, 0, 1)
    t = v["time"]
    phase = (t*v["rate"] + v["delay"]*.17) % 1
    pull = np.minimum(phase*1.32, (1-phase)*4.1)
    hit = np.exp(-v["age"]/.38)
    drive = max(s.drive, float(v["lock"]<8))
    low = min(1., e.rumble)
    aim = .11+.24*pull+drive*(.10+.25*pull+.14*low)+.34*hit
    if second:
        squeeze = .39 + .16*np.cos(np.pi*v["lock"]) + .11*low
    else:
        squeeze = .72+.18*e.thump
    aim += (squeeze-aim)*release
    v["grip"] += (aim-v["grip"])*(1-np.exp(-dt/.105))
    if s.drop or f.pad["clench"].pressed:
        v["grip"][:] = .49 if second else .84
    breath = np.clip(s.togo/8,0,1)
    force = (.4+.6*drive)*(.46+.54*breath)
    # Only one arm owns each bar in a twist. In a tug the two arms
    # pull along it from opposite ends. Rear knots can reach forwards.
    pair = second if v["lock"]<8 else bool(n//8 % 2)
    reverse = bool(n//16 % 2) ^ bool(s.scene%2)
    if second and v["lock"] < 8:
        reverse = bool(int(v["lock"]/2)%2)
        for a in ((3,7) if reverse else (1,5)):
            i,u = v["arms"][a,4 if reverse else 2]
            # A muscle contracts along the free bar on the kick.
            gap = abs(abs(u-.5)-.41*(1-e.thump))
            rgb[i] += c["sucker"]*(np.clip((.126-gap)*28,0,1)*(.35+.65*e.thump))[:,None]
    voice = max(np.exp(-v["voice"]/.44), .75*h.level)
    for j in range(8):
        front = j & 1
        across = bool(j&4) ^ bool(j&2) ^ reverse
        bit = (2 if reverse else 4) if pair else (4 if across else 2)
        if not front and (not pair or s.scene%2 and v["lock"]>8):
            bit = 1
        i, u = v["arms"][j,bit]
        reach = min(.99, v["grip"][j]*f.knob["reach"])
        d = reach-u
        body = np.clip(d*36,0,1)
        power = force*(1. if front else .54)*(.49+.38*hit[j]+.36*release[j])
        rings = np.abs(d*(f.knob["suckers"]+.75*low) - .12)
        cup = (abs(rings-np.rint(rings)) < .136)*body
        palm = body*(d<.095)
        rgb[i] += c["skin"]*(body*(1-.85*cup)*power)[:,None]
        rgb[i] += c["sucker"]*((cup+.68*palm)*power*(.66+.63*low))[:,None]
        if j == v["mark"]:
            bite = np.clip((.19-abs(d-.025))*25,0,1)
            rgb[i] += c["order"]*(bite*voice*s.hero_light)[:,None]
    i, j = v["joints"], v["node"]
    nerve = (v["cross"] | (((hit[j]>.52) | (release[j]>.5)) & (j%2==1))) * (.24+.43*hit[j]+.32*release[j])
    rgb[i] += c["skin"]*(nerve*force*np.where(j%2,1.,.48))[:,None]
    rgb[i] += c["order"]*((j==v["mark"])*voice*v["cross"]*.85)[:,None]
    # One small lamp and a divided command, descending the two rear uprights.
    q = v["call"]
    rgb[v["lamp"]] += c["order"]*((v["mid"]<.11)*(.18+.32*np.exp(-q)))[:,None]
    if q<4:
        rgb[v["lamp"]] += c["order"]*((abs(v["mid"]-q)<.13)*.48)[:,None]
        for a in (2,6):
            i,u = v["arms"][a,2]
            rgb[i] += c["order"]*((abs(u-(q-1)/2.6)<.095)*.47)[:,None]
    rgb *= s.light*min(1., .15+3*f.energy)
