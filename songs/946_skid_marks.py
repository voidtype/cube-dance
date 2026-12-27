"""White headlights go broadside on a white road, with no colour until the drop. The pitched hook yanks
the steering wheel, cutting two black tracks through the light. A clap shakes
foil over the bend. On the drop a solid heart swells out of the middle on every
kick, painting the cube pink. The pink burns to red, then black, as the next one grows.
Halfway through the drop the hearts burst out of the corners instead, a new corner every beat.
The last drop has a tone that never stops rising, so white bands never stop climbing through it."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Tokio Drift x Hollaback Girl [Macon RMX]", "artist": "", "bpm": 148.0, "seconds": 311}
SWATCHES = {"road": "#fc0072", "burn": "#c80010", "foil": "#ff2a10", "beam": "#ffd0e0", "heart": "#ff0008",
            "white": "#ffffff", "cool": "#c4d2ff"}


SWELL = .58  # of a beat, for a heart to grow from the middle to the last corner


def heart(x, y, z):
    """How big a solid heart round the middle has to be to reach each light, 0 to 1."""
    big = size_of(x, y, z)
    return ((big - big.min()) / np.ptp(big)).astype(np.float32)


def size_of(x, y, z):
    small, big = np.full(len(x), .01), np.full(len(x), 9.)
    y = y + .12
    for _ in range(20):
        size = (small + big) / 2
        a, b, c = (x/size)**2, y/size, (z/size)**2
        inside = (a + .3*c + b*b - 1)**3 - (a + .1*c)*b**3 <= 0
        big, small = np.where(inside, size, big), np.where(inside, small, size)
    return big


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    low = np.flatnonzero((y < 0) & ~g.post)
    high = np.flatnonzero((y > 0) & ~g.post)
    # The two outer rows are the tyre marks. The car can overhang the
    # corners and fishtail a short way down either side street.
    street = np.arctan2(x[low], z[low]).astype(np.float32) * (4 / np.pi)
    top = np.arctan2(x[high], z[high]).astype(np.float32) * (4 / np.pi)
    wheel = (np.maximum(np.abs(x[low]), np.abs(z[low])) > .91) | g.corner[low]
    posts = []
    for side in (-1, 1):
        ix = np.flatnonzero(g.post & (x * side > 0))
        v = y[ix].astype(np.float32)
        v = .5 + .5*v/np.max(v)
        # Wind an actual helix round each square-section truss.
        dx, dz = x[ix]*side, np.abs(z[ix])
        theta = np.arctan2(dz - .5*(dz.max()+dz.min()), dx - .5*(dx.max()+dx.min()))
        posts.append((ix, v, theta.astype(np.float32), z[ix] > 0))
    lanes = []
    for side in (-1, 1):
        lo, _ = cube.route(1 if side < 0 else 5, 0 if side < 0 else 4)
        hi, _ = cube.route(3 if side < 0 else 7, 2 if side < 0 else 6)
        lanes.append((side, lo, hi, (1-z[lo])*.5, (1-z[hi])*.5))
    # Top left, bottom right, top right, bottom left. Each heart fills about half the front.
    bursts = [(size_of(x - a, y - b, z - 1) / 1.5).astype(np.float32) for a, b in ((-.9, .8), (.9, -.8), (.9, .8), (-.9, -.8))]
    return dict(height=((y - y.min()) / np.ptp(y)).astype(np.float32), climb=0., bursts=bursts, corner=0, was=0, depth=z, dice=np.random.default_rng(946), noise=np.ones(len(x), np.float32), tick=-1, ring=0, oh=9.,
                reach=heart(x, y, z)*SWELL, new=9., old=9., lanes=lanes, score=Score(), riff=Hero("lead", 424, 975), low=low, high=high,
                street=street, wheel=wheel, top=top, posts=posts,
                dash=np.cos(top*24) > .18, foil=g.grain[high], crossed=cube.diagonals[high],
                beat0=0, steering=1, side=1, gear=.5, slip=0., drift=0.,
                clap=4., kick=4., bass=0., spin=0., travel=0.)


def mix(rgb, ix, a, ca, b, cb, d, cd):
    for j in range(3):
        rgb[ix, j] = a*ca[j] + b*cb[j] + d*cd[j]


def place(f, s):
    """Beats since this drop landed, beats to the next one, how long this drop is, and the kind of phrase."""
    t = f.track
    if t is None or not t.phrases or t.elapsed is None:
        return s.since, s.togo, 64., ""
    since, togo, long, kind, before = 999., 99., 999., "", ""
    for p in t.phrases:
        beats = (t.elapsed - p.time) / s.span
        if p.kind == "chorus" and before != "chorus":
            if beats >= -.05:
                since, start = beats, p.time
            elif togo == 99.:
                togo = -beats
        if beats >= 0:
            kind = p.kind
        if p.kind == "chorus" and since < 999. and togo == 99.:
            long = (p.end - start) / s.span
        before = p.kind
    return since, togo, long, kind


def static(f, st, s, togo, build, dt, rgb):
    """White noise, new on every hit of the snare roll. The dots thin out to nothing."""
    tick = int(f.audio.beat * 4)
    if tick != st["tick"]:
        st["tick"] = tick
        st["noise"] = st["dice"].random(len(rgb), dtype=np.float32)
    # The roll stops eight beats out. By then only a few dots are left.
    many = .34 * min(1., max(0., togo - 1.) / (build - 4))**1.25
    dots = (st["noise"] < many).astype(np.float32)
    # O-o-o-o-o: every sung note is a ring, and each one is further back.
    st["oh"] += dt
    if st["riff"].note and st["oh"] > .4:
        st["ring"] = 0 if st["oh"] > 2.5 else (st["ring"] + 1) % 5
        st["oh"] = 0.
    if togo > 2:
        ring = np.abs(st["depth"] - (1 - .5*st["ring"])) < .13
        dots[ring] = np.maximum(dots[ring], max(0., 1 - st["oh"]/.8) * min(1., togo/24))
    on = min(1., 3.3*f.energy) if togo > 8 else 1.
    rgb[:] = f.colour["white"] * (dots*on)[:, None]


def burst(f, st, since, dt, rgb):
    """The second half of a drop: a heart bursts out of one corner, and out of another on the next beat."""
    rest = since % 32 >= 29.9
    st["new"] += dt
    st["old"] += dt
    if not rest and ((st["score"].ear.kick and st["new"] > .8) or st["new"] > 1.12):
        st["old"], st["new"] = st["new"], 0.
        st["was"], st["corner"] = st["corner"], st["corner"] + 1
    slow = 2. if since % 32 >= 28.6 else 1.
    rgb[:] = 0
    for corner, clock in ((st["was"], st["old"]), (st["corner"], st["new"])):
        far = st["bursts"][corner % 4]
        age = clock - far*.62
        lit = (age >= 0) & (far < 1)
        red = np.clip((age[lit] - .16) / .26, 0., 1.)[:, None]
        glow = np.clip((.95*slow - age[lit]) / (.5*slow), 0., 1.) * (1 - .45*far[lit]) * min(1., 3.3*f.energy)
        rgb[lit] = np.maximum(rgb[lit], (f.colour["road"]*(1 - red) + f.colour["heart"]*red) * glow[:, None])


def riser(f, st, dt, rgb):
    """The Shepard tone under the last drop. White bands climb for ever: each fades in at the
    floor and out at the ceiling, with the next one already on its way."""
    st["climb"] = (st["climb"] + dt / 6) % 1.
    where = (st["height"] - st["climb"]) * 3 % 1.  # three bands, evenly spaced
    band = np.clip((.17 - np.abs(where - .5)) * 14, 0., 1.)
    band *= (.12 + .88*np.sin(np.pi * st["height"])) * min(1., 3.3*f.energy)
    rgb *= (1 - band)[:, None]
    rgb += f.colour["white"] * band[:, None]


def hearts(f, st, s, since, dt, rgb):
    """Pink where a heart has just passed, then red, then black, middle first."""
    st["new"] += dt
    st["old"] += dt
    # The last two beats of every 32 are left alone. The heart before them burns out slowly.
    rest = since % 32 >= 29.9
    # One heart to a beat. If a fill hides the kick, the beat sends the next one.
    if s.drop or not rest and ((s.ear.kick and st["new"] > .8) or st["new"] > 1.12):
        st["old"], st["new"] = st["new"], 0.
    if since % 32 >= 28.6:
        age = st["new"] - st["reach"]
        age = np.where(age < 0, st["old"] - st["reach"], age)
        red = np.clip((age - .14) / .24, 0., 1.)[:, None]
        slow = np.clip((2.3 - age) / 1.9, 0., 1.) * (age >= 0) * min(1., 3.3*f.energy)
        rgb[:] = (f.colour["road"]*(1 - red) + f.colour["heart"]*red) * slow[:, None]
        return
    age = st["new"] - st["reach"]
    age = np.where(age < 0, st["old"] - st["reach"], age)
    red = np.clip((age - .14) / .24, 0., 1.)[:, None]
    glow = np.clip((.8 - age) / .4, 0., 1.) * (age >= 0) * min(1., 3.3*f.energy)
    rgb[:] = (f.colour["road"]*(1 - red) + f.colour["heart"]*red) * glow[:, None]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["riff"]
    s = st["score"].follow(f, h)
    dt, e = f.dt / s.span, s.ear
    if f.discontinuity:
        st.update(beat0=0, steering=1, side=1, gear=.5, slip=0., drift=0.,
                  clap=4., kick=4., bass=0., spin=0., travel=0.)
    if s.drop:
        st.update(beat0=e.beats, drift=0., spin=0., travel=0.)
    since, togo, long, kind = place(f, s)
    dropped = kind == "chorus" if kind else s.drops > 0 and s.since < 64 and s.drive > .5
    if dropped or s.drop:
        if since >= long / 2 and not s.drop:
            burst(f, st, since, dt, rgb)
        else:
            hearts(f, st, s, since, dt, rgb)
        if kind and togo == 99.:
            riser(f, st, dt, rgb)
        return
    build = 16 if kind == "intro" else 64
    if togo <= build:
        static(f, st, s, togo, build, dt, rgb)
        return
    # Only whites between the drops, so the pink and red belong to the hearts.
    c = {"road": c["cool"]*.62, "burn": c["cool"]*.45, "foil": c["white"]*.8, "beam": c["white"]}
    st["new"] = st["old"] = 9.
    beat = e.beats - st["beat0"]
    lap, move = (beat // 8) % 4, s.scene % 4
    boost = min(1., max(0., (11 - s.since)/3))
    drive = max(s.drive, boost)
    build = min(1., max(0., s.togo/8))
    on = min(1., 3.3*f.energy)
    power = on * s.light * (.31 + .69*build)
    star = on * s.hero_light * (.53 + .47*build)
    if h.note:
        st["gear"] = h.pitch
        st["steering"] *= -1
        st["slip"] = 1.
    if e.snap:
        st["side"] *= -1
    st["kick"] = 0. if e.kick or s.drop else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    st["slip"] *= np.exp(-4*dt)
    st["bass"] += (e.rumble - st["bass"]) * (1 - np.exp(-8*dt))
    k, a, b, skid = st["kick"], st["clap"], st["bass"], st["slip"]
    st["spin"] += dt*(.44 + .47*drive + .55*b + .68*skid)
    st["travel"] += dt*(.44 + .76*drive + .36*b + 1.18*skid) * (1.33 if lap == 3 else 1.)
    st["drift"] += (.32*st["steering"]*skid - st["drift"]) * (1 - np.exp(-dt*11))
    x = st["street"]
    arc = float(np.sin(st["travel"]))
    bend = float(.8 + .31*st["gear"] + .13*(lap == 1))
    car = float(arc*bend + st["drift"])
    if move in (1, 3):
        car = -car
    gap = np.abs(x - car)
    # Bass lengthens the pool of light. The separated grooves stay black
    # behind the car, with the two rear lights skating along their ends.
    wake = (x - car) * (1 if np.cos(st["travel"]) > 0 else -1)
    if move in (1, 3):
        wake = -wake
    road = (np.abs(x) < .66 + drive*(.34 + .54*b) + .29*boost)
    mark = st["wheel"] & (wake < -.15) & (wake > -.81 - .44*skid)
    asphalt = (road & ~mark).astype(np.float32) * (.39 + .35*drive + .22*b)
    lamp = ((gap < .122) | ((gap < .26) & (gap > .18))).astype(np.float32)
    lamp *= .73 + .51*skid + .38*h.level
    # On each kick a skid splits off the car and sweeps both side streets.
    tyre = np.abs(gap - 2.85*k) < .25 + .14*boost
    tyre = tyre.astype(np.float32) * drive * max(0., 1 - .93*k)
    tyre[mark] = 0
    asphalt[tyre > .15] *= .25
    asphalt[lamp > 0] = 0
    mix(rgb, st["low"], asphalt, c["road"]*power, tyre, c["burn"]*power, lamp, c["beam"]*star)

    # Claps throw a pair of ragged gold pom-poms. The off-beat hats pick
    # a dashed braking line out of the black space between them.
    r = st["top"]
    side = st["side"] if lap < 2 else -st["side"]
    strike = np.abs(r - side)
    if lap == 3 or boost:
        strike = np.abs(np.abs(r) - 1)
    radius = .21 + .76*min(1., a*1.48)
    foil = st["foil"]
    gold = (strike < radius) & ((foil > .28 + .38*a) | st["crossed"])
    gold = gold.astype(np.float32) * max(0., 1.24 - 1.28*a) * (.51 + .58*drive)
    hat = e.air * max(0., 1 - abs(f.audio.beat - .5)*4.6)
    blink = (st["dash"] & (np.abs(r) < .86)).astype(np.float32)*hat
    # The pitched sample throws its headlight reflection above the road.
    aim = (st["gear"] - .5)*1.44
    if lap & 1:
        aim *= -1
    reflection = np.abs(r - aim) < .13 + .2*skid
    flare = reflection.astype(np.float32)*(.85*skid + .55*h.shine)
    mix(rgb, st["high"], gold, c["foil"]*power, blink, c["road"]*power, flare, c["beam"]*star)

    # Twin high beams rake the side trusses from the bumper to the back.
    # Pitch decides distance, steering decides which one catches the roof.
    for side, lo, hi, u, above in st["lanes"]:
        outside = side == st["steering"]
        reach = min(1., .17 + .38 * b + .37 * st["gear"] + .22 * boost)
        tip = reach * min(1., (1 - skid) * 1.6 + .19)
        beam = np.clip((tip - u) * 14, 0, 1)
        glare = np.maximum(0., 1 - np.abs(u - tip) * 9)
        glow = beam * (.19 + .47 * drive) + glare * (.34 + .48 * h.shine)
        rgb[lo] *= (1 - .83 * beam)[:, None]
        rgb[lo] += np.outer(glow * star * (1. if outside else .56), c["beam"])
        if outside or boost > .35:
            rgb[hi] += np.outer(np.clip((tip - above)*14, 0, 1) * star * (.33 * b + .59 * skid + .28 * boost), c["beam"])

    # Front tyres grip, rear tyres slip. One upright takes the full helix,
    # then its partner answers in reverse. The kick lifts a separate bumper.
    for j, (ix, v, theta, front) in enumerate(st["posts"]):
        primary = (j == ((lap + s.drops + move) % 2))
        winding = s.drops > 0 and (primary or s.drops >= 2 or lap == 3)
        sense = 1 if primary else -1
        climb = v if primary or s.drops < 2 else 1-v
        height = .12 + .22*b + .26*drive + .24*boost
        if winding:
            height = min(1., .29 + 1.48*s.since, height + .35)
        turns = (2.35 if lap < 2 else 3.5) if winding else 1.1
        thread = np.cos(theta*sense + climb*(6.283*turns) - float(st["spin"]*6.283))
        coil = (thread > (.14 if winding else .64)) & (climb < height)
        coil &= front | (winding & (drive > .62))
        body = coil.astype(np.float32) * (.20 + .64*drive + .16*b)
        body[~front] *= .42 if primary else .23
        wave = np.abs(v - (1.3*k - .03)) < .14 + .064*boost
        hit = wave.astype(np.float32) * drive * max(0., 1 - k*.88)
        hit[~front] *= .48
        spot = float(.12 + .72*st["gear"])
        if winding and s.since < 4:
            spot = min(.94, .10 + .41*s.since)
        if not winding:
            spot = .21 + .53*b
        head = (np.abs(climb-spot) < .088) & front & (thread > -.48)
        beam = head.astype(np.float32) * (skid + .69*boost + .42*h.level)
        if winding:
            # A narrow white seam on the outside of each pink turn
            # makes the winding legible through the kick.
            beam[front & coil & (thread > .83)] += .85*boost + .24*drive
        body[beam > .23] = 0
        mix(rgb, ix, body, c["road" if primary else "burn"]*power, hit, c["burn"]*power, beam, c["beam"]*star)
