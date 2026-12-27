"""Two salmon-pink rollers jamming in a doorway. Bass strokes wrench them up and
down in opposite directions and leave a sore raspberry seam. The kick makes
them bulge out sideways, the snare strips off curls of skin. Talc erupts out of
the pinch at the drop. The rollers slip free and run double time. Later the
powder comes out in two rings and the far pair starts rolling across the grain."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Chubrub", "artist": "Ed Rush, Ed Rush, Optical", "bpm": 175.0, "seconds": 420}
SWATCHES = {"skin": "#ff655c", "sore": "#df003d", "rub": "#ff2384",
            "talc": "#fffaff", "silk": "#ffbca3"}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T.astype(np.float32)
    a = abs(cube.xyz).argmin(1)
    # Round the outer corners of each shoulder, plane the meeting faces flat.
    dx = np.maximum(abs(x)-.86, 0)
    depth = np.maximum(.85-z, 0)
    curve = dx*dx + depth*depth*.49
    seam = (a == 0) & (z > 0)
    rails = a == 2
    back = (a != 2) & (z < 0)
    powder = cube.rng.random(cube.n).astype(np.float32)
    # Geodesic from each end of the pinched seam, wrapping over the corners.
    distance = np.where(a == 0, abs(x)+1-z,
                        np.where(a == 1, 2-abs(y)+1-z, 2-z))
    def group(mask, *values):
        return (np.flatnonzero(mask), *(v[mask] for v in values))
    return dict(h=Hero("bass", 48, 225), score=Score(), powder=powder, distance=distance,
                body=group(z > .15, y, np.sign(x), curve, x, z),
                seam=group(seam, x, np.sign(y)), sides=group(rails, z, np.sign(x*y), powder),
                aft=group(back, x, y, np.sign(x), a == 0), up=np.sign(y), side=np.sign(x),
                pos=0., vel=0., parity=1, kick=9., snap=9., note=9., low=0., roll=0.,
                beat=0, heat=0., pressure=0., swell=0.)


def band(d, width):
    return np.clip(.5+(width-abs(d))*30, 0, 1)


def add(rgb, colour, w, ids=None):
    k = np.flatnonzero(w>.006)
    if len(k):
        loc = ids[k] if ids is not None else k
        weight = w[k].astype(np.float32)
        for j in range(3):
            rgb[loc,j] += weight*colour[j]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(pos=0., vel=0., parity=1, kick=9., snap=9., note=9., low=0., roll=0.,
                  beat=0, heat=0., pressure=0., swell=0.)
    if s.drop:
        st.update(beat=e.beats, parity=1, roll=0.)
    n = e.beats-st["beat"]
    phrase = (n//32+s.drops)%4
    shift = 1 if n//8%2 else -1
    second = s.drops%2 == 0 and s.drops > 0
    free = max(0., min(1., (32-s.since)/8))
    opening = max(0., min(1., (11-s.since)/3))
    live = min(1., f.energy*3.6)
    drive = max(.64*e.drive, s.drive, opening)
    # Keep the first quiet bars close to the seam.
    quiet = bool(f.track and f.track.phrase and f.track.phrase.kind in ("intro", "outro"))
    if quiet:
        drive *= .32
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.27))
    st["pressure"] += (h.level-st["pressure"])*(1-np.exp(-dt/.16))
    force = .61*st["pressure"]+.39*st["low"]
    st["swell"] += (drive-st["swell"])*(1-np.exp(-dt/1.3))
    mass = max(st["swell"], opening)
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    k, sn = st["kick"], st["snap"]
    st["note"] += dt
    if h.note or (e.kick and st["note"] > .9):
        st["parity"] *= -1
        st["note"] = 0.
    tension = np.exp(-st["note"]/.46)
    st["heat"] += (force*drive-st["heat"])*(1-np.exp(-dt/2.0))
    st["roll"] += dt*(.12+.35*mass+.32*force)*(1+free)
    cycle = st["roll"]
    # Stick, then let go. A damped spring carries the weight past the stopping
    # point of each bass stroke. Once powdered the two slip continuously.
    aim = st["parity"]*(.25+.27*force+.23*tension)
    slip = np.sin(cycle*np.pi + .65*h.pitch)
    aim = aim*(1-free)+slip*.80*free
    if phrase == 3:
        aim *= .67+.39*e.thump
    if mass < .30:
        aim = .30*np.sin(.78*cycle)
    # Stable for skipped frames too.
    step = min(dt,.13)
    rate = 8+4*free
    gap = st["pos"]-aim
    impulse = st["vel"]+rate*gap
    st["pos"] = aim+(gap+impulse*step)*np.exp(-rate*step)
    st["vel"] = (st["vel"]-rate*step*impulse)*np.exp(-rate*step)
    offset = st["pos"]
    pinch = min(1., .21+.095*max(0., s.togo)) if not opening else 1.
    light = live*pinch*(1+.26*opening)

    # Rear counterweights. For the second release the contact line turns 90 degrees.
    i, x, y, side, rail = st["aft"]
    if second or phrase == 2:
        d = x+np.sign(y)*offset
        use = rail
    else:
        d = y+side*offset
        use = ~rail
    fat = .09+.14*force+.16*opening
    add(rgb, c["sore"], band(d, fat)*use*(.16+.48*mass), i)
    add(rgb, c["skin"], band(abs(d)-fat, .044)*use*mass*.46, i)

    # The kick forces pressure down the four returns. The snare shaves a
    # spiralling ribbon back toward the crowd, alternating pairs on the offside.
    i, z, diag, speck = st["sides"]
    if k < 1.45 and not quiet:
        d = z-1.08+2.1*k+.21*diag*shift
        add(rgb, c["rub"], band(d,.26+.11*opening)*((diag == shift) | (opening > 0))*(.33+.51*drive), i)
        add(rgb, c["silk"], band(d+.20,.052)*((diag == shift) | (opening > 0))*drive*.61, i)
    if sn < 1.5 and not quiet:
        d = z+.95-sn*1.97
        if n//16%2:
            d = abs(d)-.29
        ribbon = band(d,.13 if n//16%2 else .23)*((diag != shift) | (opening > 0))
        add(rgb, c["talc"], ribbon*(.34+.66*(speck>.46))*(.28+.64*drive), i)
    rgb *= s.light*light

    # Two moving solids. A hard rounded cap, a slant of light over the skin
    # and a groove which sticks and slides with the bass. A darker cut between
    # compression folds keeps even the fattest part legible at a distance.
    i, y, side, curve, x, z = st["body"]
    local = y-side*offset
    if second and free:
        # Double rollers part in the middle on the return.
        local = (1-free)*local + free*(abs(y)-.48-side*offset*.48)
    if phrase == 1:
        local = local + shift*(1-z)*.5
    belly = .07+.16*mass+.06*force+.09*e.thump
    radius = .21+.072*mass+.075*opening
    if second and free:
        belly *= 1-.50*free
        radius *= 1-.14*free
    if quiet:
        belly *= .48
        radius *= .80
    wall = np.sqrt(curve + np.maximum(abs(local)-belly, 0)**2) - radius
    skin = np.clip(.5-wall*29, 0, 1)
    stripe = local + side*(.5*(1-z)+.30*(abs(x)-.95))
    if phrase in (2, 3):
        stripe = abs(stripe)-.22
    nick = band(stripe-.10*shift, .08)
    core = skin*(1-.90*nick)
    highlight = band(stripe+.14*shift,.06)*skin
    gain = live*s.hero_light*(.30+.70*pinch)
    add(rgb, c["skin"], core*(.40+.38*mass+.18*tension)*gain, i)
    add(rgb, c["rub"], band(wall,.044)*(.41+.51*force)*gain, i)
    add(rgb, c["silk"], highlight*(.42+.38*free+.32*tension)*gain, i)

    # A red pinch on the top and bottom fronts, travelling in contrary motion.
    i, x, sign = st["seam"]
    joint = x-.44*sign*offset
    edge = abs(joint) - (.065+.145*force)
    bruise = band(edge,.074+.046*mass)
    add(rgb, c["sore"], bruise*(.51+.42*st["heat"])*gain, i)
    add(rgb, c["rub"], band(joint,.052+.11*tension)*(.42+.46*force)*gain, i)
    if sn < 1. and not quiet:
        add(rgb, c["silk"], band(abs(joint)-1.4*sn,.11)*(1-sn)*gain, i)

    # Particles travel the actual distance around each bend. Alternate exits
    # on the third blowout. The chalk then collects on the outside of the rolls.
    if s.since < 5:
        d = st["distance"]-s.since*1.45
        if second:
            d = abs(d+.25)-.53
        if s.drops >= 3:
            d = d+.40*st["up"]*st["side"]
        cloud = band(d+.23*(st["powder"]-.5), .32 if second else .50)
        add(rgb, c["talc"], cloud*(.22+.85*(st["powder"]>.35))*gain)
    if free > 0:
        i = st["body"][0]
        add(rgb, c["talc"], band(wall+.06,.075)*(.28+.48*(st["powder"][i]>.56))*free*gain, i)
