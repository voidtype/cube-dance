"""A slit of teal glass tilts from temple to temple. A glint under the brim gives the eyes away.
The bass works the cuffs, kicks knock at the hinges and claps throw reflections along the arms.
The first big bass entrance lifts the mask in gold. Each syllable slams the slit shut again.
In the break only the spying eyes remain, then a second visor opens upside down underneath."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "170858_U_Don_t_Know_Me_feat__Duane_Harden_Original_Mix", "artist": "", "bpm": 129.99, "seconds": 486}
SWATCHES = {"glass": "#00eac3", "deep": "#007686", "brass": "#ff8505", "sun": "#ffcf36", "glint": "#cafff3"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    post = g.post
    brow = (z > .72) & (y > .72) & ~post
    arm = cube.rails & (np.abs(z) < .77) & (y > 0)
    # Unfold the two sides of the front arch. Zero is the centre of the forehead.
    arch = np.where(brow, np.abs(x), 1.77-y)
    return dict(score=Score(), voice=Hero("voice", 275, 1220), g=g, brow=brow,
                arch=arch, front=(z > .72), arm=arm, side=np.sign(x),
                foot=np.maximum(0, y+.77)+np.maximum(0, .77-np.abs(x))+np.maximum(0, .77-z),
                tilt=np.arctan2(z,x), clock=0., kick=8., clap=8., blink=8., look=0.,
                hand=1, fast=0., slow=0., lift=90., turns=0, start=0, age=0.)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(kick=8., clap=8., blink=8., fast=0., slow=0., lift=90., age=0.,
                  start=0, turns=0, voice=Hero("voice", 275, 1220))
    h, g = st["voice"], st["g"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    x, y, z, side = g.x, g.y, g.z, st["side"]
    st["age"] += dt
    st["clock"] += dt
    st["lift"] += dt
    # No phrase marks on this mix. Listen for the bass replacing the filtered drums.
    low = e.rumble*.19
    if f.audio.wave is not None and len(f.audio.wave) >= 64:
        v = np.cumsum(f.audio.wave.mean(axis=1))
        low = np.mean(np.abs(v[14:]-v[:-14]))/14
    for name, tau in (("fast", .56), ("slow", 13)):
        st[name] += (low-st[name])*(1-np.exp(-dt/tau))
    surge = st["age"] > 22 and st["fast"] > max(.043, 1.50*st["slow"])
    if s.drop or (surge or e.drop) and st["lift"] > 38:
        st.update(lift=0., turns=st["turns"]+1, start=e.beats)
    lift = st["lift"]
    reveal = min(1., max(0., (15-lift)/5))
    weight = min(1., max(0., (st["fast"]-.023)*8))
    drive = max(reveal, s.drive*(.4+.6*weight), .72*weight)
    count = e.beats-st["start"]
    act, answer, cross = (count//32 + st["turns"])%5, count//8%2, count//16%2
    twin = st["turns"] >= 2 and (reveal or act in (1,3))
    t = st["clock"]
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["blink"] = 0. if h.note else st["blink"]+dt
    if h.note:
        st["look"] = .19+.43*h.pitch
        st["hand"] *= -1
    blink = np.exp(-st["blink"]/.28)
    front = st["front"]
    alive = min(1., .22+3*f.energy)
    def ink(name, mask, amount):
        a = (mask*amount).astype(np.float32)
        for k in range(3):
            rgb[:, k] += c[name][k]*a

    # The cuffs slide along the floor and then bend up at both wrists.
    cuff = st["foot"]
    bass = min(1., e.rumble)
    size = .06+.13*bass+.045*drive
    near = np.abs(cuff-(.13+.44*bass+.18*side*np.sin(t*.79)))
    ink("deep", (near<size) & (y<0) & (z>.12), (.43+.56*drive)*(.6+.4*bass))
    ink("glass", (near<.063) & (y<0) & (z>.12), (.34+.55*bass)*drive)
    kick = st["kick"]
    if kick < 1:
        d = cuff-(.08+1.45*kick)
        ink("brass", (y<.5) & (np.abs(d)<.205) & (z>-.27) & (~g.corner | (side==st['hand']) | (reveal>.1)),
            (1-kick)*(.46+.55*drive))
    # Claps bounce off the temple, offbeat hats pick out the rivets.
    clap = st["clap"]
    if clap < 1.25:
        arm = (1-z if not cross else np.abs(z))
        ink("sun", st["arm"] & (np.abs(arm-1.56*clap)<.32),
            (.38+.52*drive)*(1-.56*clap))
        ink("brass", st["brow"] & (np.abs(x)>.77-.58*clap) & ((side==st['hand']) | (reveal>.1)) & (~g.corner | f.cube.diagonals | (reveal>.1)), (.9-.67*clap)*drive)
    hat = e.air*max(0., 1-abs(f.audio.beat-.53)*4)
    ink("glint", g.corner & f.cube.diagonals & (y>0) & ((side>0)==bool(answer)), .85*hat)

    # The travelling slot. Change its bevel and the angle of the two halves independently.
    phase = t*np.pi/(8 if act in (0,3) else 4)
    cant = .22*np.sin(st["tilt"]+phase)*(-1 if cross else 1)
    centre = .24 + cant + .13*np.sin(phase*2) + .10*h.pitch
    if act == 2:
        centre = .16 + side*.34*np.cos(phase)
    elif act == 4:
        centre = .28 + .29*np.sin(phase+side*1.5)
    spread = (.095+.105*drive+.26*reveal)*(1-.79*blink*min(1.,lift/2))
    gap = np.abs((np.abs(y) if twin else y)-centre)
    posts = g.post & (front | (reveal>.1))
    ink("glass", posts & (gap<spread), np.where(front, .85, .39))
    ink("deep", posts & front & (gap>spread+.07) & (gap<spread+.14), .85)
    # On the bass return both halves fly up together. A dark central notch stays in the gold.
    width = .12+.195*drive+.57*reveal
    tip = .42+.22*np.cos(phase)+(.29 if answer else 0)+.38*blink
    rim = np.abs(st["arch"]-tip)
    arch = front & (g.post | st["brow"]) & (~g.corner | (reveal>.1) | ((side==st['hand']) & (drive>.62)))
    gold = (.17+.52*drive+.43*reveal)*(1-.74*blink*min(1.,lift/2))
    ink("brass", arch & (rim<width) & (np.abs(x)>.115), gold)
    ink("sun", arch & (np.abs(rim-width)<.065), gold)
    if reveal or twin:
        ink("sun", st["arm"] & (z>-.6) & (np.abs(z-.1)<.19+.39*reveal), .42+.55*reveal)
        if twin:
            ink("brass", front & (y<-.73) & (np.abs(x)>.2), .61+.32*reveal)
    rgb *= alive*s.light*(.48+.32*drive+.34*reveal)*(1-.22*h.shine)
    # The vocal cuts a dark pupil through the moving brow, flanked by two bright lashes.
    pupil = np.abs(np.abs(x)-(.30+.13*np.sin(phase)+.26*st["look"]+.08*side*st["hand"]))
    rgb[st["brow"] & (pupil<.082)] *= .05
    ink("glint", st["brow"] & (pupil>.082) & (pupil<.16+.06*blink),
        (.4+.48*h.level+.29*blink)*s.hero_light*alive)
    ink("glint", posts & front & (gap<.05+.10*blink), (.45+.76*blink)*s.hero_light*alive)
