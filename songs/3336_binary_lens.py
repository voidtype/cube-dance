"""Zdarlight through a gravitational lens. Seven distant stars send gold dashes with
violet tails to the white three-point star at the front. The lens gathers them
into a single point, then splits it on the drop. The twins throw light across
the square, eclipsing each other on the bass. The next pair fall up and down
together and trade their tails. Every lead attack moves the white star."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Zdarlight - Fedde Le Grand & Deniz Koyu Remix",
        "artist": "Digitalism, Fedde Le Grand, Deniz Koyu", "bpm": 128.0, "seconds": 382}
SWATCHES = {"star": "#fff8ed", "solar": "#ff9906", "lens": "#8132ff", "umbra": "#410cdf"}
KNOBS = {"spikes": Knob(1, .45, 1.55), "delay": Knob(1, .1, 2)}
PADS = {"split": Pad("fire", "solar"), "eclipse": Pad("hold", "lens")}
SKY = (3, 7, 5, 1)


def setup(cube):
    g = Place(cube)
    p = cube.xyz01.astype(np.float32)
    axis = np.abs(p-.5).argmin(1)
    # Snap the two fixed coordinates to the truss, retaining the real width
    # of each corner in the image of the star.
    q = np.where(np.arange(3) == axis[:, None], p, np.rint(p))
    r = [np.abs(q-(v > 0)).sum(1).astype(np.float32) for v in cube.corner_xyz]
    return dict(score=Score(), lead=Hero("lead", 355, 1200), g=g, r=r,
                delay=np.array([.36, 0, 1.17, .73, .12, 1.43, .56, 1.25, .91, .42, 0, .22],
                               np.float32)[g.edge], front=(g.z>.68), side=axis==2,
                hem=(g.y<-.72) & (axis!=1), roof=(g.y>.72) & (axis!=1),
                u=np.abs(q[np.arange(cube.n), axis]-.5)*2, time=0., start=0, step=0,
                hit=9., clap=9., age=9., pitch=.5, star=3, birth=99., drift=0., turn=1)


def add(rgb, colour, a):
    i = np.flatnonzero(a > .012)
    rgb[i] += a[i, None].astype(np.float32)*colour


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(time=0., start=0, step=0, hit=9., clap=9., age=9., birth=99.,
                 drift=0., lead=Hero("lead", 355, 1200))
    h, g = v["lead"], v["g"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop or f.pad["split"].pressed:
        v.update(birth=0., time=0., start=e.beats, turn=-v["turn"])
    else:
        v["birth"] += b
        v["time"] += b
    t = v["time"]
    n = e.beats-v["start"]
    act = (s.scene+max(0,s.drops-1))%4
    flip = n//8%2
    fan = np.clip((10-v["birth"])/2, 0, 1)
    go = max(s.drive, fan)
    split = fan > .1 or (s.drops and s.storm>.54 and s.calm<4)
    opening = min(1., max(0., s.togo/9))
    v["hit"] = 0. if e.kick or s.drop else v["hit"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["age"]>.28):
        v.update(step=v["step"]+1, age=0., pitch=h.pitch)
        v["star"] = (7 if v["step"]%2 else 3) ^ (2 if h.pitch<.42 else 0)
    voice = max(.67*h.shine*h.level, np.exp(-v["age"]/.38))
    eye = SKY[(n//8*v["turn"] + s.drops + act)%4]
    twin = eye ^ (6, 2, 4, 6)[act]
    # The incoming light is delayed differently on every beam. In the build
    # the delays collapse and the last dashes accelerate towards the eye.
    v["drift"] += b*(.28+.26*go+.25*e.rumble)
    gap = min(1.,s.togo/24)*f.knob["delay"]
    if split:
        gap *= .12
    rear = np.where(v["front"], 1., np.where(v["side"], .68, .33)).astype(np.float32)
    # Keep just one pair of distant sources behind the twins.
    distant = (g.z<-.68) & ~v["side"]
    active = (~distant | ((g.y>0)==bool(flip))) * rear * (.36+.45*go+.24*fan)
    # Alternate the upper and lower paths through the sides, then swap
    # the horizontal pair for opposed diagonals after sixteen beats.
    upper = (g.y>0) ^ ((g.x>0) & bool(n//16%2))
    active *= ~v["side"] | (upper == bool(flip))
    if s.calm>5:
        active *= np.where(v["front"], 1., .3)
    for j, src in enumerate((eye, twin) if split else (eye,)):
        d = v["r"][src]
        travel = t*(1.25 if act in (1,3) else 1.) if split else -v["drift"]
        if j and (flip or act==3):
            travel *= -1
        lag = travel - d - gap*v["delay"] + j*.22
        spacing = 2. if split else 1.42
        lag -= spacing*np.floor(lag/spacing)
        core = .084+.035*go+.036*fan
        plume = .092+.074*e.rumble
        tail = np.clip(1-(lag-core)/plume, 0, 1)*(lag>=core)
        light = active*(1-.27*voice)
        add(rgb,c["lens"] if not j else c["solar"],tail*light*.79)
        add(rgb,c["solar"] if not j else c["lens"],(lag<core)*light)
        # A dark bite follows the bass into the heart of each image.
        hole = .04+.21*e.rumble+.18*f.pad["eclipse"].held
        ring = (d>hole) & (d<hole+.072+.046*go)
        add(rgb, c["lens"] if not j else c["solar"],ring*(.49+.33*go))
    # Kick draws the two floor rays into a collision. Clap fractures
    # the roof star, leaving pairs of bright pieces travelling apart.
    u, k, a = v["u"], v["hit"], v["clap"]
    if k<.92:
        off = u - (min(1.,k*1.65) if flip else max(0.,1-k*1.65))
        add(rgb,c["solar"],v["hem"]*(abs(off)<.23)*rear*go*min(1.,2.8*(.92-k)))
    if a<.86:
        add(rgb,c["lens"],v["roof"]*(abs(u-a*1.43)<.235)*go*min(1.,3*(.86-a)))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    add(rgb,c["star"],v["side"]*(abs(u-.52)<.10)*hat)
    # On the drop the eye itself splits, two massive pointed stars with
    # a fine detached ray overtaking each tip.
    if fan:
        for j, src in enumerate((eye,twin)):
            d = v["r"][src]
            width = .19 + .19*np.exp(-v["birth"]/2)+.07*e.thump
            add(rgb, c["solar"] if j else c["lens"], (d<width)*fan*.84)
            add(rgb,c["star"], (abs(d-width-.09)<.033)*fan*.69)
    rgb *= s.light*(.18+.82*opening)
    d = v["r"][v["star"]]
    reach = (.145+(.265+.21*v["pitch"])*voice)*f.knob["spikes"]
    ray = np.clip((reach-d)*38,0,1)*(.23+.98*voice)
    i = np.flatnonzero(ray>.01)
    rgb[i] = rgb[i]*.24+c["star"]*(ray[i]*s.hero_light)[:,None]
    rgb *= min(1.,.13+3.4*f.energy)
