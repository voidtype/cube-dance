"""Red dress in the blue hour. The two heels take turns and the pleats
swing after them. A gold thread lifts out of the skirt with the voice.
The last stitch breaks, sending the satin flying up to the moon in long
strips. On the second drop the reflection dances from the ceiling down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Summertime Sadness (Lana Del Rey Vs. Cedric Gervais) - Cedric Gervais Remix / Radio Edit",
        "artist": "Lana Del Rey/Cedric Gervais", "bpm": 126.0, "seconds": 414}
SWATCHES = {"satin": "#ff0738", "fold": "#a00039", "moon": "#374bff",
            "thread": "#ffae42", "silk": "#fff0bf"}
KNOBS = {"sway": Knob(1, .1, 1.6), "train": Knob(1, .45, 1.6)}
PADS = {"rip": Pad("fire", "satin"), "reflection": Pad("toggle", "moon")}


def setup(cube):
    x, y, z = (cube.xyz / 1.22).astype(np.float32).T
    # Each half of the hem runs from centre floor up a leg to centre roof.
    sides = np.abs(x) > np.abs(z)
    d = np.where(sides, z, x)
    u = np.where(cube.posts, 2+y, np.where(y>0, 4-abs(d), abs(d)))
    front = z > .77
    return dict(score=Score(), voice=Hero("voice", 320, 980), u=u, x=x, y=y, z=z,
                front=front, depth=np.where(front, 1., .38).astype('f'),
                lace=cube.diagonals, post=cube.posts,
                fold=np.where(sides, 1-z, 0).astype('f'), sign=np.sign(x),
                t=0., wind=0., heel=9., foot=1, clap=9., rip=99., tug=9.,
                pitch=.4, notes=0, verse=0, bass=0., lift=.6, start=0)


def paint(rgb, colour, value):
    i = np.flatnonzero(value > .008)
    for j in range(3):
        rgb[i,j] += value[i] * colour[j]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",320,980), t=0., wind=0., heel=9., clap=9.,
                 rip=99., tug=9., lift=.6, bass=0., start=0, verse=0, notes=0)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["rip"] += dt
    if s.drop:
        v["verse"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["verse"] = max(s.drops, sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                                     for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
    if s.drop or f.pad["rip"].pressed:
        v.update(rip=0., wind=0., start=e.beats)
    t, r = v["t"], v["rip"]
    count = e.beats-v["start"]
    act, cross, reply = s.scene%4, count//16%2, count//8%2
    opening = min(1.,max(0.,10-r))
    wild = max(opening, s.storm if s.drops else 0.)
    drive = max(s.drive, opening)
    v["heel"] += dt
    v["clap"] += dt
    v["tug"] += dt
    if e.kick or s.drop:
        v["heel"], v["foot"] = 0., -v["foot"]
    if e.snap:
        v["clap"] = 0.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["tug"]>.32):
        v.update(tug=0., pitch=h.pitch, notes=v["notes"]+1)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.16))
    bass = v["bass"]
    v["wind"] += dt*(.22+.35*drive+.32*wild+.34*bass)
    kick, snap = v["heel"], v["clap"]
    u, d, side = v["u"], v["depth"], v["sign"]
    flip = (v["verse"]%2==0 and v["verse"]>0 and wild>.53) ^ f.pad["reflection"].active
    if flip:
        u = 4-u
    # The satin is cut on a bias. The bass lifts one side and lowers the other.
    sway = f.knob["sway"]*(.26+.31*bass)*np.sin(t*np.pi/(2 if drive>.5 else 6))
    hem = u - side*sway - .19*v["fold"]
    turn = v["wind"]
    pull = np.exp(-v["tug"]/.45)
    voice = max(h.level, pull)
    v["lift"] += (.52+1.64*v["pitch"]+.26*pull-v["lift"])*(1-np.exp(-dt/.13))
    loose = wild>.6
    if not loose:
        # Dark gaps separate the front pleats. A second layer lags behind.
        length = (1.31+.56*bass+.26*h.shine)*f.knob["train"]
        silk = (hem < length) & (hem>-.23)
        pleat = np.sin((9+3*cross)*hem-3*turn+side*(1.3 if reply else 0))
        paint(rgb,c["satin"],silk*(pleat>.04)*d*(.49+.38*drive))
        paint(rgb,c["fold"],silk*(pleat<-.89)*d*.62*drive*(side==v["foot"]))
        strap = (u>2.73+.16*side*np.sin(t)) & (u<3.15+.21*h.level)
        paint(rgb,c["satin"],strap*v["front"]*(.21+.42*drive))
    else:
        # Torn lengths of cloth turn the corners. The second pair fold back
        # halfway up, then the two halves are drawn through one another.
        path = u+.36*v["fold"]
        if act==1:
            path = abs(path-2)
        elif act==2:
            path = path*side
        elif act==3:
            path = path + .47*np.sin(3*u-turn)
        phase = (path - turn*(1-side*.14 if not cross else side) + side*.36*reply)
        wave = np.cos(phase*(3.35 if not reply else 4.55))
        width = (.42+.19*bass+.12*opening)*f.knob["train"]
        body = wave>1-width
        paint(rgb,c["satin"],body*d*(.56+.38*wave+.20*opening))
        paint(rgb,c["moon"],(wave<-.90)*d*(.54+.26*opening))
        if r<3:
            tear = abs(u-1.48*r)
            paint(rgb,c["thread"],(tear<.22)*(.43+.56*d))
    # Stamping heel throws a fan along the floor and up the front leg.
    if kick<1.05:
        foot = (side==v["foot"]) | (wild>.65) | (reply==1)
        mark = abs(u-(.86+1.34*kick-.53*kick*kick))
        paint(rgb,c["satin"],(mark<.30)*foot*(1-kick*.86)*(.32+.76*drive))
        paint(rgb,c["thread"],(mark<.13)*foot*d*(1-kick*.9))
    # Clap flicks the two shoulder straps out from the moon.
    if snap<1:
        flick = abs(4-u-1.53*snap)
        paint(rgb,c["moon"],(flick<.25)*(.22+.78*drive)*(1-snap)*(.4+.75*d))
    moon = abs(4-u-(.36+.31*np.sin(.37*t))*np.maximum(0,side*np.cos(.4*t)))
    paint(rgb,c["moon"],(moon<.20+.10*h.shine)*v["front"]*(.47+.47*e.air))
    paint(rgb,c["thread"],v["lace"]*(u>2.7)*(side==v["foot"])*e.air*(.25+.53*drive))
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.17*voice)
    # One tug per syllable, then a glint that hangs on the sustained vowel.
    needle = v["lift"] + .14*side*np.sin(t) + .33*side*(-1 if v["notes"]%2 else 1)
    if loose:
        needle = .35+3.26*v["pitch"]+.32*side*np.cos(v["tug"]*4)
    gap = abs(u-needle)
    gold = np.clip((.22+.11*voice-gap)*14,0,1)*v["front"]
    paint(rgb,c["thread"],gold*(.55+.48*voice)*s.hero_light)
    paint(rgb,c["silk"],(gap<.09+.085*pull)*v["front"]*voice*s.hero_light)
    # Only the near half of the train catches the light. In flight the
    # ribbon trails over one shoulder, with an echo on the far leg.
    edge = (v["z"]>-.08) & (side==v["foot"]) & (u<1.1 if not loose else u>0)
    echo = v["post"] & (side!=v["foot"]) & (drive>.58)
    rgb *= (v["front"] | edge | echo)[:,None]
    # Keep overlapping silk and metallic thread below a white flare.
    np.minimum(rgb, 1., out=rgb)
    rgb *= (.73+.09*opening)*min(1.,.19+3*f.energy)
