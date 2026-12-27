"""A gold guitarist struts across the footlights. Each heel strike sends a violet
footprint back towards his enormous shadow. Its bell bottoms swell with the bass
and its collar flips up on the clap. In the break only the high collar and the
little gold strut remain. The shadow steps out over his head at the first drop
and steals his solo. On the return it turns cartwheels round the proscenium."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Bigger Than Prince - Hot Since 82 Remix", "artist": "Green Velvet, Hot Since 82", "bpm": 122.0, "seconds": 395}
SWATCHES = {"coat": "#7000ff", "velvet": "#4100bc", "silk": "#bf53ff",
            "gold": "#ffad06", "pick": "#fff4ad"}
KNOBS = {"stride": Knob(1, .35, 1.6), "flares": Knob(1, .45, 1.5)}
PADS = {"solo": Pad("hold", "gold"), "twirl": Pad("fire", "silk")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Signed distance in half edges from the centre of the lintel.
    scale = np.maximum(abs(x), abs(y))
    u, v = x / scale, y / scale
    arc = np.where(v >= abs(u), u, np.where(v <= -abs(u), np.sign(u)*(4-abs(u)), np.sign(u)*(2-v)))
    frames = []
    for side in (1, -1):
        i = np.flatnonzero(z*side > .78)
        frames.append((i, arc[i]))
    rail = np.flatnonzero((abs(z) <= .78) & cube.rails)
    line = np.flatnonzero((y < -.78) & (z > .78))
    return dict(score=Score(), lead=Hero("voice", 295, 990), frames=frames, line=line,
                x=x[line], outside=(z[line] > .91), rail=rail, left=x[rail]<0,
                roof=y[rail]>0, depth=(1-z[rail])*.5, tick=0., step=0., pose=0.,
                kick=8., slap=8., chord=9., pitch=.5, note=0, spin=9., start=0, low=0.)


def paint(rgb, i, colour, a):
    j = np.flatnonzero(a > .008)
    rgb[i[j]] += a[j, None]*colour


def render(f, rgb):
    w, c = f.state, f.colour
    if f.discontinuity:
        w.update(kick=8., slap=8., chord=9., spin=9., start=0, note=0, low=0.,
                 lead=Hero("voice", 295, 990), pose=0., step=0., tick=0.)
    h = w["lead"]
    s = w["score"].follow(f, h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        w["start"] = e.beats
    n = e.beats-w["start"]
    act = (s.scene+s.drops) % 4
    solo = f.pad["solo"].held or (s.drops and s.storm > .63)
    big = max(0., min(1., (12-s.since)/3))
    drive = max(s.drive, big)
    w["tick"] += dt
    w["spin"] = 0. if f.pad["twirl"].pressed else w["spin"]+dt
    w["kick"] = 0. if e.kick or s.drop else w["kick"]+dt
    w["slap"] = 0. if e.snap else w["slap"]+dt
    w["chord"] += dt
    if h.note or (h.on and abs(w["pitch"]-h.pitch)>.21 and w["chord"]>.29):
        w.update(chord=0., pitch=h.pitch, note=w["note"]+1)
    if e.beat or (e.kick and s.drive<.35):
        w["step"] += (.125 if act != 2 else .25)*f.knob["stride"]
    w["pose"] += (w["step"]-w["pose"])*(1-np.exp(-dt/.19))
    w["low"] += (e.rumble-w["low"])*(1-np.exp(-dt/.105))
    low = min(1., w["low"])
    t, k, a = w["tick"], w["kick"], w["slap"]
    sway = np.sin(np.pi*w["pose"]+.24*np.sin(.87*t))
    foot = -1 if n%2 else 1
    flick = np.exp(-a/.42)
    hit = np.exp(-k/.38)
    voice = max(np.exp(-w["chord"]/.36), .72*h.level)
    climb = min(1., max(0., s.togo/8))
    level = (.2+.8*climb)*s.light
    # A heel hits the floor and its print stretches away, switching feet.
    i, d, top = w["rail"], w["depth"], w["roof"]
    if s.since<2:
        d = 1-d
    stamp = np.clip(1.65-abs(d-(.09+k*1.24))*4.8, 0, 1)
    sole = np.where(w["left"] == (foot<0), 1., .36)
    paint(rgb, i, c["coat"], (~top)*stamp*sole*(.22+.78*drive))
    hat = min(1., 3*e.air)*max(0., 1-abs(f.audio.beat-.52)*4.2)
    pleats = np.cos(19*d + (n//8%2)*np.pi) > .15
    paint(rgb, i, c["silk"], top*pleats*hat*(.32+.6*drive))
    if big:
        stride = np.clip(1.6-abs(d-.19-.62*(s.since%2)/2)*4, 0, 1)
        paint(rgb, i, c["silk"], stride*big*(.5+.35*top))

    # The two halves of a cutaway jacket, with the lapels turned up.
    # Before the solo he and his shadow lean together, then play against each other.
    turn = 8*min(w["spin"]/4, 1.)
    if solo and s.drops >= 2:
        turn += 2*(int(s.since//2)+min(1., (s.since%2)*1.6)**2)
    elif solo:
        turn += .78*np.sin(np.pi*s.since/2)
    elif act == 3:
        turn += .46*np.sin(.77*t)
    for rear, (i, arc) in enumerate(w["frames"]):
        lean = .56*sway if not solo else -.55*np.sin(1.5*t)
        q = arc-(turn if not rear else 0.)-lean
        q = q-8*np.rint(q/8)
        u = abs(q)
        hand = np.sign(q)*foot
        power = (.54+.34*drive+.22*big) if not rear else (.12+.37*drive)*(1-.68*bool(solo))
        if rear and (s.calm>3 or solo or n//8%2):
            continue
        collar = .86+.42*flick+.13*np.sin(t*.81)
        tip = abs(u-collar)
        lapel = (tip < .26+.15*flick+.06*big)
        paint(rgb, i, c["coat"], lapel*power)
        paint(rgb, i, c["silk"], (tip<.105)*power*(.42+.54*flick))
        # Wide trousers sit on alternating platform heels. The hip stays black.
        height = 2.62+.32*hand*hit+.16*np.sin(t*.9)
        width = (.18+.30*low+.09*big)*f.knob["flares"]
        if act == 1 and n//8%2:
            height -= .48*hand
        flare = abs(u-height)<width
        paint(rgb, i, c["velvet"] if rear else c["coat"], flare*power*(.19+.81*drive))
        heel = abs(u-height-.17)<.14+.14*hit
        paint(rgb, i, c["silk"], heel*power*(.26+.74*drive)*(.4+.6*hit))
        if solo or (n//16%2 and drive>.45):
            # The guitar neck points at a different fret with every syllable.
            fret = (.46+1.62*w["pitch"])*(1 if w["note"]%2 else -1)
            gap = q-fret
            if solo and not rear:
                # Cut a black sound hole and leave a broad amber guitar body.
                rgb[i[abs(gap)<.83]] *= .08
                paint(rgb, i, c["gold"], ((abs(gap)<.38) & (abs(gap)>.15))*(.81+.24*voice))
            neck = (abs(gap)<.61+.15*big) & (np.cos(gap*17) > -.35)
            paint(rgb, i, c["gold"], neck*power*(.58+.52*voice))
            paint(rgb, i, c["pick"], (abs(gap)<.13+.13*voice)*power*voice)
        else:
            paint(rgb, i, c["silk"], (abs(u-1.68)<.16+.26*voice)*power*(.4+.54*voice))
    rgb *= level
    # The little player stays in scale, even while the shadow cartwheels.
    i = w["line"]
    x = w["x"]-.55*sway
    rgb[i[abs(x)<.33]] *= .10
    body = abs(x)<.115+.045*hit
    neck = (abs(x-.21*foot)<.13) & w["outside"]
    paint(rgb, i, c["gold"], (body | neck)*(.82+.18*voice)*s.hero_light)
    paint(rgb, i, c["pick"], (abs(x-.21*foot)<.075+.08*voice)*(.44+.63*voice)*s.hero_light)
    rgb *= min(1., .17+3*f.energy)
