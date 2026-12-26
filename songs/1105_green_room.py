"""The band are eight copies of one man in an apple suit. Each has crossed lapels,
a pair of swinging cuffs and his own step, a beat behind the previous dancer.
Pink syllables jump across the footlights and the singer takes the high rail.
The chorus gets all sixteen hands clapping together. In the call and response
seven turn to ice, then the last chorus pulls the band into a double kick line.
"""
import numpy as np
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Hey Ya! - Radio Mix / Club Mix", "artist": "Outkast", "bpm": 159.0, "seconds": 235}
SWATCHES = {"apple": "#65fb12", "satin": "#02af53", "scream": "#ff0066",
            "gloves": "#ffebb2", "ice": "#67dfff", "shoe": "#ff4b05"}


def setup(cube):
    a = Place(cube)
    p = cube.xyz / 1.3
    side = np.abs(p).argmin(1)
    d = 1 - np.abs(p).min(1)
    j = a.near
    # Separate the X on the face of a suit from the seams on its sleeves.
    chest = cube.diagonals & (np.abs(p[:, 2]) > .999)
    vest = cube.diagonals & ~chest & (np.abs(p[:, 0]) > .999)
    seam = a.corner & ~cube.diagonals & (p[:, 2] > .998)
    back = (j & 1) == 0
    trim = np.abs(p[:, 1]) - .885
    return dict(score=Score(), singer=Hero("voice", 420, 1110),
                who=j, rail=~a.corner, d=d, arm=side, chest=chest, vest=vest, seam=seam,
                trim=trim, x=p[:, 0], back=back, foot=p[:, 1]<0, front=p[:, 2]>.765,
                lag=np.array([6, 1, 4, 3, 5, 2, 7, 0]), step=0., kick=8., clap=8.,
                bass=0., solo=7, notes=[], freeze=0., join=0., second=False)


def ink(rgb, tone, power):
    for k in range(3):
        rgb[:, k] += tone[k] * power


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["singer"]
    s = st["score"].follow(f, h)
    e, dt = s.ear, f.dt / s.span
    if f.discontinuity:
        st.update(kick=8., clap=8., step=0., notes=[], freeze=0., bass=0., join=0., second=False)
    st["step"] = 0. if e.beat else min(1., st["step"] + dt)
    st["kick"] = 0. if e.kick else st["kick"] + dt
    st["clap"] = 0. if e.snap else st["clap"] + dt
    st["bass"] += (min(1., e.rumble) - st["bass"]) * (1-np.exp(-dt*6))
    if s.drop:
        st["second"] = s.drops > 1 or bool(f.track and f.track.phrase and
            any(q.kind == "bridge" and q.end <= f.track.phrase.time for q in f.track.phrases))
    second = st["second"]
    alive = min(1., f.energy*3.5)
    go = max(s.drive, .8*e.drive)
    big = max(0., min(1., (12-s.since)/3))
    join = max(big, min(1., max(0., (s.storm-.53)*2.5)))
    st["join"] += (join-st["join"])*(1-np.exp(-dt*5))
    lock = st["join"]
    beat = e.beats
    # A two-beat hiccup in the dance at the short bar of each 22-beat phrase.
    bar = (beat + 17) % 22
    turn = (beat//8 + s.scene + int(second)) % 4
    dancers = np.arange(8)
    lag = st["lag"] if turn < 2 else 7-st["lag"]
    rhythm = beat + st["step"] - lag*(1-lock)
    if bar in (12, 13):
        rhythm += st["step"]
    swing = (.5-.5*np.cos(rhythm*np.pi*(1 if turn % 2 else .5))).astype(np.float32)
    if second:
        swing[::2] = 1-swing[::2]
    j, d, axis = st["who"], st["d"], st["arm"]
    back, rail, floor = st["back"], st["rail"], st["foot"]
    front = st["front"]
    # Space in the call after the first chorus freezes all but the soloist.
    call = s.drops == 1 and s.since > 40 and (go < .56 or (e.rumble < .29 and h.on))
    st["freeze"] += (float(call) - st["freeze"])*(1-np.exp(-dt*(7 if call else .65)))
    cold = min(1., st["freeze"]*1.7)
    if h.note:
        st["solo"] = 3 if h.pitch < .45 else 7
        st["notes"] = [(0., h.pitch)] + st["notes"][:2]
    solo = j == st["solo"]
    entered = ((lag <= 2+beat//2) | (dancers%2==1) | (big>.1))
    cast = entered[j] & (~back | (go>.38) | (cold>.2))
    move = (1-cold*(~solo)) * cast
    reach = swing[j]
    emphasis = (.47+.32*go+.20*big)*(1-.19*h.shine)
    # Crossed lapels and a narrow moving belt on each little corner cube.
    ink(rgb, c["apple"], st["chest"]*move*(.52+.38*reach+.25*big))
    ink(rgb, c["satin"], st["vest"]*move*(.52*big))
    seam = st["seam"] & (np.abs(st["trim"]-.19*(reach-.5)) < .035+.033*st["bass"])
    ink(rgb, c["apple"], seam*move*emphasis)
    ink(rgb, c["ice"], cold*(~solo)*(st["chest"] | st["vest"] | (rail & (d < .32)))*.69)
    # Bass opens and shuts the sleeves. The back row steps sideways.
    upright = axis == 1
    elbow = np.where(upright, reach, 1-reach)
    sleeves = rail & (front | ((axis==2) & (lock>.4)) | (back & (axis == turn%2) & (j%4 == turn//2*2)))
    length = .255+.14*elbow + .17*st["bass"] + .08*big
    ink(rgb, c["apple"], sleeves*(d<length)*move*emphasis*(.52+.48*go))
    # On a clap the hands meet in the middle of each beam and spring apart.
    clap = max(0., 1-st["clap"]*1.38)**2
    hands = (.41+.36*elbow)*(1-clap)+clap
    cuffs = sleeves & (np.abs(d-hands)<.055+.043*clap+.027*big)
    ink(rgb, c["gloves"], cuffs*move*(.34+.20*go+.32*clap+.08*big))
    # Kick out from the floor on three axes. In the encore kick down too.
    k = st["kick"]
    if k < 1:
        toe = .20+.72*(1-(1-k)**3)
        shoes = rail & (floor | second) & (front | (axis==2)) & (np.abs(d-toe)<.135+.055*go)
        ink(rgb, c["shoe"], shoes*move*go*(1-k**2))
        ink(rgb, c["scream"], st["seam"]*(floor | second)*move*go*(1-k)**2*.56)
    if big:
        # A fan of pink silk across the seams, switching diagonal on the repeat.
        sash = ((j//4 == (j//2)%2) ^ second ^ bool(int(s.since/2)%2))
        ink(rgb, c["scream"], st["seam"]*sash*big*.75)
    pinch = .32+.68*min(1., max(0., s.togo/8))
    rgb *= s.light*pinch*alive
    # Microphone and floor response. Pitch chooses the spot, sustained vowels open it.
    mic = front & rail & (axis==0)
    ink(rgb, c["gloves"], st["chest"]*solo*(.48+.69*h.level)*s.hero_light*alive)
    notes = []
    for n, (age, pitch) in enumerate(st["notes"]):
        age += 0. if n==0 and h.on else dt
        if age>1.65:
            continue
        notes.append((age, pitch))
        x = np.clip(1.75*(pitch-.4), -.67, .67)
        gap = np.abs(st["x"] - np.where(floor, -x, x))
        w = (.16+.16*h.level+.10*big) * (1+.38*age)
        spot = mic & (gap<w)
        voice = np.exp(-2.35*age)*s.hero_light*alive*pinch*(1 if n==0 else .6)
        ink(rgb, c["scream"], spot*voice*1.25)
        ink(rgb, c["gloves"], spot*voice*(gap<w*.36)*(~floor))
    st["notes"] = notes
