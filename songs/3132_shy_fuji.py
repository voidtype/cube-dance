"""Shy Fuji. The two indigo climbs run from the front feet up and in to a summit
lost in a scarf of oyster cloud. IYAMAH tugs a pink lip out of it, one side at
a time. The kick sends a ridge uphill, the snare tears the cloud in two and the
sub pushes its reflection into the lake. On the chorus the scarf slips to the
foot of the mountain for thirty beats. A white cap blushes down both slopes.
The bridge turns the lake upside down and sends the blush back uphill."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Too Shy", "artist": "Pola & Bryson/IYAMAH", "bpm": 174.02, "seconds": 206}
SWATCHES = {"indigo": "#4625e8", "ridge": "#7285ff", "oyster": "#9d9fc4",
            "shell": "#ff7498", "snow": "#fff5ef", "blush": "#fc082e"}
KNOBS = {"wind": Knob(1, .15, 2), "snowline": Knob(1, .5, 1.7)}
PADS = {"unveil": Pad("fire", "snow"), "sunrise": Pad("hold", "blush")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz.astype(np.float32) / 1.3).T
    # Distance downhill from the top centre. Carry on round the foot to
    # draw the reflection, and let each depth rail recede into the mist.
    d = abs(x) + 1-y
    side = np.sign(x)
    near = (z > .78)
    return dict(score=Score(), hero=Hero("voice", 285, 840), x=x, y=y, z=z,
                side=side, d=d, near=near, depth=np.where(near, 1., .255).astype('f'),
                cloud=(g.lane*.16 + g.grain*.04).astype('f'), grain=g.grain,
                lake=cube.rails & (y<0), slope=(~cube.rails | (y>0)) & (abs(z)>.78),
                mist=cube.rails & (abs(x)>.8), age=100., wind=0., note=9., kick=9.,
                snap=9., face=1, pitch=.5, bass=0., clock=0., last="")


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,840), note=9., kick=9., snap=9., age=100., bass=0., last="")
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    phrase = f.track.phrase.name if f.track and f.track.phrase else ""
    if s.drop or f.pad["unveil"].pressed or (phrase == "Bridge" and v["last"] != phrase):
        v["age"] = 0.
    v["last"] = phrase
    v["age"] += b
    a = v["age"]
    reverse = phrase == "Bridge" or s.drops >= 2
    clear = min(1., max(0., (32-a)/4))
    hard = phrase in ("Verse 3","Bridge")
    drive = max(s.drive, clear, .9 if hard else 0.)
    if phrase in ("Intro","Verse 4","Outro"):
        drive *= .32
    v["clock"] += b
    v["wind"] += b*f.knob["wind"]*(.17+.26*drive)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.24))
    v["note"] += b
    if h.note:
        v.update(face=-v["face"], note=0., pitch=h.pitch)
    t, w, k, snap, low = v["clock"], v["wind"], v["kick"], v["snap"], v["bass"]
    act = s.scene%4
    x,y,z,d,side = (v[i] for i in ("x","y","z","d","side"))
    power = v["depth"]*(.57+.27*drive+.27*clear)
    accent = max(h.level, np.exp(-v["note"]/.57))
    call = (side==v["face"])
    slip = np.sin(w)*side
    slope = v["slope"]
    def put(name, amount):
        idx = np.flatnonzero(amount>.012)
        lit = amount[idx].astype(np.float32)
        for j,tone in enumerate(c[name]):
            rgb[idx,j] += tone*lit

    # A moving zone of twilight between two jagged contour lines.
    crest = 1.23 + .48*np.sin(w*.58 + side) + .55*(1-drive)
    contours = d-crest + .12*np.sin(5*y+z*3+w)
    ledge = abs(contours) < (.24+.18*drive+.11*low)
    put("indigo", slope*ledge*power*(.62+.38*low))
    put("ridge", slope*(abs(contours-.14)<.06)*power*.56)
    if k<1.6:
        climb = 3.15-2.45*k
        if act==1:
            climb += side*.38
        elif act==3:
            climb = 1.5+side*(climb-1.5)
        gap = d-climb
        put("ridge", slope*(gap>-.19)*(gap<.52)*np.clip(1-gap,0,1)*drive*power)
    # The lower rails are the lake. Low end sets the spread of the reflection.
    ripple = np.sin(11*x-4*w+5*z+np.sin(9*z+w))
    reach = .22+.55*low+.13*drive
    lake = v["lake"]*(z>0)*(abs(x+.24*np.sin(w))<reach)
    put("blush" if clear else "indigo", lake*(ripple>-.42)*power*(.27+.85*low))
    put("shell" if clear else "ridge", lake*(ripple>.76)*power*(.26+.61*e.thump))
    put("indigo", v["mist"]*(y<0)*(abs(z-.36*np.sin(w))<reach*.68)*drive*(.33+.51*low))
    # A snare rips two ragged streamers away from the peak.
    if snap<1.45:
        stream = abs(d-(.21+snap*2.3+.28*slip)-v["cloud"])
        put("shell", slope*(stream<.25)*(v["near"] | (act==2))*power*drive*(1-.54*snap))
        put("oyster", v["mist"]*(y>0)*(abs(1-z-1.8*snap)<.39)*drive*.71)

    # Leave the snow behind as the cloud falls. On the return, red climbs
    # from the shore and the lake holds a second cap.
    if clear or f.pad["sunrise"].held:
        snow = (.255+.12*accent)*f.knob["snowline"]
        line = 3.25*min(1.,a/7) if not reverse else 3.25*(1-min(1.,a/8))
        band = (d>line) if reverse else (d<line)
        if a>8:
            band = abs(d-1.49-.79*np.sin(w+side*.6)) < .53+.25*low
        if f.pad["sunrise"].held:
            band = d<2.45
        put("blush", slope*band*(d>snow)*(d<2.83)*(v["near"] | (v["grain"]>.55))*power)
        put("snow", slope*(d<snow)*power*clear)
        if reverse:
            put("snow", v["lake"]*(abs(x)<snow)*(z>0)*clear*.82)
    build = max(.12,min(1.,s.togo/8))
    rgb *= s.light*build*(1-.20*h.shine)
    # The loose scarf. One scalloped edge responds to every syllable.
    fall = clear*min(1.,(a/2.25)**2)
    edge = .48+.32*slip+.39*call*accent+.30*v["pitch"]
    edge = edge*(1-fall) + (2.64+.26*slip)*fall
    gap = d-edge-v["cloud"]-.09*np.sin(8*x+6*y+w)
    bank = (gap<.14)*(gap>-.47-.18*drive)
    softness = np.clip(.9-abs(gap+.14),0,1)*(.46+.54*v["grain"])
    veil = slope*v["near"]*power*s.hero_light*(.46+.54*build)
    put("oyster", bank*softness*veil*(1-.65*call*accent))
    put("shell", (abs(gap)<.11+.11*accent)*veil*(.22+call*accent))
    put("snow", (abs(gap)<.044)*veil*call*accent)
    rgb *= min(1.,.18+3.8*f.energy)
