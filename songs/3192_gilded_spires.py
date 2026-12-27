"""St Basil's. A pair of striped enamel domes grows above a red brick arcade.
The lead picks out a golden spire and tugs a curl out of its cap. In the break
the two caps breathe separately, then wind tight together. At the drop the
enamel unspools down the towers. Later the domes drill upwards from the floor
and finally the two front towers spin against each other like screws."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Moscow", "artist": "The Prototypes", "bpm": 174.0, "seconds": 211}
SWATCHES = {"brick": "#dc1207", "jade": "#00e6a0", "china": "#abffeb",
            "gold": "#ffab06", "star": "#fff7a7"}
KNOBS = {"flutes": Knob(1., .55, 1.8), "winding": Knob(1., .2, 2.)}
PADS = {"uncoil": Pad("fire", "jade"), "invert": Pad("toggle", "gold")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Three strips around the shaft see successive sides of the spiral.
    az = np.arctan2(abs(z)-.92, abs(x)-.92)/6.283
    high = np.hypot(1-y, np.hypot(1-abs(x), 1-abs(z)))
    low = np.hypot(1+y, np.hypot(1-abs(x), 1-abs(z)))
    return dict(score=Score(), hero=Hero("lead", 324, 960), x=x, y=y, z=z,
                post=np.flatnonzero(cube.posts), foot=np.flatnonzero(cube.rails & (y<0)),
                roof=np.flatnonzero(cube.rails & (y>0)), az=az, d=(high, low),
                front=np.where(z>.55, 1., .46).astype('f'),
                rail=np.where(abs(x)<abs(z), x, z), lace=cube.diagonals,
                clock=0., wound=0., age=99., kick=9., snap=9., turn=0.,
                note=9., pitch=.5, side=1, first=0, knock=1, act=0)


def put(rgb, ink, value, i=None):
    j = np.flatnonzero(value>.015)
    rgb[j if i is None else i[j]] += ink * value[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead", 324, 960), age=99., kick=9., snap=9., note=9.,
                 first=0, act=0, clock=0., wound=0., turn=0.)
    h = v["hero"]
    s = v["score"].follow(f, h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v["first"] = e.beats
        v["act"] = s.drops
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["act"] = sum(p.kind=="chorus" and (not j or phrases[j-1].kind!="chorus")
                           for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0)+.08) or s.drops
    n = e.beats-v["first"]
    if s.drop or f.pad["uncoil"].pressed:
        v.update(age=0., turn=0.)
    else:
        v["age"] += b
    age = v["age"]
    burst = min(1., max(0., (11-age)/3))
    drive = max(s.drive, burst)
    v["clock"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["knock"] *= -1
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.28):
        v.update(note=0., pitch=h.pitch, side=-v["side"])
        v["wound"] += .29
    step = v["wound"]*(1-np.exp(-b/.13))
    v["wound"] -= step
    v["turn"] += (step + b*(.08+.48*drive+.65*e.rumble+.52*burst))*f.knob["winding"]
    speed = v["turn"]
    x, y, z, front = v["x"], v["y"], v["z"], v["front"]
    # Keep a dark gap behind each tower. Only the upper half of the
    # distant arcade answers, and only on the release.
    front = np.where(z>.68, 1., .46*((z<-.68)&(y>0)&(burst>0))).astype('f')
    swap = bool(v["act"]==2) ^ f.pad["invert"].active
    opposed = v["act"]>=3 or (s.drops and n//16%2==1)
    inverted = ((x<0) if opposed else np.zeros_like(x, bool)) ^ swap
    d = np.where(inverted, v["d"][1], v["d"][0])
    reach = np.clip(1-s.togo/12, 0, 1)
    note = max(np.exp(-v["note"]/.42), .72*h.level)
    spin = np.where(x>0,1,-1).astype('f') * (1-2*(n//8%2))
    # Caps. The painted ribs splay across all three arms of a corner.
    # With no drums, the two front domes rock on their own springs.
    radius = (.48+.095*drive+.15*burst+.09*np.sin(v["clock"]*.64+2*x))*(1-.38*reach)
    shell = np.clip((radius-d)*32,0,1)
    phase = d*(3.2+1.6*reach)*f.knob["flutes"] + spin*speed + .19*v["lace"]
    band = np.cos(6.283*phase)
    base = front*(.52+.36*drive+.28*burst)*np.where(z>0,1.,drive)
    put(rgb,c["jade"],shell*base*(band>.08))
    put(rgb,c["china"],shell*base*(band>.86)*.65)
    put(rgb,c["gold"],(abs(d-radius+.035)<.044)*base)
    # The kick lays red brickwork up the shafts. The bass opens the
    # arches between courses, leaving black windows in the masonry.
    i = v["post"]
    u = (1+np.where(inverted[i],-y[i],y[i]))*.5
    k = v["kick"]
    rise = 1.55*k
    blow = np.clip(1-abs(u-rise)/.33,0,1)
    course = u*(5+s.scene%3)+.28*v["az"][i]+.5*(n//8%2)
    brick = abs(course-np.rint(course)) < .09+.13*e.rumble
    core = drive*front[i]*(1-shell[i])
    put(rgb,c["brick"],core*(brick*(.53+.47*e.rumble)+blow*.95),i)
    # Each release strips the paint off the dome in one continuous
    # screw. Its hem falls, bounces on the base, then follows the sub.
    end = .38+.47*e.rumble
    if age<8:
        end = min(1., .22+age*.57) if age<2 else .87+.13*np.cos((age-2)*np.pi)
    if s.drops or burst:
        ribbon = (1-u)*(2.2+s.scene%2)*f.knob["flutes"]-speed+.63*v["az"][i]*spin[i]
        curl = np.cos(6.283*ribbon)
        wet = core*(1-u<end)*(.85+.35*burst)
        put(rgb,c["jade"],wet*(curl>.05),i)
        put(rgb,c["china"],wet*(curl>.86),i)
        put(rgb,c["gold"],core*(abs(1-u-end)<.052),i)
    # Red Square below, split by the bass. The snare knocks two gilt
    # fragments off the cornice which fly apart across the top.
    i = v["foot"]
    a = v["rail"][i]
    arch = abs(abs(a)-(.12+.51*e.rumble))
    put(rgb,c["brick"],(arch<.145+.10*e.thump)*np.where(z[i]>.68,1.,.38*(abs(z[i])<.68))*drive*(.64+.56*e.thump),i)
    put(rgb,c["gold"],(abs(abs(a)-.96*min(1.,k*1.65))<.16)*front[i]*drive*max(0,1-k),i)
    i = v["roof"]
    a = v["rail"][i]*v["knock"]
    snap = v["snap"]
    cut = abs(a+.76-2.4*snap) if n//8%2 else abs(abs(a)-1.31*snap)
    put(rgb,c["gold"],(cut<.25)*front[i]*max(0,1-snap)*(.44+.82*drive),i)
    put(rgb,c["china"],(np.cos(a*24+speed)> .71)*e.air*drive*front[i]*max(0.,1-abs(f.audio.beat-.5)*4),i)
    if burst:
        # The two side vaults open with the domes.
        j = i[abs(z[i])<.68]
        put(rgb,c["jade"],burst*(np.cos(8*z[j]-speed*3)>.25),j)
    rgb *= s.light*(1-.72*reach)*(1-.18*note)*(1+.46*burst)
    # The lead is a gilded finial and its moving collar. The shaft
    # jumps across the front on every attack, even on a repeated pitch.
    chosen = (x*v["side"]>0) & (z>.55)
    tip = .18+.24*v["pitch"]+.21*note
    gleam = chosen*s.hero_light*(.44+.86*note)
    put(rgb,c["gold"],gleam*(d<tip))
    put(rgb,c["star"],gleam*((abs(d-tip)<.057) | ((d<.24)&v["lace"])))
    rgb *= min(1.,.12+3*f.energy)
