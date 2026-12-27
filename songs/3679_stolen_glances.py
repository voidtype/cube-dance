"""Body Language. Two sidelong glances in a club, one persimmon and one pool blue.
A pluck moves one black pupil with a pin of reflected light. The other looks away.
Feet stamp, shoulders shrug, a blush beats under the eyes. In the break only
the glances remain. The drop catches them looking at each other over the top
rail and sends their colours rushing back through the club. The second time
they meet along the floor too and the reflections trade partners."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Body Language", "artist": "M.A.N.D.Y., Booka Shade", "bpm": 130.72, "seconds": 315}
SWATCHES = {"pool": "#00cdfc", "blush": "#ff4c12", "glint": "#fff1cf"}
KNOBS = {"glance": Knob(1, .3, 1.45), "blush": Knob(1, .1, 1.65)}
PADS = {"caught": Pad("fire", "glint"), "switch": Pad("toggle", "pool")}


def setup(cube):
    x, y, z = (cube.xyz / 1.3).astype(np.float32).T
    # Unfold each dancer at the shoulders and ankles. The halves touch at +/-2.
    rail = cube.rails & (np.abs(x) > np.abs(z))
    u = y + np.sign(y)*(1-np.abs(x))
    u[cube.posts] = y[cube.posts]
    face = np.flatnonzero(~rail)
    side = np.flatnonzero(rail)
    return dict(score=Score(), hero=Hero("lead", 315, 720), face=face, side=side,
                rim=(np.abs(z[face])>.96) & ~cube.corners[face], u=u[face], back=z[face]<0, who=(x[face]>0).astype(int), high=y[side]>0,
                right=x[side]>0, depth=(1-z[side])*.5, diag=cube.diagonals[face],
                pos=np.array([-.33, .4]), target=np.array([-.33, .4]), spark=np.zeros(2),
                kick=9., shrug=9., caught=99., last=9., pitch=.5, turn=0, beat=0,
                clock=0., low=0., pair=False, partner=0)


def paint(rgb, i, on, tone):
    j = np.flatnonzero(on > .012)
    rgb[i[j]] += tone*on[j, None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",315,720), kick=9., shrug=9., caught=99., last=9.,
                 beat=0, pair=False, low=0.)
        v["spark"][:] = 0
        v["pos"][:] = v["target"][:] = [-.33, .4]
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, db = s.ear, f.dt/s.span
    if s.drop or f.pad["caught"].pressed:
        v.update(caught=0., beat=e.beats, partner=0)
        if s.drop:
            v["pair"] = s.drops%2 == 0
            if f.track and f.track.phrase:
                v["pair"] = any(p.kind=="chorus" and p.time < f.track.phrase.time
                                for p in f.track.phrases)
    else:
        v["caught"] += db
    age = v["caught"]
    burst = min(1., max(0., (10-age)*.5))
    go = max(burst, s.drive)
    n = e.beats-v["beat"]
    swap = (n//8)%2
    opposite = (n//16)%2
    pose = (s.scene+int(v["pair"]))%4
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+db
    v["shrug"] = 0. if e.snap else v["shrug"]+db
    v["clock"] += db
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-db/.16))
    low, k, a = v["low"], v["kick"], v["shrug"]
    v["last"] += db
    v["spark"] *= np.exp(-db/.47)
    # The two dancers take turns. Pitch sets the height, repeated pitches
    # answer from the opposite end of the other dancer.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["last"]>.21):
        j = v["turn"]%2
        aim = (.2+1.08*h.pitch)*(-1 if (v["turn"]//2+swap)%2 else 1)
        if pose==1:
            aim = 1.9*h.pitch-.92
        elif pose==2:
            aim = np.copysign(1.36-.56*h.pitch,aim)
        v["target"][j] = aim
        if opposite or pose==3:
            v["target"][1-j] = aim*(-1 if opposite else 1)
        v["spark"][j] = 1.
        v.update(turn=v["turn"]+1, last=0., pitch=h.pitch)
    v["pos"] += (v["target"]-v["pos"])*(1-np.exp(-db/(.075 if go>.4 else .23)))
    if e.snap:
        v["partner"] ^= 1
    build = np.clip(1-s.togo/12,0,1)
    fade = s.light*(1-.78*build)
    duo = (c["pool"],c["blush"])
    if bool(f.pad["switch"].active) ^ (v["pair"] and age>4):
        duo = duo[::-1]

    # Stamping feet and a sharp shrug travel from the two bends in each silhouette.
    i, u, w, back = v["face"], v["u"], v["who"], v["back"]
    depth = np.where(back,v["rim"]*(.43 if go>.35 else .04),1.).astype(np.float32)
    ankle = np.abs(u+1)
    shoulder = np.abs(u-1)
    foot = (np.abs(ankle-.92*min(1,k*1.6))<.27)*max(0,1-k)
    shrug = (np.abs(shoulder-1.25*a)<.32)*max(0,1-a)
    weight = (w==((n+swap)%2))
    body = (ankle<.10+.31*low)*(.26+.54*low)*(.12+.88*weight)
    body += (shoulder<.12+.18*low)*(.34+.31*low)*(.13+.87*(w==v["partner"]))
    body += foot*(.48+.53*weight)+shrug*(.58+.42*(w==v["partner"]))
    body *= np.where(v["diag"],.45+.52*e.air,1)
    # At eye contact the colour floods down from both temples.
    rush = np.abs((np.abs(u) if v["pair"] else u) - (1.95-1.95*(age%2)))
    body += burst*((rush<.44)*.85 + (.39*(np.abs(u)<.42)))
    # Plucks pull eyes around the corners. The white catchlight sits just
    # off centre in a black pupil. In the break the reflections disappear.
    meet = max(build*.75, np.clip((2.6-age)/1.6,0,1))
    centre = np.clip(v["pos"]*f.knob["glance"],-1.42,1.42)
    centre += .16*np.sin(v["clock"]*.48+np.array([0.,2.]))*(1-go)
    aim = centre[w]*(1-meet)+meet*1.52
    aim = np.where(back,-aim if opposite or v["pair"] else aim*.66,aim)
    gap = (np.abs(u) if v["pair"] and age<3 else u)-aim
    pupil = .145+.092*low
    extent = .48+.105*go+.09*h.level+.13*burst
    eye = (np.abs(gap)<extent)
    gleam = (np.abs(gap-.065)<.055+.045*v["spark"][w])
    for j,tone in enumerate(duo):
        paint(rgb,i,body*(~back)*go*fade*(w==j)*(~eye)*(.84+.23*burst),tone)
        iris = (eye & (np.abs(gap)>pupil) & (w==j))*depth
        paint(rgb,i,iris*(.62+.45*v["spark"][j]+.27*burst)*s.hero_light,tone)
    paint(rgb,i,gleam*depth*(.68+.64*v["spark"][w]+.28*burst)*s.hero_light,c["glint"])

    # The four depth rails carry the blush. Off-beat pinstripes cut into it.
    i,d,high = v["side"],v["depth"],v["high"]
    distance = np.where(high,a,k)
    origin = 1-d if pose==2 and age>8 else d
    pulse = np.abs(origin-distance*1.4)<.157
    wave = np.abs(d-(age%2)*.63)<.18
    hat = min(1,4*e.air)*max(0,1-abs(f.audio.beat-.52)*5)
    stripe = np.abs(d*5-np.rint(d*5))<.14
    colour = (pulse*.78 + wave*burst + (d<.31*low)*.49*(high==bool(swap)))*go*fade*f.knob["blush"]
    for j,tone in enumerate(duo):
        paint(rgb,i,colour*(v["right"]==j),tone)
    paint(rgb,i,stripe*high*go*hat*fade*.82,c["glint"])
    rgb *= min(1.,.2+3*f.energy)
