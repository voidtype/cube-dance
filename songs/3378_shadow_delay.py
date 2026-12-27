"""A tape echo for Shadows. A lime recording head jumps on each syllable,
leaving a hole in a violet ribbon a bar later. The breakdown lets the two
pass in the dark. The drop prints the negative, four bright playback heads
repeating the actual motion at different delays. The second chorus folds
the tape in half and the third feeds the pattern into the depth rails."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Shadows", "artist": "Midnight Juggernauts", "bpm": 126.98, "seconds": 257}
SWATCHES = {"uv": "#6710ff", "oxide": "#36118c", "lime": "#caff12", "glint": "#f6ffca"}
KNOBS = {"delay": Knob(1., .25, 1.75), "gap": Knob(1., .55, 1.5)}
PADS = {"splice": Pad("fire", "lime"), "fold": Pad("hold", "uv")}
RATE = 48
SIZE = 8*RATE


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    across = abs(x)<abs(z)
    front = np.flatnonzero((z>0) & (cube.posts | (cube.rails & across)))
    # Addresses on the four strips of tape. The two post heads face inward.
    head = np.where(cube.posts, np.where(x>0, 1, 3), np.where(y>0, 0, 2))
    u = np.where(cube.posts, y*np.sign(x), x)
    rim = np.maximum(abs(x),abs(y))>.93
    caps = np.flatnonzero(cube.corners & (z>0))
    reels = np.flatnonzero(cube.rails & ~across)
    return dict(hero=Hero("voice", 285, 808), score=Score(), front=front,
                head=head[front], u=u[front], rim=rim[front], reels=reels,
                x=x, y=y, z=z, caps=caps, cross=cube.diagonals,
                tape=np.zeros((SIZE, 2), np.float32), clock=0., target=0., pos=0.,
                low=0., note=9., last=.5, jump=0, k=9., snap=9., splice=9., start=0,
                chorus=0, reel=0., pin=0.)


def print_tape(rgb, i, colour, value):
    j = np.flatnonzero(value>.008)
    led, ink = i[j], value[j].astype(np.float32)
    for m in range(3):
        rgb[led, m] += colour[m]*ink


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice", 285, 808), clock=0., target=0., pos=0., low=0., note=9.,
                 last=.5, jump=0, k=9., snap=9., splice=9., start=0, chorus=0, reel=0., pin=0.)
        v["tape"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, chorus=s.drops, splice=0.)
        if f.track and f.track.phrase:
            v["chorus"] = sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.2*s.span)
    n = e.beats-v["start"]
    act = (s.scene+v["chorus"])%4
    big = np.clip((10-s.since)/2, 0., 1.)
    go = max(big, s.drive)
    printout = max(big, np.clip(2.6*(s.storm-.53), 0., 1.)*go if v["chorus"] else 0.)
    folded = f.pad["fold"].held or ((v["chorus"]==2) ^ bool(n//16%2))
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["splice"] = 0. if f.pad["splice"].pressed else v["splice"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    v["pin"] += (e.thump-v["pin"])*(1-np.exp(-b/.08))
    low, k, snap = v["low"], v["k"], v["snap"]
    # Record displacement and pressure. No song position or sequence of
    # notes is needed, and a sustained note leaves a continuous slot.
    v["note"] += b
    if h.note or (h.on and abs(h.pitch-v["last"])>.21 and v["note"]>.28) or s.drop or f.pad["splice"].pressed:
        v["jump"] += 1
        side = 1 if v["jump"]%2 else -1
        v.update(target=side*(.17+.55*h.pitch), last=h.pitch, note=0.)
    first = int(v["clock"]*RATE)
    v["clock"] += b
    now = int(v["clock"]*RATE)
    t = v["clock"]
    v["pos"] += (v["target"]-v["pos"])*(1-np.exp(-b/.093))
    pos = v["pos"]+.085*np.sin(1.8*t)+.09*(h.pitch-.5)
    energy = max(np.exp(-v["note"]/.48), h.level)
    v["tape"][np.arange(first,now+1)%SIZE] = (pos,energy)
    # The floor runs a bar late. A pair of shorter echoes on the posts
    # swap their delays every eight beats.
    taps = np.array([0, 1, 4, 2] if n//8%2==0 else [0, 2, 4, 1])
    memory = v["tape"][(now-np.rint(RATE*taps*f.knob["delay"]).astype(int))%SIZE]
    centre, pressure = memory.T.copy()
    if act in (0, 3):
        centre[3] *= -1
    centre[1::2] *= .78+.24*low
    centre[2] *= 1-.79*v["pin"]
    if snap<1.:
        centre[1::2] += (.72-centre[1::2])*np.exp(-snap/.27)
    i, lane, u, rim = v["front"], v["head"], v["u"], v["rim"]
    side = (lane%2==1)
    live = (lane==0)
    signal = pressure[lane]
    # The gap in the ribbon is the earlier head. The negative has a fine
    # luminous rim on either side, so its movement survives a quiet phrase.
    # The final splice sends the folded image up the posts while the
    # horizontal recording still runs in its original direction.
    reverse = side & (v["chorus"]>=3)
    mirror = reverse ^ folded
    q = np.where(mirror, abs(u)-(.21+.58*abs(centre[lane])), u-centre[lane])
    d = abs(q)
    gap = (.151+.113*signal)*f.knob["gap"]
    width = gap+(.175+.17*low+.087*big)*np.where(mirror, .65, 1.)
    negative = (d>gap) & (d<width)
    drive = np.where(side, .29+.71*go, .80+.20*go)
    edge = (abs(d-gap-.019)<.031)
    film = negative*drive*(.56+.42*low)
    print_tape(rgb,i,c["uv"], film)
    print_tape(rgb,i,c["oxide"], edge*drive*.96)
    # Kick pinches from both ends. A clap yanks the posts taut, leaving
    # a sharp violet crimp moving outwards on the four depth rails.
    if k<.86:
        pinch = abs(abs(u)-max(0.,.92-1.56*k))
        print_tape(rgb,i,c["lime"], (lane==2)*(pinch<.18)*go*max(0.,1.-k))
    i = v["reels"]
    x,y,z = v["x"][i], v["y"][i], v["z"][i]
    v["reel"] += b*(.06+.31*low+.34*e.thump)
    zed = z*np.sign(x*y)
    sprocket = zed*2.5-v["reel"]
    tooth = abs(sprocket-np.rint(sprocket))
    thread = ((x*y>0)==bool(n//8%2)) | (v["chorus"]>=3)
    print_tape(rgb,i,c["oxide"], (tooth<.096)*thread*go*(.49+.76*low))
    if snap<1.:
        crimp = abs(z-1+2.38*snap)
        print_tape(rgb,i,c["uv"], (crimp<.23)*go*(1-.4*snap))
        print_tape(rgb,i,c["glint"], (crimp<.081)*go*max(0.,.77-snap))
    if printout:
        slide = centre[np.where(y>0,1,3)]*np.sign(x)
        print_tape(rgb,i,c["uv"], (abs(z-slide)<.17)*printout)
        print_tape(rgb,i,c["lime"], (abs(z-slide)<.084)*printout*.74)
    i = v["caps"]
    pair = (v["x"][i]*v["y"][i]>0)==bool(n//2%2)
    hats = e.air*max(0.,1-abs(f.audio.beat-.5)*4)
    print_tape(rgb,i,c["uv"], pair*(~v["cross"][i])*(.28+.7*go))
    print_tape(rgb,i,c["lime"], v["cross"][i]*(hats+.61*big))
    rgb *= s.light*(.14+.86*np.clip(s.togo/8,0,1))*(1-.14*energy)
    # At the drop, playback heads leap out of the holes. Keep a black
    # keyline even at full power, and a white stylus only on the live voice.
    i = v["front"]
    show = np.where(live, 1., printout)
    power = s.hero_light*(.35+.65*np.clip(s.togo/6,0,1))
    print_tape(rgb,i,c["lime"], (d<.59*gap)*show*(.56+.59*signal)*power)
    print_tape(rgb,i,c["glint"], live*(d<.076)*signal*power)
    if v["splice"]<1.5:
        cut = abs(abs(u)-.71*v["splice"])
        print_tape(rgb,i,c["lime"], (cut<.16)*rim*power*(1-v["splice"]*.55))
    rgb *= min(1., 4*f.energy)
