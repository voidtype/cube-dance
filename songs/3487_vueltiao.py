"""En Su Lugar. A vueltiao woven in ivory and tobacco, with a black stitch
passing under the singer's ivory one. A clap unpicks a row, the bass draws it
tight. The hat tips from the roof, its brim spins down the four uprights and
lands level on four. On the return two brims pass through each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "En Su Lugar", "artist": "Alé Kumá, Malóne Morez, KIMONOS", "bpm": 124.0, "seconds": 145}
SWATCHES = {"cane": "#ffa338", "bark": "#c3460a", "bone": "#fff1bf", "thread": "#ff5311"}
KNOBS = {"tilt": Knob(1, 0, 1.45), "plait": Knob(1, .5, 1.6)}
PADS = {"toss": Pad("fire", "cane"), "unpick": Pad("hold", "bone")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    # Work around the actual square, including the lacing at its corners.
    scale = np.maximum(abs(x), abs(z))
    a, b = x/scale, z/scale
    u = np.where(b>=abs(a), 1+a, np.where(a>=abs(b), 3-b, np.where(b<=-abs(a), 5-a, 7+b)))/2
    band = np.flatnonzero(~cube.posts)
    posts = np.flatnonzero(cube.posts)
    front = np.flatnonzero((z>.80) & (cube.posts | (y>.8)))
    seam = np.where(cube.posts, np.where(x<0, y-1, 3-y), 1+x)
    return dict(score=Score(), hero=Hero("voice",285,940), u=u[band], y=y[posts],
                rim=band, high=y[band]>0, rail=(abs(y[band])>1.16),
                face=np.where(z[band]>.74,1.,.64).astype('f'), side=np.sign(x[posts]),
                depth=np.sign(z[posts]), posts=posts, front=front, seam=seam[front],
                diag=cube.diagonals[band], corner=cube.corners[band], turn=0., t=0.,
                tug=0., kick=9., snap=9., stroke=9., stitch=1., hand=1,
                toss=99., start=0, take=0, bass=0., goal=0.)


def add(rgb, i, colour, strength):
    j = np.flatnonzero(strength>.01)
    rgb[i[j]] += colour * strength[j,None]


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,940), t=0., tug=0., turn=0., goal=0., kick=9.,
                 snap=9., stroke=9., toss=99., start=0, take=0, bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["t"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["stroke"] += dt
    if h.note or (h.on and v["stroke"]>.32 and abs(h.pitch-v.get("pitch",.5))>.19):
        v.update(hand=-v["hand"], stroke=0., pitch=h.pitch)
        v["stitch"] = .22 + 1.56*h.pitch
    if s.drop:
        v.update(start=e.beats, take=s.drops)
        if f.track and f.track.phrase:
            v["take"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    v["toss"] = 0. if s.drop or f.pad["toss"].pressed else v["toss"]+dt
    n = e.beats-v["start"]
    reverse, fold = n//8%2, n//16%2
    turn = -1 if reverse ^ f.pad["unpick"].held else 1
    age = v["toss"]
    landing = max(0.,min(1.,9-age))
    double = v["take"]>=2
    # A cue into the quiet first half of the weave can fool the
    # relative bass meter. Let the upcoming phrase thin it as well.
    go = max(s.drive*(.38 if s.togo < 65 and e.rumble < .45 else 1.), landing)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.15))
    bass = v["bass"]
    if e.kick:
        v["goal"] += turn*(.25 if fold else .125)
    v["tug"] += (v["goal"]-v["tug"])*(1-np.exp(-dt/.12))
    v["turn"] += dt*turn*(.04+.14*go+.32*landing)*f.knob["plait"]
    # A loose row draws back on a clap and snaps back into its groove.
    pull = np.sin(np.pi*min(1.,v["snap"]*1.55))
    spin = v["turn"]+v["tug"]-.24*pull*turn
    grow = max(e.lift,min(1.,v["t"]/24))
    i,u,high = v["rim"],v["u"],v["high"]
    show = np.where(high,1.,max(.18*grow,.85*go))
    if age<4:
        show = np.where(high, 1.-.72*min(1.,age), .22+.78*double)
    elif age<8 and not double:
        show = np.where(high,.34,1.)
    # Top and bottom cords on different truss strips. Offset teeth make
    # little two-step hills. The return course leaves a diamond in black.
    face = v["face"] * ((v["face"]>.9) | (u<1.97) | (u>3.03) |
                         (high==bool(fold)) & (landing>.1))
    course = np.where(high,1.,-1.).astype('f')
    w = (u-spin*course)*(4 if (s.scene+v["take"])%3!=1 else 6)
    w += (.18+.22*pull)*v["rail"]*course
    dist = abs(w-np.rint(w))
    tooth = dist < (.145+.052*bass+.056*landing)
    if fold:
        tooth ^= v["rail"]
    weave = np.where(v["corner"],v["diag"] ^ (dist<.14),tooth)
    weight = show*face*(.41+.28*go+.19*landing)
    add(rgb,i,c["cane"],weave*weight)
    add(rgb,i,c["bone"],(dist<.085)*weight*(.30+.50*e.crack))
    # Kick pushes a pair of leather folds out of the front centre.
    crease = abs(abs(u-1)-min(1.9,v["kick"]*2.55))
    add(rgb,i,c["thread"],(~high)*(crease<.29)*max(0.,1-v["kick"])*go)
    off = max(0.,1-abs(f.audio.beat-.5)*6)*min(1.,4*e.air)
    add(rgb,i,c["bone"],high*v["diag"]*face*off*.74)
    # A rotating plane cuts each post at a different height. The crown
    # rides two narrow rows above it until it meets the floor square.
    j, y, x, z = v["posts"],v["y"],v["side"],v["depth"]
    sway = v["t"]*.48
    tilt = .17+.18*go
    level = .58-.38*grow+.16*np.sin(sway)-.28*bass
    if age<4:
        p = age/4
        tilt = .46*np.sin(np.pi*p)
        level = .87-1.74*p
        sway = age*np.pi
    elif age<8:
        level = -.72+.43*e.thump
        tilt = .12*min(1.,age-4)
    elif fold:
        level += .29*np.sin(sway*2)
    brim = level + tilt*f.knob["tilt"]*(x*np.cos(sway)+z*np.sin(sway))
    height = np.clip(brim,-.76,.76)
    d = y-height
    if double and (age<8 or (go>.55 and not reverse and fold)):
        d = np.where(abs(y+height)<abs(d),-y-height,d)
    near = np.where(z>0,1.,.11+.49*go)
    width = .08+.06*bass+.052*landing
    add(rgb,j,c["cane"],(abs(d)<width)*near*(.52+.46*go))
    add(rgb,j,c["bark"],(abs(d-width-.17)<.075+.045*go)*near*(z>0)*(.62+.32*go))
    add(rgb,j,c["bone"],(abs(d+width+.09)<.042+.035*go)*near*(.56+.4*go))
    add(rgb,j,c["thread"],(abs(d-.7+v["kick"]*1.45)<.15)*go*near)
    if 4<=age<5:
        add(rgb,i,c["bone"],(~high)*face*weave*(5-age)*.58)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    # One ivory shuttle, with its own moving black gap under the reed.
    stroke = min(1.,v["stroke"]/(.55+.8*(1-go)))
    u = v["seam"]
    centre = v["stitch"] if v["hand"]>0 else 2-v["stitch"]
    point = centre + v["hand"]*stroke*(1.17+.45*h.level)
    gap = (point-u)*v["hand"]
    shine = max(h.level,1-stroke)
    rgb[v["front"]] *= np.where((gap>-.25)&(gap<.81),.06,1.)[:,None]
    add(rgb,v["front"],c["bone"],(abs(gap)<.13+.13*shine)*(.53+.65*shine)*s.hero_light)
    add(rgb,v["front"],c["thread"],(gap>.33)*(gap<.69)*(.35+.5*shine)*s.hero_light)
    rgb *= min(1.,.09+3.4*f.energy)
