"""Timelapse from the stalls. One crimson seat folds up between performances.
A note changes the sitter, from a short gold scarf to a tall blue coat and boater.
The kick squashes the cushion and the snare rips a ticket across the marquee.
At the drop the sprockets run backwards to opening night, leaving the new seat
alone. Next time two prints run opposite ways, with a pair in the front row."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Timelapse", "artist": "Logistics", "bpm": 174.0, "seconds": 298}
SWATCHES = {"velvet": "#e00631", "welt": "#ff5537", "brass": "#ff9a26",
            "coat": "#00b9bf", "ivory": "#fff1bb"}
KNOBS = {"reel": Knob(1., .25, 2.), "hat": Knob(1., .5, 1.7)}
PADS = {"next guest": Pad("fire", "ivory"), "fold": Pad("hold", "velvet")}


def setup(cube):
    x, y, z = (cube.xyz.astype(np.float32)/1.3).T
    # Distance up either half of the proscenium, from the centre of the seat.
    side = np.abs(x) > np.abs(y)
    arc = np.where(side, 2+y, np.where(y<0, np.abs(x), 4-np.abs(x)))
    deep = cube.rails & (np.abs(z)<np.abs(x))
    front = ~deep & (z>0)
    i = np.flatnonzero(front)
    j = np.flatnonzero(~front)
    film = np.where(deep, 1-z, 2+arc)
    return dict(score=Score(), hero=Hero("lead", 305, 850), front=i, arc=arc[i],
                sign=np.sign(x[i]), film=film[j], other=j, back=~deep[j],
                sy=np.sign(y[j]), sx=np.sign(x[j]), lace=cube.diagonals[i], rim=np.abs(z[i])>.95,
                time=0., frame=0, pitch=.4, note=9., k=9., tear=9., way=1, start=0,
                roll=0., fold=0., night=0)


def bar(d, r):
    return np.clip((r-np.abs(d))*42+.5, 0, 1)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,850), k=9., tear=9., note=9., roll=0.,
                 start=0, frame=0, time=0., fold=0., night=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats, roll=0., night=s.drops)
        if f.track and f.track.phrase:
            v["night"] = sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                             for i,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    n = e.beats-v["start"]
    act, swap, split = s.scene%4, n//8%2, n//16%2
    second = v["night"] >= 2
    rush = max(0.,min(1.,10-s.since))
    run = s.storm>.56 and s.drops>0
    go = max(s.drive, rush)
    v["time"] += dt
    v["k"] = 0. if e.kick or s.drop else v["k"]+dt
    v["tear"] = 0. if e.snap else v["tear"]+dt
    if e.snap:
        v["way"] *= -1
    v["note"] += dt
    if h.note or f.pad["next guest"].pressed or s.drop:
        v.update(note=0., pitch=h.pitch, frame=v["frame"]+(-1 if run else 1))
    kick, cut = v["k"], v["tear"]
    speed = -(1.15+min(1.,s.since/12)) if run else .22+.54*go
    v["roll"] += dt*speed*f.knob["reel"]*(1+.44*e.thump)
    # For the last beat of the rewind the frame stops on the empty seat.
    still = 15 <= s.since < 16
    shut = f.pad["fold"].held or (s.calm>4 and v["note"]>2.5) or s.togo<2
    v["fold"] += (float(shut)-v["fold"])*(1-np.exp(-dt/.17))
    fold = v["fold"]
    level = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    i, a, sign = v["front"], v["arc"], v["sign"]
    # Lower U stays in the same place. A kick dents the padded edge, then
    # two brass studs spring back up the sides as the bass raises the arms.
    end = 1.27+.44*e.rumble-.27*e.thump
    depth = a-(.76*fold)
    seat = np.clip((end+.39*fold-a)*32,0,1)*np.clip(1+depth*36,0,1)
    rib = (.68+.32*np.cos(12*depth)**2)*((a<.48+.12*e.rumble) | (a>.83))
    rib *= (a<1.14) | v["rim"]
    face_rgb = c["velvet"]*(seat*rib*(.62+.4*go+.27*e.thump+.5*still))[:,None]
    piping = np.maximum(bar(a-end-.39*fold,.055),bar(depth,.085+.24*e.thump))
    face_rgb += c["welt"]*(piping*(.6+.4*go))[:,None]
    if not still:
        # A strip of perforated film feeds through the four depth rails.
        # Back corners catch a faint negative of alternate frames.
        u = v["film"]
        reverse = v["sx"] if second and run else 1
        phase = u*(1.65+.36*split)-v["roll"]*reverse
        edge = np.abs(phase-np.rint(phase))
        project = np.where(v["back"], .54*(go+.22*rush), .53+.37*go)
        take = (v["sy"]==(1 if swap else -1)) | (run and (act!=2 or split))
        holes = (edge<.079+.035*rush)*project*take*(~v["back"] | run)
        film_rgb = c["brass"]*(holes*level)[:,None]
        film_rgb += c["coat"]*((edge>.423)*~v["back"]*go*level*(.48+.35*e.rumble))[:,None]
        rgb[v["other"]] = film_rgb
        # Tear across the top rail, a broad cream tab with a serrated tail.
        roof = (4-a)*sign
        tear = roof*v["way"] if not split else 2*np.abs(roof)-1
        gap = tear+1-min(2.7,cut*2.8)
        ticket = bar(gap,.34)*(a>2.7)*max(0.,1-cut*.78)
        bulbs = (a>3.02)*(np.cos(roof*17+v["roll"]*3)>.46)
        face_rgb += c["brass"]*(bulbs*(.28+.56*go+.24*e.air))[:,None]
        face_rgb += c["ivory"]*(ticket*(.54+.44*go))[:,None]
        # Each head is separated from its shoulders by a strip of black.
        # Tall and short, a boater, then two people leaning into the frame.
        guest = v["frame"]%4
        both = (guest==3 and run) or (second and run and not split) or (act==2 and split and run)
        left = (v["frame"]+swap)%2
        facing = (sign>0)==bool(left)
        head = (1.87,2.28,2.50,2.09)[guest]+.27*v["pitch"]+.16*e.rumble
        if both:
            head = np.where(facing,head,2.73-.47*v["pitch"])
        if run:
            # Rewind the portrait through the projector gate on the posts.
            offset = 2*(v["roll"]*.38%1)-1
            head = 2.06+.66*offset*(sign if second else 1)+.18*v["pitch"]
        if not run and s.calm>3:
            head += .13*np.sin(v["time"]*.65)
        glow = max(h.level,np.exp(-v["note"]/.48))
        show = (1-fold)*np.where(facing | both,1.,0.)
        body = (a>1.46)*(a<head-.29)*(a>head-.85)*show
        collar = bar(a-head+.35,.046+.034*glow)*show
        face = bar(a-head,.116+.052*glow)*show
        hat = bar(a-head-.28,.055*f.knob["hat"])*show*(guest in (1,2) or second)
        face_rgb *= (1-.91*np.maximum(face,body))[:,None]
        face_rgb += c["coat"]*(body*(.58+.26*go+.26*rush))[:,None]
        face_rgb += c["brass"]*(collar+hat)[:,None]
        if run:
            strip = (a>1.16)*(a<2.84)*(~facing | second)
            holes = a*2.5-v["roll"]*(sign if second else 1)
            negative = strip*(np.abs(holes-np.rint(holes))<.16)*(1-face)
            face_rgb += c["brass"]*(negative*(.62+.3*rush))[:,None]
        face_rgb *= level
        face_rgb += c["ivory"]*(face*(.48+.65*glow)*s.hero_light)[:,None]
    # The kick sends a pair of brass studs apart even during the verses.
    stud = bar(a-.12-2.28*kick,.19)*max(0.,1-kick)*(go+.22)
    face_rgb += c["brass"]*(stud*level)[:,None]
    rgb[i] = face_rgb
    rgb *= min(1.,3*f.energy)*(.86+.19*rush)
