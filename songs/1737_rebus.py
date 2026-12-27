"""Rebus. An eye, a key and a boat printed on three slips round the crowd.
The bass moves the pupil, the kick rocks the hull and each snare crosses out
a corner in vermilion. Every new growl underlines a different clue.
In the break only the slips remain. They slide into register at the drop,
cutting a black keyhole out of the page. Next time the lock turns sideways."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Rebus", "artist": "Fre4knc/Silvahfonk", "bpm": 174.0, "seconds": 384}
SWATCHES = {"vellum": "#ffb149", "paper": "#fff2bb", "mark": "#ff1606", "oxide": "#bc3006"}
KNOBS = {"pupil": Knob(1., .45, 1.6), "rock": Knob(1., 0., 1.7)}
PADS = {"shuffle": Pad("fire", "vellum"), "solve": Pad("fire", "mark")}


def setup(cube):
    x, y, z = cube.xyz.T
    lateral = cube.rails & (abs(x) < 1.01) & (abs(z) > .99)
    side = np.flatnonzero(cube.rails & ~lateral)
    bars = np.flatnonzero(cube.posts | lateral)
    # A continuous strip of type, clockwise from the left end of the top beam
    u = np.where(cube.posts, np.where(x>0, 1.5-y*.5, 3.5+y*.5),
                 np.where(y>0, .5+x*.5, 2.5-x*.5))
    out = np.where(cube.posts,abs(x),abs(y))>1.15
    corners = np.flatnonzero(cube.corners)
    return dict(score=Score(), hero=Hero("bass", 55, 242), bars=bars,
                u=u[bars].astype(np.float32), out=out[bars], front=z[bars]>0,
                side=side, d=z[side], up=y[side]>0, right=x[side]>0,
                corners=corners, cross=cube.diagonals[corners], near=z[corners]>0,
                pair=(x[corners]*y[corners]>0), roof=y[corners]>0,
                clock=0., kick=9., strike=9., ink=9., clue=0, look=0., count=0,
                slide=0., goal=0, begin=0, answer=99., reverse=False, turn=False)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(kick=9., strike=9., ink=9., answer=99., goal=0, slide=0., begin=0,
                 hero=Hero("bass",55,242), count=0, look=0., turn=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["clock"] += dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    v["strike"] = 0. if e.snap else v["strike"]+dt
    if e.snap:
        v["reverse"] = not v["reverse"]
    if s.drop:
        v.update(begin=e.beats, goal=0, slide=-.47, answer=0.)
        v["turn"] = s.drops%2 == 0
        if f.track and f.track.phrase:
            sections = f.track.phrases
            v["turn"] = any(q.kind=="chorus" and sections[j+1].kind!="chorus"
                            and sections[j+1].time < (f.track.elapsed or 0)
                            for j,q in enumerate(sections[:-1]))
    elif f.pad["solve"].pressed:
        v["answer"] = 0.
    else:
        v["answer"] += dt
    n = e.beats-v["begin"]
    act = (s.scene+s.drops)%4
    if f.pad["shuffle"].pressed or (e.beat and n%8 == 0 and not s.drop):
        v["goal"] += (1,-1,2,-1)[(n//8+act)%4]
    v["slide"] += (v["goal"]-v["slide"])*(1-np.exp(-dt/.26))
    v["ink"] += dt
    if h.note or (h.on and abs(h.pitch-v["look"])>.18 and v["ink"]>.35):
        v["count"] += 1
        v.update(ink=0., look=h.pitch, clue=(0,3,2,0,2,3)[v["count"]%6])
    stamp = max(np.exp(-v["ink"]/.46), .52*h.level)
    a = v["answer"]
    lock = min(1.,max(0.,(9-a)/1.5))
    drive = max(s.drive,.78*s.storm,lock)
    thud, slash = np.exp(-v["kick"]/.42), np.exp(-v["strike"]/.56)
    t = v["clock"]
    # Typesetter's crosses. Red diagonal strokes on the snare, then
    # the empty squares on the other diagonal take the weight of the sub.
    i = v["corners"]
    chosen = v["pair"] == v["reverse"] if act != 3 else v["roof"] == v["reverse"]
    press = (chosen & v["cross"])*(.34+.66*slash)
    box = (~chosen & ~v["cross"])*(.31+.56*e.rumble+.26*thud)
    red = (press+box)*v["near"]*(.38+.62*drive)

    if lock:
        red += (v["near"] & v["cross"])*lock*.84
    rgb[i] = red[:,None]*c["mark"]

    # Snare draws a diagonal through the margins. Kick feeds the next sheet
    # through the bottom rollers. Hats leave small perforations in its edge.
    i, d = v["side"], v["d"]
    feed = 1.08-2.65*min(v["kick"],1.)
    cut = 1.-2.5*min(v["strike"],1.)
    if n//16%2:
        cut = -cut
    roller = abs(d-feed)<.31+.15*e.rumble
    pen = abs(d-np.where(v["right"],cut,-cut))<.34
    rgb[i] = c["mark"]*((np.where(v["up"],pen,roller))*drive*(.77+.22*lock))[:,None]
    dots = (abs(d*4-np.rint(d*4))<.12) & v["up"]
    rgb[i] += c["paper"]*(dots*e.air*drive*.86)[:,None]

    # The reverse impression only shows when the pieces come together.
    i, front, outer = v["bars"], v["front"], v["out"]
    u = (v["u"]-v["slide"]+np.where(front,0.,1.+.13*np.sin(t)))%4
    slot = u.astype(np.int32)
    x = 2*(u-slot)-1
    eye, equals, boat, key = (slot==k for k in range(4))
    glance = .38*np.sin(t*.47)+.4*(v["look"]-.5)
    gap = abs(x-glance)
    hull = x-.24*np.sin(t*1.57)*f.knob["rock"]*(.3+.7*drive)
    teeth = (x<-.18) & (np.cos(x*17)>.02)
    glyph = ((eye & (abs(x)<.84) & (gap>(.12+.19*e.rumble)*f.knob["pupil"]))
             | (key & (((x>.36)&(x<.83)) | (outer & (x>-.78)&(x<.42)) | teeth))
             | (boat & (abs(hull)<np.where(outer,.53+.31*thud,.82)))
             | (equals & (abs(x)>.16) & (abs(x)<.52+.27*slash)))
    # In the break the hull sinks and only the upper lid of the eye is left.
    if drive < .38:
        glyph &= ~boat & (~eye | outer)
    if act==2:
        glyph &= (abs(x)>.10) | eye
    bright = np.where(front,.51+.22*drive,0.)
    page = glyph*bright*np.where(front | outer,1.,.18)
    # The slips meet. Top has a wide circular void, the bottom a narrow stem.
    # On later returns it rotates through quarter turns with the break.
    if lock:
        spin = v["turn"]*(1+int(a//2))
        edge = (slot+spin)%4
        hole = np.where(edge==0,.54,np.where(edge==2,.15,.0))
        blank = (abs(x) > hole) & ((edge%2==0) | (abs(x+.17)<.68))
        page = page*(1-lock)+lock*blank*np.where(front,1.,.37*outer)
    # A wet red proof mark follows the crack across the posts. The kick
    # punches an expanding pair of holes through the hull, wherever it is.
    pen = abs(x*(1 if v["reverse"] else -1)+.83-2.2*v["strike"])<.32
    punch = abs(abs(hull)-1.13*v["kick"])<.21
    wet = front & ((boat & punch) | (pen & ((slot%2)==1)))
    page *= ~wet
    red = wet*(.35+.65*drive)
    red += (eye & (gap<.072))*front*(.45+.55*e.rumble)*(1-lock)
    # Red slash travels over the two lines of the equals sign.
    red += (abs(x+1.-min(2.,2.7*v["strike"]))<.23)*equals*front*slash
    rgb[i] = red[:,None]*c["mark"] + page[:,None]*c["vellum"]
    hold = .22+.78*min(1.,max(0.,s.togo/8))
    rgb *= hold*s.light
    # A bass syllable overprints one clue in bone white. The last stays
    # legible as the rest of the page darkens.
    hot = (slot==v["clue"]) & front & (page>.1)
    rgb[i[hot]] += c["paper"]*(stamp*s.hero_light*(.55+.45*hold))
    rgb *= min(1.,.28+3*f.energy)
