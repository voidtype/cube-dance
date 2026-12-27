"""A Necker cube for Point of View. Cobalt lines, one rod wide, are
stationary. The guitar makes a peach square jump from the outside line
to the inside one and the near face seems to recede. In the break only
the drawing remains. On the drops both squares come forward, pivot over
a common edge and trade places. The last pivot turns on a different axis."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Point of View - Club Mix", "artist": "DB Boulevard", "bpm": 129.0, "seconds": 332}
SWATCHES = {"ink": "#1540ff", "far": "#3214c0", "peach": "#ff8156", "paper": "#ffe4c0"}
KNOBS = {"perspective": Knob(1., 0., 1.6), "hinge": Knob(1., .5, 1.5)}
PADS = {"flip": Pad("fire", "peach"), "double": Pad("hold", "ink")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).T
    # Select a continuous wire, even across the corner pieces. The inner
    # square uses the other two chords of the front trusses.
    X,Y,Z = abs(x),abs(y),abs(z)
    outer = (((X>.97)&(Y>.97)) | ((Y>.97)&(Z>.97)) | ((X>.97)&(Z>.97))) & ~cube.diagonals
    face = (z>.97) & ((X>.97) | (Y>.97)) & ~cube.diagonals
    inset = (z>.97) & (np.abs(np.maximum(X,Y)-1/1.3)<.024) & ~cube.diagonals
    rim = face | inset
    far = outer & (z<-.97)
    link = outer & (Z<.965)
    # At each joint one diagonal goes inwards and the other outwards.
    slash = ((X-.885)*(Y-.885)>0) & (z>.97) & cube.diagonals
    side = X>Y
    return dict(hero=Hero("stab",355,1500),score=Score(), x=x,y=y,z=z,
                outer=outer,face=face, inset=inset, rim=rim, side=side,
                far=far, link=link, slash=slash, trim=cube.diagonals & (z>.97),
                bridge=(Z>.73)&(Z<.82)&((X>.97)|(Y>.97))&~cube.diagonals,
                distance=np.where(side,y,x).astype(np.float32),
                kick=9., clap=9., chop=9., pitch=.5, eye=1, bass=0.,
                clock=0., start=0, turn=0, angle=0., flick=1, rotate=9.)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",355,1500),kick=9.,clap=9.,chop=9.,eye=1,
                 stroke=0.,bass=0.,clock=0.,start=0,turn=0,angle=0.,rotate=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, turn=s.drops, rotate=0., angle=0.)
        if f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases)
                            if p.time <= (f.track.elapsed or 0)+.2*s.span) or s.drops
    v["clock"] += b
    v["rotate"] += b
    n = e.beats-v["start"]
    flip, exchange = n//8%2, n//16%2
    act = (s.scene+v["turn"])%3
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["flick"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.11))
    low = v["bass"]
    v["chop"] += b
    if h.note or f.pad["flip"].pressed:
        v.update(chop=0., pitch=h.pitch, eye=-v["eye"])
    k,a = v["kick"],v["clap"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.50)*5)*min(1.,3.5*e.air)
    burst = max(0.,min(1.,(10-v["rotate"])*.5))
    both = max(burst,float(f.pad["double"].held))
    drive = max(s.drive*min(1.,.22+v["clock"]/14),burst)
    tension = min(1.,max(0.,s.togo/8))
    # In the first bars there is just enough blue to read a box. The
    # vanishing edge moves from the top to the side in eight-beat phrases.
    x,y,z = v["x"],v["y"],v["z"]
    face, inset, rim = v["face"],v["inset"],v["rim"]
    u = v["distance"]
    axis = x if act==0 else y if act==1 else .5*(x-y)
    if exchange:
        axis = -axis
    line = np.where(axis*v["eye"]>0, 1., .64).astype(np.float32)
    outline = face*line*(.45+.24*drive+.15*low)
    vanishing = (v["far"] | v["link"]) & (axis*v["eye"]<.04)
    vanishing &= (v["side"]==bool(flip)) | (both>0)
    blue = outline + vanishing*(.21+.15*drive+.13*low)
    purple = inset*(.14+.39*drive)*(axis*v["eye"]<.1)
    # Bass pushes a second edge out from behind the drawing. The
    # kick hinges the bottom rail up, then out along both front posts.
    perspective = f.knob["perspective"]
    span = min(.98, (.09+.68*low)*perspective)
    grow = abs(u) if not flip else 1-abs(u)
    shadow = v["bridge"] & (z>0) & (grow<span)
    purple += shadow*drive*(.42+.51*low)
    fold = (y+1 if not exchange else 1-y) + .24*x*v["eye"]
    crease = abs(fold-3.23*k)<.26
    blue += crease*(z>.73)*drive*.78
    # A clap turns a pair of opposing edges like the pages of a book.
    # The tiny diagonals in the open corners tick on the offbeat.
    turn = (x*v["flick"] if not flip else y*v["flick"])
    leaf = abs(turn+.90-a*3.1)<.27
    white = leaf*rim*drive*.75
    blue += leaf*v["link"]*drive
    white += v["trim"]*hat*.52
    # The wires change ownership at the moving hinge. One side is
    # positive space in peach, the reflected side a cobalt afterimage.
    v["angle"] += b*f.knob["hinge"]*(.20+.35*drive)
    sweep = 1.23*np.cos(v["angle"]*np.pi)
    front = axis<sweep
    if v["turn"]>=3 and both:
        # Both diagonally opposite corners come forward together.
        axis = x*y
        sweep = .87*np.cos(v["angle"]*np.pi)
        front = axis<sweep
    if both:
        panel = np.where(front,face,inset)
        back = np.where(front,inset,face)
        blue += back*both*.83
        purple += (v["far"] | v["link"])*both*.65
        white += (abs(axis-sweep)<.13)*rim*both*.9
        white += v["slash"]*both*.7
    else:
        panel = face if v["eye"]==1 else inset
    # A chop switches the two squares without moving either line.
    # Its bright leading corner depends on the bite of the guitar.
    attack = max(np.exp(-v["chop"]/.49),.35*h.level)
    emphasis = np.where((y>0)==(v["pitch"]>.48),1.,.67)
    warm = panel*emphasis*max(attack,both*.95)
    warm += (v["slash"] if v["eye"]==1 else v["trim"] & ~v["slash"])*attack*.78
    if v["eye"]<0:
        warm += v["far"]*attack*.49*(v["side"]==bool(flip))
    # On a pivot the near edge hides the far one. The occlusion moves
    # in from the hinge, then a guitar attack restores the whole outline.
    reach = min(1.,v["chop"]*1.8)*(.68+.32*drive)
    if not both:
        if act==0:
            occult = (x*v["eye"]+.22*y > 1.24-1.56*reach)
        elif act==1:
            occult = (y*v["eye"]-.28*x > 1.28-1.36*reach)
        else:
            occult = (abs(x+y*v["eye"]) > 2.05-1.12*reach)
        hidden = occult & (rim | v["bridge"])
        # Leave a single cobalt hairline across the occluded edge in
        # the quiet opening so the eye can still complete the drawing.
        blue *= 1-(.38+.53*drive)*hidden
        purple *= 1-.93*hidden
        warm *= 1-.90*hidden
        purple += (v["link"] & (v["side"]!=bool(flip)) & (z>0))*(.28+.32*low)
    else:
        # A broad lip tips across the shared edge, hinged on the first
        # drop, tumbling end over end on the last.
        lip = (abs(axis-sweep)<.34) & v["bridge"] & (z>0)
        warm += lip*both*.84
        blue += (v["link"] & (abs(z-sweep)<.47))*both
    # In a long chorus the drawing briefly turns edge on at the end of
    # every four bars. The point of view snaps back with the next chop.
    if s.storm>.65 and not both and n%16>=14:
        warm *= .32+.68*(abs(axis-sweep)<.49)
        blue += v["link"]*(abs(z-sweep)<.50)*.8
    shade = (1-.87*np.minimum(1.,warm))*s.light*(.21+.79*tension)
    warm *= s.hero_light*(.45+.55*tension)
    for j in range(3):
        rgb[:,j] = ((blue*c["ink"][j]+purple*c["far"][j]+white*c["paper"][j])*shade+
                    warm*c["peach"][j])
    rgb *= .19+.81*min(1.,f.energy*3.4)
