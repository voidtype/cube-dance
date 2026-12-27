"""Dog Blood's sorting yard. Two strings of ribbed freight cars roll over the
high rail and down the front posts. The riff throws a switch on the gantry,
the kick shunts the cars and the bass takes the slack out of their couplings.
At the drop the points all reverse, uncoupling a whole train at once. It
piles up against the front buffers. Next time the two trains cross over."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Next Order", "artist":"Dog Blood", "bpm":124.0, "seconds":285}
SWATCHES = {"rust":"#ff3709", "slate":"#398ba1", "mustard":"#ffb300",
            "spark":"#e8fff9", "iron":"#106178"}
KNOBS = {"freight":Knob(1.,.52,1.35), "grade":Knob(1.,.4,1.75)}
PADS = {"shunt":Pad("fire","spark"), "points":Pad("toggle","mustard")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    through = cube.rails & (np.abs(z)<np.abs(x))
    # Three wagon lengths from the hump to the lip, four down the post,
    # then two on the inside siding or three along the outside one.
    lanes = []
    for sign in (-1,1):
        q = np.flatnonzero((x*sign>0) & (through | ((z>0) & (cube.posts | cube.corners | (y<0)))))
        vertical = cube.posts[q] | cube.corners[q]
        fore = through[q] & (y[q]>0)
        pos = np.where(vertical,2-2*y[q], np.where(fore,1.5*(z[q]-1),
                      np.where(through[q],4+1.5*(1-z[q]),6-2*abs(x[q]))))
        lanes.append((q,pos,~vertical & (y[q]<0),through[q],cube.diagonals[q]))
    roof = np.flatnonzero(cube.rails & ~through & (y>0))
    buffer = np.flatnonzero(cube.corners & (z>0))
    return dict(score=Score(),hero=Hero("lead",370,905),lanes=lanes,
                roof=roof,x=x[roof],front=z[roof]>0,buffer=buffer,
                hand=np.sign(x[buffer]),high=y[buffer]>0,cross=cube.diagonals[buffer],
                offset=np.zeros(2),push=np.zeros(2),clock=0.,kick=9.,snap=9.,call=9.,
                pitch=.5,lever=1,count=0,origin=0,act=0,low=0.,release=99.,
                contact=np.full(2,9.),order=np.array([0,0,2,1,2,0,1,1,0,2,1,2],int))


def paint(rgb,i,col,power):
    j = np.flatnonzero(power>.015)
    rgb[i[j]] += col*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",370,905),clock=0.,kick=9.,snap=9.,call=9.,count=0,
                 lever=1,act=0,origin=0,low=0.,release=99.)
        v["offset"][:] = v["push"][:] = 0.
        v["contact"][:] = 9.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(origin=e.beats,act=s.drops,release=0.,kick=0.,count=0)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["act"] = max(1,sum(p.kind=="chorus" and (i==0 or seq[i-1].kind!="chorus")
                               for i,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.2*s.span))
        v["offset"][:] = (0.,.5)
        v["push"][:] = 0.
        v["contact"][:] = 0.
    else:
        v["release"] += b
    n,act = e.beats-v["origin"],v["act"]
    block, coupled, scene = n//8%2,n//16%2,(n//32+act)%4
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.09))
    v["clock"] += b
    v["kick"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["call"] += b
    v["contact"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["call"]>.26):
        v.update(call=0.,lever=-v["lever"],pitch=h.pitch)
    if e.kick or f.pad["shunt"].pressed or s.drop:
        v.update(kick=0.,count=v["count"]+1)
        v["push"][(v["count"]+block)%2] += .63
        if coupled or s.storm>.63 or f.pad["shunt"].pressed:
            v["push"][(v["count"]+block+1)%2] += .50
    opening = min(1.,max(0.,(11-v["release"])/3))
    low,k,clap = v["low"],v["kick"],v["snap"]
    drive = max(s.drive,opening)
    direction = 0 if f.freeze else -1 if f.reverse else 1
    pull = min(1.,max(0.,s.togo/8))
    table = np.stack([c["rust"],c["slate"],c["mustard"]])
    points = (v["lever"]>0) ^ f.pad["points"].active ^ bool(act%2)
    shine = max(h.level,np.exp(-v["call"]/.38))
    # The loco takes up slack, then releases it in a short kick.
    for j,(i,d,siding,through,lace) in enumerate(v["lanes"]):
        active = j==int(points)
        tense = v["push"][j]*(1-np.exp(-b/.142))
        v["push"][j] -= tense
        speed = .11+drive*(.38+.42*low)+opening*(1.05 if act==2 else .71)
        if scene==3 and not active:
            speed *= .54
        step = (speed*b+tense)*direction*f.knob["grade"]
        old = v["offset"][j]
        v["offset"][j] += step
        if int(old)!=int(v["offset"][j]):
            v["contact"][j] = 0.
        # On the last release the loaded and empty lines pass in opposite directions.
        reverse = (scene==1 and j==block and coupled) or (act>=3 and j==1 and opening>.1)
        dist = 4-d if reverse else d
        # A car coasts slowly over the lip, runs downhill and compresses on the flat.
        coord = dist+.37*np.sin(dist*1.2)*(.5+.5*low)-v["offset"][j]
        cell = np.floor(coord+.5).astype(int)
        local = coord-cell
        order = v["order"][(cell*(1 if act%2 else -1)+j*5+3*scene)%12]
        lane = (through==bool(active ^ bool(block))) | ~siding | (opening>.5)
        if drive<.4 and not active:
            lane &= (cell%2==0)
        if (scene==2 or (not active and coupled)) and opening<.2:
            lane &= (cell%4!=3)
        width = min(.46,(.16+.069*drive+.056*low+.12*opening)*f.knob["freight"])
        ribs = np.abs(local)
        body = lane & (ribs<width) & ~lace
        # One broad panel flanked by two raised steel ribs, black between wagons.
        rib = (ribs>width*.62) & (ribs<width*.82)
        strength = (.48+.31*drive+.21*opening)*np.where(through,.71,1.)
        strength *= np.where(rib,.37,1.)
        if not active and opening<.1:
            strength *= .62
        q = np.flatnonzero(body)
        rgb[i[q]] += table[order[q]]*strength[q,None]
        # White sparks only at the buffers. A kick also sends a hot pin
        # down one whole train and a clap kicks a shoe out of the other.
        nip = lane & (ribs>width-.039) & (ribs<width)
        contact = np.exp(-v["contact"][j]/.22)
        spark = (.22+.43*opening+.28*contact)*(d>2.4)
        paint(rgb,i,c["spark"],nip*spark)
        if k<1 and (j==v["count"]%2 or opening):
            chase = np.abs(d-5.7*k)
            paint(rgb,i,c["mustard"],(chase<.54)*(.45+.53*drive)*(1-.55*k))
        if clap<.86 and (not active or coupled):
            brake = np.abs(d-(4-5*clap))
            paint(rgb,i,c["slate"],(brake<.51)*(.84-.6*clap))
    # The points themselves are the four actual sets of crossed wires.
    i = v["buffer"]
    line = (v["hand"]==v["lever"]) ^ v["high"]
    paint(rgb,i,c["mustard"],line*v["cross"]*(.79*max(0.,1-v["call"]/.31)+.52*opening))
    paint(rgb,i,c["spark"],(~line)*v["cross"]*max(0.,1-clap*4))
    # A steel rack over the track. Back rail feeds the cars, little offbeat
    # hat strokes catch the exposed teeth of the rack.
    i,x,front = v["roof"],v["x"],v["front"]
    u = x*(1-2*block)
    tooth = np.abs(4.5*u-np.rint(4.5*u))
    hat = max(0.,1-abs(f.audio.beat-.5)*5)*e.air
    paint(rgb,i,c["iron"],(tooth<.17)*(.48+.38*drive)*front)
    paint(rgb,i,c["spark"],(tooth<.11)*hat*front*.85)
    paint(rgb,i,c["rust"],(abs(np.sin(5*u-v["offset"][0]*2))<.41)*~front*drive*.57)
    rgb *= s.light*(.18+.82*pull)
    # Each note pulls the lever to a pitch stop, its handle pointing
    # back at the car that was just released.
    travel = min(1.,v["call"]*3.1)
    head = v["lever"]*(.08+.55*v["pitch"]+.19*travel)
    if v["call"]>1.:
        head += .18*np.sin(v["clock"]*1.55)*min(1.,v["call"]-1.)
    r = (x-head)*v["lever"]
    lit = front*s.hero_light*(.54+.46*shine)
    paint(rgb,i,c["mustard"],(r<.09)*(r>-.43)*lit)
    paint(rgb,i,c["spark"],(abs(r)<.125)*lit*shine)
