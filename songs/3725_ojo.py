"""Dios. A cochineal ojo de dios wound on four invisible arms. Each turn
lays another course from the centre of the four front beams out to the Xs.
The high line hooks one arm in unbleached wool. In a break the outer courses
come undone. On the drop the centre dilates, leaving a taut red iris with an
ivory rim. The second eye looks sideways, then blinks from opposite corners."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Dios", "artist": "Oliver Huntemann, Dubfire", "bpm": 126.06, "seconds": 594}
SWATCHES = {"wool": "#fd0626", "knot": "#ff3523", "wine": "#9c002a", "raw": "#ffe1cc"}
KNOBS = {"tension": Knob(1., .56, 1.45), "pupil": Knob(1., .36, 1.32)}
PADS = {"blink": Pad("fire", "raw"), "unwind": Pad("hold", "wool")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Look down the spindle. Each arm owns two half edges, folded
    # together in distance from the empty centre of the diamond.
    vert = np.abs(x)>np.abs(y)
    arm = np.where(vert,np.where(x>0,1,3),np.where(y>0,0,2))
    u = np.where(vert,y,x)
    lane = np.where(vert,abs(x),abs(y)) + .6*abs(z)
    relief = (lane-1.48)*.34
    front = np.flatnonzero((z>.74)&~cube.corners)
    rear = np.flatnonzero((z<-.74)&~cube.corners&(lane>1.46))
    depth = np.flatnonzero((abs(z)<=.74)&~cube.corners)
    return dict(score=Score(), hero=Hero("lead",285,640), arm=arm,
                u=u, offset=relief, x=x,y=y,z=z, diag=cube.diagonals,
                faces=(front,rear), shafts=depth, tips=np.flatnonzero(cube.corners & ((z>0)|cube.diagonals)),
                time=0., start=0, turns=0., wind=.18, pitch=.5, hook=0, held=9.,
                tension=0., kick=9., clap=9., blink=9., cross=0, gaze=0., ordinal=0)


def dye(rgb,i,tone,power):
    j = np.flatnonzero(power>.008)
    if j.size:
        where, v = i[j], power[j].astype(np.float32)
        for ch in range(3):
            rgb[where,ch] += tone[ch]*v


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",285,640),time=0.,start=0,turns=0.,wind=.18,
                 pitch=.5,hook=0,held=9.,tension=0.,kick=9.,clap=9.,blink=9.,
                 cross=0,gaze=0.,ordinal=0)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if s.drop:
        a.update(start=e.beats,ordinal=s.drops,turns=0.,wind=1.)
        if f.track and f.track.phrase:
            p = f.track.phrases
            a["ordinal"] = max(s.drops,sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                                      for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.2*s.span))
    a["time"] += db
    t = a["time"]
    n = e.beats-a["start"]
    reverse = (n//8%2==1) ^ f.reverse
    pair = n//16%2
    stage = (s.scene+max(0,a["ordinal"]-1))%4
    open_eye = max(0.,min(1.,(12-s.since)/3))
    go = max(open_eye,s.drive)
    watch = max(open_eye, min(1.,max(0.,(s.storm-.42)*2.4))*go)
    a["kick"] = 0. if e.kick or s.drop else a["kick"]+db
    a["clap"] = 0. if e.snap else a["clap"]+db
    if e.snap:
        a["cross"] ^= 1
    a["held"] += db
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.19 and a["held"]>.32):
        a.update(hook=(a["hook"]+(-1 if reverse else 1))%4,held=0.,pitch=h.pitch)
    strike = max(np.exp(-a["held"]/.44),.68*h.level)
    a["blink"] += db
    if f.pad["blink"].pressed or (e.beat and n%16==15 and watch>.5):
        a["blink"] = 0.
    lid = max(0.,1-abs(1-2.6*a["blink"]))
    a["tension"] += (e.rumble-a["tension"])*(1-np.exp(-db/.14))
    low = a["tension"]
    aim = (a["pitch"]-.5)*.56 if stage in (1,3) else .08*np.sin(t*.39)
    a["gaze"] += (aim-a["gaze"])*(1-np.exp(-db/.25))
    # One revolution adds one course. The order reverses every two
    # bars, with the two sticks winding together in the answering bars.
    loose = f.pad["unwind"].held
    if not f.freeze:
        a["turns"] += db*(.43+.59*go+.28*e.lift)*(1-watch)
    spindle = a["turns"]
    if watch>.62:
        goal = 1.
    elif loose or s.calm>5:
        goal = .28+.1*h.held
    else:
        course = int(spindle//4)%8
        goal = .48+.065*(course if int(spindle//32)%2==0 else 7-course)
    a["wind"] += (goal-a["wind"])*(1-np.exp(-db/(.53 if goal>a["wind"] else 1.9)))
    front_arm = int(spindle)%4
    if reverse:
        front_arm = 3-front_arm
    k = a["kick"]
    throb = max(0.,1.-k*1.35)**2
    pull = max(0.,1-a["clap"]*1.46)
    width = (.098+.048*low)*f.knob["tension"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1.
    hat = max(0.,1-abs(phase-.52)*5.8)*min(1.,e.air*3)
    depth = .18+.82*go
    # Each kick pulls the lower courses through the centre. Bass bows
    # the upright arms. The little change in depth between rods makes
    # the strands cross over each other instead of sliding as one bar.
    for back,i in enumerate(a["faces"]):
        if back and watch<.62:
            continue
        arm = a["arm"][i]
        vertical = arm%2==1
        turn = (arm==front_arm) | ((arm==(front_arm+2)%4)&bool(pair))
        mirror = np.where((arm<2)^bool(pair),1.,-1.)
        gaze = a["gaze"]*np.where(vertical, .55, 1.)*mirror
        if back:
            gaze = -gaze
        r = abs(a["u"][i]-gaze)+a["offset"][i]*(1+.46*pull)
        pupil = (.055+.31*watch+.115*low*vertical+.08*throb*(~vertical))*f.knob["pupil"]
        pupil += watch*(.105*np.sin(t*1.46+arm*(1.57 if stage==2 else 0)))
        if a["ordinal"] and a["ordinal"]%2==0:
            pupil += .12*mirror*watch
        if stage==3:
            pupil += .13*(arm%2==pair)*e.crack
        pupil = np.clip(pupil*(1-lid),0,.57)
        d = r-pupil
        reach = a["wind"]+.14*turn+.16*throb*(~vertical)+.08*low
        # Let the thread grow on the working stick first. The other
        # three arms are still short until their turn on the spindle.
        reach -= (.30-.13*pair)*(~turn)*(1-watch)
        taut = np.clip((reach-r)*28,0,1)*np.clip(d*38,0,1)
        yarn = d*(3.55+stage*.41+watch*.65)+.15*mirror*pull+.13*back
        # Broad dyed yarn with a wine-coloured selvage and black between courses.
        stitch = abs(yarn-np.floor(yarn)-.38)
        weave = taut*(stitch<width+.072)
        strength = (.61+.29*go+.17*turn+.25*open_eye) if not back else (.26+.18*watch)*depth*(arm%2==pair)
        dye(rgb,i,c["wool"],weave*strength)
        dye(rgb,i,c["wine"],taut*(stitch>=width+.072)*(stitch<.248)*strength*.76)
        dye(rgb,i,c["knot"],(abs(d-.066)<.062)*(.44+.55*watch+.35*low)*(.42 if back else 1.))
        if back:
            continue
        # A loop slips over a different stick on each note. It stays
        # on that stick until another attack, even on long sustained tones.
        hook = (arm==a["hook"]) | ((arm==(a["hook"]^2)) & (watch>.42))
        edge = .09+.19*a["pitch"]+.13*(1-strike)
        loop = (abs(d-edge)<.085+.057*strike)*hook
        live = (abs(r-reach+.082)<.072)*turn*(1-watch)
        dye(rgb,i,c["raw"],(loop*(.39+.79*strike)+live*.64+
            (abs(d-.032)<.045)*watch*(.59+.31*throb))*s.hero_light)
        # Shock on the lower beam, folding back on the overhead in the reply.
        jog = abs(r-.76*min(1.,k*1.62))
        dye(rgb,i,c["knot"],(jog<.225)*(arm==(0 if pair else 2))*(1-watch)*max(0.,1-k)*go)
    # Crossed stick tips. The snare tightens one diagonal pair, then
    # the other. Hat picks out the tiny gap between the two wraps.
    i = a["tips"]
    side = (a["x"][i]*a["y"][i]>0)==bool(a["cross"])
    near = a["z"][i]>0
    tight = np.clip((a["wind"]-.49)*2.7,0,1)
    cross = a["diag"][i]
    dye(rgb,i,c["wool"],(side|(cross & (watch>.2)))*(.36*tight+.47*pull+.46*watch)*(1-lid)*(near | (watch>.7))*np.where(near,1.,.36))
    dye(rgb,i,c["raw"],((~side)&cross&near)*(.31*hat+.76*pull**2+.53*open_eye)*(1-lid))
    i = a["shafts"]
    z = a["z"][i]
    tip = (a["x"][i]*a["y"][i]>0)==bool(a["cross"])
    dart = abs(z-.85+min(1.,a["clap"]*1.52)*1.8)
    dye(rgb,i,c["knot"],(dart<.41)*tip*min(1.,pull*2.7)*depth)
    lash = (abs(z)<.12+.41*low) & (abs(z)>.075)
    dye(rgb,i,c["wine"],lash*depth*(.64+.29*low)*tip*(abs(a["x"][i])>.89))
    dye(rgb,i,c["raw"],(abs(abs(z)-.59)<.085)*hat*depth)
    rgb *= (.18+.82*min(1.,f.energy*3.3))*s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
