"""Woman. The riff jerks a copper forelock across the brow of a headbanger.
Long split ends swing from one shoulder to the other over the valves in the amp.
The first toss goes over the roof and three more heads follow, a fraction late.
They take turns ducking, then on the last drop they whip in contrary motion,
flinging golden sweat out from the temples. In the lull the hair hangs loose."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Woman - Mstrkrft Remix", "artist": "Wolfmother", "bpm": 133.0, "seconds": 209}
SWATCHES = {"mane": "#c02d0b", "copper": "#ff6815", "sweat": "#ffda69",
            "glint": "#fff5cd", "valve": "#ff073e"}
KNOBS = {"Swing": Knob(1, .2, 1.6), "Length": Knob(1, .55, 1.4)}
PADS = {"Toss": Pad("fire", "sweat"), "Encore": Pad("hold", "copper")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    lane = np.empty(cube.n, np.float32)
    for run in cube.runs:
        lane[run] = cube.rng.uniform(-1, 1)
    post = np.flatnonzero(cube.posts | cube.corners & (y>0))
    top = np.flatnonzero(cube.rails & (y>0))
    low = np.flatnonzero(cube.rails & (y<0))
    # One lock on each truss strip. Adjacent heads share shoulders.
    face = np.where(abs(x)<abs(z), x, z)
    depth = (abs(x)>abs(z))
    delay = np.where(z>0, 0., np.where(x>0,.22,.39)).astype(np.float32)
    return dict(h=Hero("lead",605,1350), s=Score(), x=x, y=y, z=z, lane=lane,
                post=post, top=top, low=low, u=face, depth=depth, delay=delay,
                wire=cube.diagonals, time=0., jab=9., hit=9., kick=9., toss=99.,
                side=1, pitch=.5, start=0, sway=0., group=0., count=0,
                fall=.5-.5*y[post], shade=np.where(z<-.77,.56,1.).astype(np.float32),
                corners=cube.corners[post], diagonals=cube.diagonals[post])


def paint(rgb, i, col, strength):
    lit = np.flatnonzero(strength>.025)
    if lit.size:
        dest, amp = i[lit], strength[lit].astype(np.float32)
        for k in range(3):
            rgb[dest,k] += col[k]*amp


def render(f, rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(time=0., jab=9., hit=9., kick=9., toss=99., start=0, sway=0.,
                  group=0., count=0, lean=0., h=Hero("lead",605,1350))
    h = st["h"]
    s = st["s"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    if s.drop:
        st["start"] = e.beats
        st["count"] += 1
    n = e.beats-st["start"]
    step = n//8%2
    act = s.scene%4
    fast = (n//16%2 and act!=2) or f.pad["Encore"].held
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["hit"] = 0. if e.snap else st["hit"]+b
    st["jab"] += b
    if h.note or h.on and abs(h.pitch-st["pitch"])>.21 and st["jab"]>.23:
        st.update(jab=0., pitch=h.pitch, side=-st["side"])
    attack = np.exp(-st["jab"]/.38)
    go = max(s.drive, float(f.pad["Encore"].held))
    burst = max(0.,min(1.,(10-s.since)/2))
    if s.drop or f.pad["Toss"].pressed or (e.beat and go>.6 and n%16==14):
        st["toss"] = 0.
    else:
        st["toss"] += b
    flip = max(0.,1.-abs(st["toss"]-.67)/1.14)
    group = max(burst, s.storm*go, float(f.pad["Encore"].held))
    st["group"] += (group-st["group"])*(1-np.exp(-b/.5))
    choir = max(st["group"],burst)
    # Swing from the roots first. The tips lag, overtake and come to rest last.
    if e.beat:
        st["sway"] = (1 if (n//(1 if fast else 2))%2 else -1)
    target = st["sway"]*go + .18*np.sin(st["time"]*.62)*(1-go)
    st["lean"] = st.get("lean",0.)+(target-st.get("lean",0.))*(1-np.exp(-b/.37))
    lean = st["lean"]*f.knob["Swing"]
    kick, slap = st["kick"],st["hit"]
    # The amp. The bass heats more pairs of valves, the kick drives their
    # two red banks outwards, leaving a thin filament in each glass tube.
    i = st["low"]
    u = st["u"][i]
    bank = np.abs(u) if not step else .85-np.abs(u)
    heat = (bank*3.4-.26*e.rumble)
    tube = np.abs(heat-np.rint(heat))
    depth = np.where(st["z"][i]>.72,1.,.05+.42*burst*(st["depth"][i]))
    on = (tube<.08+.12*e.rumble)*(bank<.27+.63*e.rumble)
    paint(rgb,i,c["valve"],on*depth*(.27+.58*e.rumble))
    shock = abs(bank-1.24*kick)
    paint(rgb,i,c["copper"],(shock<.21)*max(0.,1-kick)*depth*go*1.35)
    # Four split curtains. At the snare the ragged ends scatter off the lock.
    i = st["post"]
    x,z,l = st["x"][i],st["z"][i],st["lane"][i]
    rear = z<0
    fall = st["fall"]
    swing = lean*np.sign(x)
    lag = st["delay"][i]
    if act==1 or st["count"]>=3:
        swing = np.where(rear,-swing,swing)
    curl = .065*np.sin(l*5+fall*4-st["time"]*2.7+lag*9)
    raised = np.clip(1.-abs(st["toss"]-.67-lag)/1.14,0,1)
    length = (.47+.29*swing+.11*l+curl+.11*e.rumble+.14*burst)*f.knob["Length"]
    end = np.clip(length*(1-.91*raised),.04,.97)-fall
    answer = np.where((x>0)==bool(step),.56,.04)
    power = np.where(rear,choir*answer,1.)
    power *= ~st["corners"] | st["diagonals"] | (x*lean>0) | (burst>.1)
    power *= ~rear | (l>.04) | (burst>.1)
    lock = np.clip(end*26,0,1)*power*(.55+.38*go+.26*burst)
    paint(rgb,i,c["mane"],lock*(1+.35*l))
    paint(rgb,i,c["copper"],lock*((end<.105)+.48*(l>.45)))
    spray = np.abs(fall-(.07+slap*(.87+.4*l)))
    paint(rgb,i,c["sweat"],(spray<.076)*(l>-.45)*max(0.,1-slap)*power*go)
    # A picked note shines down the leading lock, holds on the fringe.
    glint = abs(fall-(.06+.73*st["jab"]))
    paint(rgb,i,c["glint"],(glint<.11)*(x*st["side"]>0)*(z>0)*max(0.,1-st["jab"])*s.hero_light)
    rgb *= s.light
    i = st["top"]
    u = st["u"][i]
    side = st["depth"][i]
    brow = (~side)&(st["z"][i]>0)
    # On the toss the hair flies from the crowd to the back and unrolls again.
    t = st["toss"]
    arc = np.clip(t*1.3,0,1)-np.clip((t-.87)*1.15,0,1)
    fly = abs(u-1+2*arc-.16*st["lane"][i])
    paint(rgb,i,c["copper"],side*(fly<.63)*min(1.,flip*3)*s.light)
    paint(rgb,i,c["sweat"],side*(fly<.14)*min(1.,flip*3)*s.light)
    if slap<1:
        beads = abs(u-.9+slap*(1.95+.46*st["lane"][i]))
        paint(rgb,i,c["sweat"],side*(beads<.15)*go*(1-slap)*s.light)
    centre = .28*lean+.38*st["side"]*(.35+st["pitch"])*(.58+.42*attack)
    fringe = abs(u-centre+.1*st["lane"][i])
    reply = side & ((st["x"][i]>0)==bool(step))
    part = np.where(brow,1.,np.where(reply,.46,.04)*choir)
    if burst>.1:
        part = np.maximum(part, .55*burst*(~brow)*(np.abs(u)<.38))
    paint(rgb,i,c["mane"],(fringe<.38+.12*go)*part*(.77+.24*burst)*s.light)
    paint(rgb,i,c["sweat"],(fringe<.22+.12*h.level)*part*(.48+.49*h.shine)*s.hero_light)
    paint(rgb,i,c["glint"],(fringe<.15)*brow*attack*s.hero_light)
    # The rest of the band alternates with the front, a narrow answer in the distance.
    rgb *= st["shade"][:,None]
    rgb *= (.19+.81*min(1.,s.togo/8))*(1+.29*burst)*min(1.,.23+3*f.energy)
