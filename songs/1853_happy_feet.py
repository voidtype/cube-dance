"""Itsok2behapp-e. Two holes in a bedsheet blink nervously on the lintel.
The hem taps first, then two tangerine socks betray the ghost. The drop
spins the face round to the back while the feet kick out under the sheet.
Each return teaches it a new step, from a heel click to a jumping split.
In the break the ghost goes back to practising its tiny boo."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Itsok2behapp-e", "artist": "Rockwell/Sam Binga/Hyroglifics", "bpm": 170.0, "seconds": 325}
SWATCHES = {"linen": "#e9e4ff", "shade": "#6241d9", "toe": "#ff5100", "stripe": "#ff8310"}
KNOBS = {"eyes": Knob(1.,.6,1.6), "kicks": Knob(1.,.5,1.45)}
PADS = {"boo": Pad("fire","linen"), "split": Pad("fire","toe")}


def setup(cube):
    x,y,z = cube.xyz.T
    # Distances along the top square from the centre of the face.
    a = np.maximum(abs(x),abs(z))
    u = np.where(z>=abs(x),x, np.where(x>=abs(z),2*a-z,
                 np.where(z<=-abs(x),4*a-x,6*a+z)))/a
    head = np.flatnonzero((y>=.99) & ~cube.posts)
    feet = np.flatnonzero((y<=-.99) & ~cube.posts)
    legs = np.flatnonzero(cube.posts)
    return dict(score=Score(), hero=Hero("lead",300,905), head=head,
                u=u[head].astype(np.float32), hem=(y[head]<1.16),
                fringe=cube.diagonals[head], front=z[head]>.97,
                legs=legs,Y=y[legs], side=np.sign(x[legs]), rear=z[legs]<0.,
                inner=abs(x[legs])<1.15, feet=feet, floor=u[feet].astype(np.float32),
                rib=cube.diagonals[feet], high=y[feet]>-1.15,
                t=0., kick=9., clap=9., boo=9., toes=9., step=1, part=0,
                note=9., pitch=.5, look=0., turn=0., start=0, bass=0., hops=0, lean=0., weight=0., glint=0.)


def wrap(d):
    return d-8.*np.rint(d*.125)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9., clap=9., boo=9., toes=9., start=0, note=9., part=0,
                 pitch=.5, turn=0., bass=0., hops=0, lean=0., weight=0., glint=0., hero=Hero("lead",300,905))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    t = v["t"]
    for name in ("kick","clap","boo","note","toes"):
        v[name] += b
    if s.drop:
        v.update(start=e.beats, part=s.drops, toes=0., hops=0, turn=0.)
        if f.track and f.track.phrase:
            v["part"] = 1+sum(p.kind=="chorus" and f.track.phrases[k+1].kind!="chorus"
                              and f.track.phrases[k+1].time<(f.track.elapsed or 0)
                              for k,p in enumerate(f.track.phrases[:-1]))
    n = e.beats-v["start"]
    act = (s.scene+v["part"])%4
    if e.kick or s.drop:
        v.update(kick=0.,hops=v["hops"]+1)
        v["step"] = ((1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1),(-1,1,-1,1))[act][v["hops"]%4]
    if e.snap:
        v["clap"] = 0.
    if f.pad["split"].pressed:
        v.update(toes=0.,kick=0.)
    if h.note or (h.on and v["note"]>.28 and abs(h.pitch-v["pitch"])>.16):
        v.update(note=0.,pitch=h.pitch)
        if v["boo"]>7.5 and s.drive<.48:
            v["boo"] = 0.
    if f.pad["boo"].pressed:
        v["boo"] = 0.
    note = max(.56*h.level,np.exp(-v["note"]/.44))
    shout = np.exp(-v["boo"]/.8)
    burst = min(1.,max(0.,(10.-s.since)/2.))
    drive = max(s.drive,burst)
    v["weight"] += (drive-v["weight"])*(1-np.exp(-b/.6))
    dance = max(burst,v["weight"]*(1. if v["part"] else .37))
    v["glint"] += (note-v["glint"])*(1.-np.exp(-b/.26))
    v["bass"] += (e.rumble-v["bass"])*(1.-np.exp(-b/.19))
    bass = v["bass"]
    step = v["step"]*(1 if n//8%2 else -1)
    kick = min(1.,v["kick"])
    flick = np.sin(np.pi*np.sqrt(kick))**2
    clap = np.exp(-v["clap"]/.44)
    both = v["toes"]<1.65 or (act==2 and n%4==3)
    # Accelerate out of a shuffle, face backwards for half a beat, come
    # back round. Later the feet stay put while the eyes overshoot.
    spin = lean = 0.
    if s.since<3.:
        p = min(1.,s.since/3.)
        spin = (1 if v["part"]%2 else -1)*8*(p+.084*np.sin(2*np.pi*p))
    elif dance>.5 and n%16>=14:
        lean = 1.14*np.sin(np.pi*(n%16-14+min(1.,f.audio.beat))/2)*(1 if n//16%2 else -1)
    v["lean"] += (lean-v["lean"])*(1-np.exp(-b/.37))
    spin += v["lean"]
    aim = (.34*np.sin(.35*t) if dance<.45 else .21*step)+.33*(v["pitch"]-.5)
    v["look"] += (aim-v["look"])*(1-np.exp(-b/.4))
    v["turn"] += b*(.48+.64*bass+.81*clap)*dance*(1 if n//16%2 else -1)
    # The top of the sheet stays continuous above the holes. The eyes
    # widen on every peep and pinch shut on the sharpest backbeats.
    i = v["head"]
    u = wrap(v["u"]-spin-v["look"])
    eyes = abs(abs(u)-(.26+.06*shout))
    aperture = (.086+.064*note+.06*shout)*f.knob["eyes"]
    blink = (v["clap"]<.14 and n%4==1)
    hole = (eyes<aperture) & (v["hem"] | (eyes<.70*aperture)) & (not blink)
    face = (abs(u)<(.76+.31*dance+.31*shout)) & ~hole
    rim = (abs(u)<1.31+.17*bass) & ~face & ~hole
    crown = face & (~v["fringe"] | (burst>.2))
    fold = .47+.26*np.cos(6*u+t*.83)
    cap = crown*(.40+.16*dance+.21*v["glint"]+.29*burst+.5*shout)
    cap *= np.where(v["front"],1.,.6)
    rgb[i] = cap[:,None]*c["linen"]+(rim*fold)[:,None]*c["shade"]
    # When the eyes are away the skirt flies up across the front.
    billow = v["front"] & (abs(u)>1.45) & (np.cos(5*v["u"]-v["turn"]*3)>-.28)
    rgb[i[billow]] += c["shade"]*(.34+.58*dance)
    # Accordion pleats. The bass pulls one side of the sheet low. The
    # snare travels up it as a reversed fold, lifting the opposite side.
    i,Y,side = v["legs"],v["Y"],v["side"]
    leg = (side==step) | both
    offset = v["inner"]*.29 + side*np.sin(t*.75)*.24
    arch = np.sin(v["turn"]*2.+side*1.3+offset)
    hem = .25 + .39*arch*dance-.46*bass + .3*leg*flick + .22*clap
    fall = Y-hem
    pleat = np.cos(7.*fall+offset*6+.62*t)
    back = np.where(v["rear"],.27*dance*(~v["inner"]),1.)
    shade = (fall>0)*(.36+.25*pleat+.23*burst)*back
    lace = ((abs(fall)<.105) | ((pleat>.55)&(fall>.2))) * back
    ripple = abs(Y+1.2-2.75*v["clap"]+side*.26)<.32
    linen = np.maximum(lace*(.4+.24*dance),ripple*back*(.33+.33*drive))
    # Knee-high socks, two bands of gold. The trailing foot barely
    # clears the floor before the first chorus.
    height = (.2+.21*bass+leg*(.08+.95*flick)*f.knob["kicks"])*(.25+.86*dance)
    above = height-(Y+1)
    sock = (above>0) & ~v["rear"] & (fall<0)
    band = ((above<.08) | (abs(above-.19)<.05)) & sock
    rgb[i] = (shade[:,None]*c["shade"]+linen[:,None]*c["linen"]+
              (sock & ~band)[:,None]*c["toe"]+band[:,None]*c["stripe"])
    # Both feet pivot about the heels. In the split the toes kick down
    # the sides, in a heel click they shoot inwards until the tips touch.
    i,q = v["feet"],wrap(v["floor"])
    leg = (q*step>0) | both
    reach = (.24+.25*bass+.38*leg*flick)*f.knob["kicks"]
    heel = .88-.18*leg*flick
    if both or act==3:
        heel += .61*flick
    if act==1:
        heel -= .31*flick
    toe = abs(abs(q)-heel)
    tap = (.20+.51*dance+.15*leg*(1-kick)+.23*burst)
    sock = (toe<reach) & (~v["rib"] | (burst>.5))
    welt = sock & ((toe>reach-.1) | (v["high"] & (toe<.18)))
    rgb[i] = ((sock & ~welt)*tap)[:,None]*c["toe"] + (welt*tap)[:,None]*c["stripe"]
    sweep = abs(wrap(q-v["turn"]))<(.38+.66*bass)
    rgb[i[sweep & ~sock]] += c["shade"]*(.34+.62*e.air)*dance
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # Each bright syllable catches the inside rim of both eyeholes.
    rim = (eyes>=aperture) & (eyes<aperture+.10) & face
    rgb[v["head"][rim]] += c["linen"]*note*.71*s.hero_light
    rgb *= min(1.,.26+3*f.energy)
