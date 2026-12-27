"""I See You Baby. Two jittery binocular lenses scan a khaki wall.
Every word snaps the focus back to a pair of hot pink hips below.
The hips knock a purple dent in a post and the glasses jump in sympathy.
On the bridges the view fogs up and bounces. First the two observers
move in lockstep, then they get the giggles and lose each other entirely.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "I See You Baby (Fatboy Slim Radio Edit) (feat. Gram'ma Funk)", "artist": "Groove Armada", "bpm": 130.03, "seconds": 241}
SWATCHES = {"brick": "#c29a36", "glass": "#d8fc47", "fog": "#fff9d8",
            "hot": "#ff007e", "peach": "#ff7943", "bruise": "#6c12ff"}
KNOBS = {"focus": Knob(1,.62,1.42), "wiggle": Knob(1,.35,1.55)}
PADS = {"double take": Pad("fire","glass"), "shake": Pad("hold","hot")}


def setup(cube):
    a = Place(cube)
    x,y,z = a.x,a.y,a.z
    # Unfold the top rail down each side. The binoculars can tip round
    # the top corners without leaving the crowd's side.
    side = np.sign(x)
    depth = np.isin(a.edge,(3,7,9,11)) & ~a.corner
    near = ~depth & (z>0)
    trace = np.where(cube.posts,side*(1.85-y),x)
    return dict(score=Score(),voice=Hero("voice",295,990),x=x,y=y,z=z,sign=side,
                trace=trace,face=np.flatnonzero(near),roof=np.flatnonzero(near & (y>0)),
                wall=np.flatnonzero(~near & ~depth),arms=np.flatnonzero(depth),
                post=cube.posts,grain=a.grain,
                t=0.,look=0.,kick=8.,clap=8.,word=8.,jolt=9.,bump=0,
                lock=0.,call=0,hand=1,bridge=False,wait=0.,party=99.,round=0,
                start=0,weight=0.,swing=0.,spread=.65,squat=-.9)


def put(rgb,i,col,w):
    j = np.flatnonzero(w>.008)
    if j.size:
        p,a = i[j],w[j].astype("f")
        for k in range(3):
            rgb[p,k] += col[k]*a


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",295,990),t=0.,look=0.,kick=8.,clap=8.,word=8.,jolt=9.,
                 bump=0,lock=0.,call=0,hand=1,bridge=False,wait=0.,party=99.,round=0,
                 start=0,weight=0.,swing=0.,spread=.65,squat=-.9)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["t"] += dt
    t = v["t"]
    # This radio edit has bridges and verses but no chorus tags. Let
    # the bridge come in on the drums. Also catch a return by ear.
    song = f.track
    bridge = bool(song and song.phrase and song.phrase.kind=="bridge")
    togo = 99.
    if song and song.next_phrase and song.next_phrase.kind=="bridge" and song.next_phrase_in is not None:
        togo = song.next_phrase_in/s.span
    if bridge and not v["bridge"]:
        v["wait"] = 2.
    v["bridge"] = bridge
    v["party"] += dt
    if s.drop or (v["wait"]>0 and (e.beat or e.kick) and f.energy>.1) or (e.drop and v["party"]>24):
        v.update(party=0.,round=v["round"]+1,wait=0.,start=e.beats)
    v["wait"] -= dt
    n = e.beats-v["start"]
    phase = float(f.audio.beat)%1 if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    beat = n+phase
    act = (n//32+v["round"])%4
    reverse = 1-2*(n//8%2)
    split = n//16%2
    if e.kick:
        v["bump"] = 1 if v["swing"]>0 else -1
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["jolt"] = 0. if f.pad["double take"].pressed else v["jolt"]+dt
    v["word"] += dt
    if h.note:
        v.update(word=0.,call=v["call"]+1,hand=-v["hand"])
    v["lock"] = max(h.shine,np.exp(-v["word"]/.68))
    v["weight"] += (e.rumble-v["weight"])*(1-np.exp(-dt/.18))
    weight = v["weight"]
    word = max(h.level,np.exp(-v["word"]/.35))
    kick,clap = v["kick"],v["clap"]
    steam = min(1.,max(0.,(16-v["party"])/6))
    wild = max(steam,float(f.pad["shake"].held))
    go = max(s.drive,wild)
    live = min(1.,.14+3*f.energy)
    # The downbeat sits on one hip. The bass pushes the other one out.
    # Every eight beats trade the lead foot. Every sixteen change the step.
    step = np.cos(np.pi*beat)*reverse
    knock = np.exp(-clap*3)*np.sin(12*clap)
    roll = np.pi*beat/2
    dx = .42*np.tanh(2.7*step)
    dy = -.88+.20*e.thump
    gap = .58+.21*weight
    if act==1:
        dx,dy = .42*np.sin(roll),-.61+.34*np.cos(roll)
    elif act==2:
        gap = .36+.64*abs(step)
        dx *= .38
    elif act==3:
        dy = -.91+.72*max(0.,np.sin(roll*.5))
    if split:
        dy += .18*abs(step)
    dx = dx*(1-.64*wild)+wild*.29*np.sin(phase*4*np.pi)
    dx = (dx+.15*knock)*f.knob["wiggle"]*(.38+.62*go)
    for key,goal,tau in (("swing",dx,.08),("spread",gap,.13),("squat",dy,.14)):
        v[key] += (goal-v[key])*(1-np.exp(-dt/tau))
    sway,apart,up = v["swing"],v["spread"],v["squat"]
    # A brick wall glimpsed between the lenses. A clap knocks a chunk
    # of the wall sideways and the back of the van rocks on the kick.
    i = v["wall"]
    brick = (v["y"][i]*2.75+v["x"][i]*1.35+.38*(n%2)+.2*knock)%1
    put(rgb,i,c["brick"],(brick<.15)*(v["sign"][i]==reverse)*(.26+.41*weight))
    i = v["arms"]
    z = v["z"][i]
    side = v["sign"][i]
    put(rgb,i,c["bruise"],(abs(z-1+kick*2)<.29)*((side==v["bump"]) | (wild>.5))*go)
    glint = min(1.,e.air*3)*max(0.,1-abs(phase-.5)*5.)
    put(rgb,i,c["glass"],(abs(z-.44*reverse)<.20)*(v["y"][i]>0)*glint)
    if steam:
        put(rgb,i,c["hot"],(abs(z+.6*step)<.41)*steam)
    # Pink target. A hard dark cleft keeps the two hemispheres distinct.
    i = v["face"]
    x,y = v["x"][i],v["y"][i]
    mid = x-sway
    d = np.hypot(abs(mid)-apart,y-up)
    size = .40+.16*weight+.13*wild
    hip = np.clip((size-d)*21,0,1)*np.clip((abs(mid)-.14)*28,0,1)*(y<.34)
    pop = np.clip((.29-abs(y+.8-1.66*kick))*10,0,1)
    dent = v["post"][i] & ((v["sign"][i]==v["bump"]) | (wild>.4))
    put(rgb,i,c["bruise"],(1-hip)*dent*(.08+.84*pop+.21*wild)*go)
    put(rgb,i,c["hot"],hip*(.68+.26*e.thump+.17*wild))
    put(rgb,i,c["peach"],hip*(d<.34)*(.32+.44*e.crack))
    # The snare snaps the camera strap tight on the opposite post.
    strap = v["post"][i] & (v["sign"][i]!=v["bump"])
    put(rgb,i,c["brick"],strap*(abs(y-.72+1.6*clap)<.27)*go*(1-hip))
    rgb *= s.light*(.22+.78*min(1.,max(0.,togo/7)))
    # Pan, miss, snap back. A syllable widens the pupils, the wayward
    # second observer keeps moving for another half step after the first.
    pan = .91*np.sin(t*.58)+.16*np.sin(t*1.37)
    seek = pan*(1-v["lock"])+sway*v["lock"]
    if act==2:
        seek += .43*reverse*np.sin(roll*.5)
    if act==3:
        seek = .74*reverse+.31*seek
    if v["jolt"]<2:
        seek = .89*np.sin(2*np.pi*v["jolt"])
    v["look"] += (seek-v["look"])*(1-np.exp(-dt/(.095 if word>.5 else .36)))
    i = v["roof"]
    q = v["trace"][i]-v["look"]
    shake = .16*knock+wild*.23*np.sin(2*np.pi*phase)
    pupil = .48+shake+.08*weight
    if v["round"]%2==0 and split:
        pupil += .16*np.sin(roll)
    pupil = max(.405,pupil)
    lens = abs(q)-pupil
    radius = min(pupil-.105,(.22+.10*word+.12*wild)*f.knob["focus"])
    rim = abs(lens)
    inside = rim<radius
    rgb[i] *= np.where(inside,.05,1.)[:,None]
    put(rgb,i,c["glass"],inside*(rim>radius-.12)*(.65+.37*word))
    put(rgb,i,c["brick"],inside*(rim<=radius-.12)*(.19+.17*weight))
    put(rgb,i,c["fog"],inside*wild*(.34+.51*v["grain"][i]))
    iris = abs(lens*np.sign(q)-.09*v["hand"])
    put(rgb,i,c["fog"],inside*(iris<.045+.08*word)*(.43+.64*word))
    put(rgb,i,c["hot"],(abs(q)<.037)*(.31+.48*word))
    rgb *= live*s.hero_light*(.31+.69*min(1.,max(0.,togo/7)))
