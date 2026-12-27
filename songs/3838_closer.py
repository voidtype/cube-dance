"""Slam the Door. A lime hydraulic arm judders against a violet return spring.
Each stab folds the elbow, the bass loads the spring, then the latch catches and
the frame flies backwards off its hinges. Rehung on the wrong side the next
time, then upside down, sending the shock back through the floor."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Slam the Door", "artist":"Zedd", "bpm":130.0, "seconds":281}
SWATCHES = {"ram":"#aeff00", "coil":"#6e08ff", "catch":"#efffc5", "case":"#4510bd"}
KNOBS = {"torque":Knob(1,.4,1.55), "recoil":Knob(1,.15,1.8)}
PADS = {"slam":Pad("fire","ram"), "rehang":Pad("toggle","coil")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    i = np.flatnonzero(z>.76)
    j = np.flatnonzero(abs(z)<=.76)
    rear = np.flatnonzero((z<-.77)&(abs(x)+abs(y)>1.58))
    return dict(hero=Hero("lead",340,960),score=Score(),i=i,j=j,rear=rear,
                x=x[i], y=y[i], post=cube.posts[i], outside=z[i]>.92,
                depth=(.78-z[j])/1.56, left=x[j]<0, upper=y[j]>0,
                pair=x[rear]*y[rear]>0, t=0.,arm=.46,vel=0.,target=.55,
                age=9.,pitch=.5,slam=90.,k=9.,a=9.,flip=1,
                load=.0, first=0, drop=0, knock=0, old=0.,memory=np.zeros((cube.n,3),np.float32))


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st['memory'].fill(0.)
        st.update(hero=Hero("lead",340,960),arm=.46,vel=0.,age=9.,slam=90.,k=9.,a=9.,
                  first=0,drop=0,knock=0,load=0.,old=0.)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["t"] += dt
    t = st["t"]
    if s.drop:
        st.update(first=e.beats,drop=s.drops)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            st["drop"] = sum(q.kind=="chorus" and (not m or seq[m-1].kind!="chorus")
                             for m,q in enumerate(seq) if q.time <= (f.track.elapsed or 0)+.16*s.span) or s.drops
    if s.drop or f.pad["slam"].pressed:
        st.update(slam=0.,arm=1.,vel=-.5,knock=0)
    else:
        st["slam"] += dt
    slam = st["slam"]
    blast = min(1.,max(0.,(10-slam)/2))
    go = max(s.drive,blast)
    n = e.beats-st["first"]
    act = (s.scene+st["drop"])%3
    cross = n//8%2
    switch = (st["drop"]==2) ^ bool(n//16%2) ^ f.pad["rehang"].active
    upside = (st["drop"]>=3) ^ (s.scene%3==2)
    st["k"] = 0. if e.kick or s.drop else st["k"]+dt
    st["a"] = 0. if e.snap else st["a"]+dt
    k,a = st["k"],st["a"]
    if e.snap:
        st["flip"] *= -1
    st["age"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.17 and st["age"]>.22):
        st["knock"] += 1
        st.update(age=0.,pitch=h.pitch)
        st["target"] = .2+.53*h.pitch+.20*(st["knock"]%2)
        st["vel"] = 1.8 if st["knock"]%2 else -1.8
    age = st["age"]
    note = max(h.level,np.exp(-age/.39))
    st["load"] += (max(e.rumble,f.audio.bass)-st["load"])*(1-np.exp(-dt/.11))
    load = min(1.,st["load"]*f.knob["torque"])
    # Fold almost flat as the room goes quiet, then let the piston hit the stop.
    aim = .33+.14*np.sin(.57*t)+.28*go+.20*load
    aim += (st["target"]-aim)*max(note,np.exp(-age/1.6))
    if s.togo<8:
        aim *= .16+.84*max(0.,s.togo/8)
    if slam<.67:
        aim = 1.
    recoil = f.knob["recoil"]
    steps = 1+int(dt/.035)
    step = dt/steps
    for _ in range(steps):
        st["vel"] += step*(102*(aim-st["arm"])-(17-5*recoil)*st["vel"])
        st["arm"] += step*st["vel"]
    arm = min(1.,max(.06,st["arm"]))
    i = st["i"]
    x = (-st["x"] if switch else st["x"])
    y = (-st["y"] if upside else st["y"])
    post,outer = st["post"],st["outside"]
    hinge,lock = post&(x<0),post&(x>0)
    lintel,sill = ~post&(y>0),~post&(y<=0)
    # A slotted return spring on the hinge. A snare rings the divided latch opposite.
    turn = (y+.79)*(.5+.58*load)+.11*outer
    turns = turn*(4 if act==1 else 3)+.22*np.sin(1.57*t)+.32*e.thump
    wire = abs(turns-np.rint(turns)) < .21+.09*blast
    coil = hinge & wire & (y>.24-.86*load-.31*go)
    face = (coil*(.52+.49*load))[:,None]*c["coil"]
    # The lock has a pair of jaws. Each snare throws them apart.
    sign = st["flip"]*(1-2*cross)
    bias = .19*sign+.08*np.sin(t*.75)
    gap = .14+.50*np.exp(-a/.53)
    jaws = abs(abs(y-bias)-gap)
    face += (lock*(jaws<.135+.09*blast)*(.52+.34*go))[:,None]*c["ram"]
    face += (lock*(jaws<.064)*np.exp(-a/.55))[:,None]*c["catch"]
    if blast:
        face += ((hinge|lock)*~outer*blast*(.55+.30*load))[:,None]*c["coil"]
    # Boot across the sill. The rubber strip buckles away on each kick.
    kick = min(1.,k*1.46)
    toe = abs(x) if act==0 else .5+.5*x*sign
    shoe = abs(toe-(kick if cross else 1-kick))
    face += (sill*(shoe<.22+.09*blast)*(.29+.71*go))[:,None]*c["coil"]
    face += (sill*(shoe<.13)*max(0.,1-k)*go)[:,None]*c["coil"]
    # Shock leaves the front in one piece, travelling down the four depth rails.
    # Then a pair on every thump, with the other pair answering on the clap.
    j,z = st["j"],st["depth"]
    pair = st["left"]^st["upper"] if act==2 else st["upper"]
    travel = np.where(pair==bool(cross),k,a)
    wave = 1.45*travel-z
    if slam<1.:
        wave = slam*1.6-z
    bars = (wave>-.08)&(wave<.14+.13*blast)
    beams = (bars*(.20+.58*go))[:,None]*c["coil"]
    beams += ((abs(wave)<.064)*go)[:,None]*c["ram"]
    if blast or s.storm>.62:
        back = abs(z-(.23+.55*load))
        beams += ((back<.10+.05*blast)*(.33+.58*blast))[:,None]*c["coil"]
        rgb[st["rear"]] = ((st["pair"]==bool((n//2)%2))*(.17+.40*blast))[:,None]*c["ram"]
    rgb[j] = beams
    shade = s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    rgb *= shade
    face *= shade
    # Two links hinged together. The pale elbow jumps on every lead attack.
    end = -1+2*arm
    elbow = -.98+1.04*arm+.15*np.sin(t*.78)
    head = abs(x-end)
    pin = abs(x-elbow)
    armature = lintel & (x<end) & (pin>.12) & (head>.1)
    hero = s.hero_light
    face += (armature*(x<elbow)*hero*(.70+.35*note))[:,None]*c["ram"]
    face += (armature*(x>=elbow)*hero*(.72+.34*note))[:,None]*c["coil"]
    face += (lintel*((pin<.071)|(head<.085+.05*note))*hero*(.6+.56*note))[:,None]*c["catch"]
    face += (lintel*(x>end+.22)*outer*e.air*.66*shade)[:,None]*c["case"]
    if blast:
        # The dislodged frame shivers against the jamb.
        strike = abs(y-.71*np.cos(slam*np.pi*1.5))
        face += ((post&(strike<.21*recoil) | (sill&outer&(shoe>.22)))*blast*shade*.87)[:,None]*c["ram"]
    rgb[i] = face
    # A moving shoe can hit an entire corner at once. Level out that jump
    # without trailing the arm or softening the impact of the door.
    light = float(rgb.sum())/rgb.size
    if s.drop or not st["old"]:
        st["old"] = light
    st["old"] += (light-st["old"])*(1-np.exp(-dt/.65))
    gain = min(1.18,max(.63,(st["old"]+.006)/(light+.006)))
    rgb *= gain*min(1.,f.energy*4)
    after = st['memory']
    after += (rgb-after)*(1-np.exp(-dt/(.035 if slam<.25 else .104)))
    rgb[:] = after
