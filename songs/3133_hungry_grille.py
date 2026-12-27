"""A Car That Cranks. A sickly pair of pop-up lights refuse to open together.
Each grind turns the grille another tooth. When the engine catches a blood-red grin
rips up both cheeks, with a row of biting ivory teeth. It winks and spits exhaust.
Next it eats its own bonnet, then the whole jaw unhinges and rocks from side to side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"A Car That Cranks", "artist":"Posij", "bpm":171.99, "seconds":204}
SWATCHES = {"paint":"#e20913", "lip":"#ff3109", "lamp":"#bbff04",
            "tooth":"#ffefbb", "rust":"#8c071b"}
KNOBS = {"bite":Knob(1.,.35,1.55), "squint":Knob(.5,0.,1.)}
PADS = {"snarl":Pad("hold","lamp"), "backfire":Pad("fire","lip")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    def parts(i):
        return np.flatnonzero(i), x[i], y[i], z[i]
    return dict(score=Score(), engine=Hero("bass",53,240), bark=Hero("stab",350,960),
                brow=parts((z>.80)&(y>.8)),
                chin=parts((z>.80)&(y<-.8)),
                jaw=parts((z>.80)&(np.abs(y)<=.8)),
                pipes=parts((np.abs(z)<=.80)&cube.rails),
                rear=parts((z<-.80)&(np.abs(x)>.80)),
                kick=9., snare=9., rev=9., bang=9., side=1, clock=0., roll=0.,
                shift=0., tooth=0., start=0, act=0, look=1, rpm=0.)


def add(rgb,i,colour,weight):
    use = np.flatnonzero(weight>.01)
    if use.size:
        j = i[use]
        v = weight[use].astype(np.float32)
        for k in range(3):
            rgb[j,k] += colour[k]*v


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=9.,snare=9.,rev=9.,bang=9.,roll=0.,shift=0.,tooth=0.,
                 start=0,act=0,rpm=0.,engine=Hero("bass",53,240),bark=Hero("stab",350,960))
    h = v["engine"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    bark = v["bark"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,act=s.drops,roll=0.)
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.12)
    n = e.beats-v["start"]
    v["clock"] += b
    t = v["clock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snare"] = 0. if e.snap else v["snare"]+b
    v["bang"] = 0. if e.snap or f.pad["backfire"].pressed or s.drop else v["bang"]+b
    if e.kick:
        v["side"] *= -1
    if bark.note:
        v["look"] *= -1
    v["rev"] += b
    if h.note or (v["rev"]>.29 and h.on and abs(h.pitch-v["rpm"])>.19):
        v.update(rev=0.,rpm=h.pitch)
        v["shift"] += (1 if n//8%2 else -1)*(.47+h.pitch)
    v["tooth"] += (v["shift"]-v["tooth"])*(1-np.exp(-b/.085))
    start = min(1.,max(0.,(10-s.since)/2))
    go = max(start,s.drive)
    awake = max(start, float(f.pad["snarl"].held), s.storm if v["act"] else 0.)
    third = v["act"]>=3
    bite = min(1.,f.knob["bite"]*(.65*h.level+.55*np.exp(-v["rev"]/.36)))
    jump = np.exp(-v["kick"]/.46)
    snort = np.exp(-v["snare"]/.52)
    v["roll"] += b*(.05+go*(.28+.89*h.level))
    turn = v["roll"]
    power = min(1.,.25+3*f.energy)
    shade = .19+.81*max(0.,min(1.,s.togo/8))
    # Two banks of exhaust. A cracking snare blows a double ring through the pipes.
    i,x,y,z = v["pipes"]
    d = (.8-z)*.625
    hot = (y<0) | (awake>.55)
    ring = d-1.15*v["bang"]+.14*(x*v["side"]>0)
    add(rgb,i,c["lip"],((abs(ring)<.17)|(abs(ring+.36)<.07))*hot*(.93-.45*d))
    tread = (2*d-turn+.5*(x<0))%1
    add(rgb,i,c["paint"],(tread<.24+.13*e.rumble)*(y<0)*(.25+.46*go))
    add(rgb,i,c["rust"],(tread>.72)*(y>0)*go)
    i,x,y,z = v["rear"]
    spit = abs(y+.89-1.75*v["bang"])
    add(rgb,i,c["paint"],(spit<.27)*(.48+.45*go))
    add(rgb,i,c["lip"],(abs(y+.78-.46*jump)<.16+.12*e.rumble)*go)
    rgb *= s.light*shade
    # The lamps try to pop up. One lid is always a fraction late, until ignition.
    i,x,y,z = v["brow"]
    side = np.sign(x)
    lag = (side==v["look"])
    wink = .5+.5*np.cos(1.58*t+side*1.9)
    focus = .72-.17*bark.pitch+.11*snort*side*v["look"]
    if third:
        focus -= .14*np.sin(turn*2)*side
    off = abs(x)-focus
    width = (.16+.16*awake+.11*snort+.09*wink-.11*f.knob["squint"])
    lid = y>1.01-.22*awake-.12*lag-.16*wink+.07*f.knob["squint"]
    pupil = abs(off+.075*side*v["look"])<.046
    glare = (abs(off)<width)&(lid | (start>.4))&(~pupil)&(abs(x)>.23)
    chrome = (abs(off)<width+.055)&(~glare)&(~pupil)
    add(rgb,i,c["paint"],chrome*(.4+.47*go))
    add(rgb,i,c["lamp"],glare*(.49+.25*bark.level+.23*start+.16*lag))
    add(rgb,i,c["tooth"],glare*(abs(off)<.11)*(.18+.46*snort))
    # Snare pulls a slanted red brow back down from the lamps.
    i,x,y,z = v["jaw"]
    side = np.sign(x)
    cut = .76-y-1.63*min(1.,v["snare"])
    add(rgb,i,c["lamp"],(abs(cut)<.19)*(1.-min(1.,v["snare"]))*(.5+.5*go))
    # Red gums stretch up both posts, with a black line behind the moving fangs.
    skew = side*(.31*np.sin(1.57*t) if third else .14*v["side"]*jump)
    tip = -.72 + .52*awake + .47*bite + skew - .21*snort
    if v["act"]==2 or s.scene%3==2:
        tip += .24*np.sin(turn*2+side*1.57)
    gum = tip-y
    add(rgb,i,c["paint"],((gum>0)&(abs(gum-.29)>.072))*(.53+.22*jump+.22*start))
    add(rgb,i,c["lip"],(abs(gum)<.09)*(.65+.29*bite))
    top = .73-.12*snort
    fang = (y<top)&(y>top-(.12+.34*bite+.18*start)*(.47+.53*awake))&(gum<-.07)
    add(rgb,i,c["tooth"],fang*(.4+.39*bite+.17*start))
    add(rgb,i,c["rust"],(gum>.39)*((gum*3.8-v["tooth"])%1<.44)*go)
    # The starter slips. A kick jerks the bumper sideways and the gaps in the grille
    # snap shut on the growl. The centre opens first, revealing the teeth inside.
    i,x,y,z = v["chin"]
    u = x + .14*jump*v["side"]
    pull = abs(u) if (n//16%2 or third) else u
    phase = pull*(3 if s.scene%2 else 4)+v["tooth"]+.21*snort
    slot = abs(phase-np.rint(phase))
    inside = abs(x)<.79
    teeth = (slot<.105+.15*bite)&inside
    add(rgb,i,c["paint"], (~teeth)*((abs(x)>.78)|((y<-.97)&(slot<.31)))*(.46+.40*jump+.12*awake))
    add(rgb,i,c["tooth"], teeth*(.38+.38*bite+.24*awake))
    add(rgb,i,c["lip"], (abs(u)<.14+.4*jump)*(~teeth)*(.44+.46*go))
    face = max(s.light,s.hero_light)*shade*power
    for key in ("brow","jaw","chin"):
        if face<.999:
            rgb[v[key][0]] *= face
