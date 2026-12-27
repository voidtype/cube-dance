"""Two pink racing gloves take the wheel. Eva curls four fingers around each
grip. The hook jerks the steering a notch with every attack. Kicks hurl
chequered kerbs past the doors and claps throw the tail out. At the drop
the wheel spins through the gloves, caught crossed, then hand over hand,
drifting, fishtailing and finally spinning with the road going backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Take Over Control - Extended Vocal Mix", "artist": "AFROJACK, Eva Simons", "bpm": 130.0, "seconds": 398}
SWATCHES = {"glove":"#ff0076", "rubber":"#9a004c", "stripe":"#b5ff00", "stud":"#fffdd1"}
KNOBS = {"lock":Knob(1,.3,1.7), "grip":Knob(1,.6,1.35)}
PADS = {"spin out":Pad("fire","stripe"), "reverse":Pad("toggle","glove")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance around the wheel in edge lengths from top dead centre.
    m = np.maximum(abs(x),abs(y))
    u,w = x/m,y/m
    a = np.where(abs(w)>=abs(u),np.where(w>0,u,4-u),np.where(u>0,2-w,6+w))
    deep = cube.rails & (abs(z)<.79) & (abs(x)>.79)
    rim = np.flatnonzero((z>.71)&~deep)
    road = np.flatnonzero(deep)
    inner = np.minimum(abs(x),abs(y))
    return dict(score=Score(), voice=Hero("voice",285,765), hook=Hero("lead",510,1190),
                rim=rim, a=(a[rim]*.5).astype(np.float32), outer=(z[rim]>.94),
                lace=cube.diagonals[rim], road=road, d=z[road], left=x[road]<0, low=y[road]<0,
                track=(inner[road]>.89), back=np.flatnonzero(cube.corners & (z<0) & cube.diagonals),
                t=0., n0=0, section=0, target=0., twist=0., kick=9., clap=9., skid=9.,
                pitch=.5, strike=9., accent=1, pull=0., gas=0., car=0., wheel=0., palm=1, sign=1)


def gap(u):
    return u-4*np.rint(u*.25)


def ink(rgb,i,col,val):
    j = np.flatnonzero(val>.025)
    if j.size:
        rgb[i[j]] += val[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",285,765),hook=Hero("lead",510,1190),target=0.,twist=0.,
                 kick=9.,clap=9.,strike=9.,skid=9.,pull=0.,gas=0.,section=0,n0=0,wheel=0.)
    h = v["hook"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    voice = v["voice"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(n0=e.beats,section=s.drops)
        if f.track and f.track.phrase:
            v["section"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
    if s.drop or f.pad["spin out"].pressed:
        v.update(skid=0.,sign=-v["sign"], target=0.)
    else:
        v["skid"] += b
    n = e.beats-v["n0"]
    age = v["skid"]
    big = max(0.,min(1.,(10-age)/2))
    hot = max(s.drive,big)
    mode = (max(0,v["section"]-1)+s.scene)%5
    way = (-1 if f.pad["reverse"].active else 1)*(-1 if mode==4 else 1)
    v["t"] += b
    t = v["t"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] = 0. if e.snap else v["clap"]+b
    if e.snap:
        v["palm"] *= -1
    if voice.note:
        v["pull"] = 1.
    v["pull"] = max(v["pull"]*np.exp(-b/.46),voice.level*.8)
    v["gas"] += (e.rumble-v["gas"])*(1-np.exp(-b/.14))
    gas = v["gas"]
    # Keep the centre mark where the last note left it. Even two attacks
    # of the same pitch kick it to opposite sides of that detent.
    v["strike"] += b
    if h.note or (h.on and v["strike"]>.23 and abs(h.pitch-v["pitch"])>.17):
        v["accent"] *= -1
        v.update(pitch=h.pitch,strike=0.,target=(round(6*h.pitch)-3)*.245+.19*v["accent"])
    hit = np.exp(-v["strike"]/.32)
    slap = np.exp(-v["clap"]/.41)
    piston = np.exp(-v["kick"]/.32)
    steer = v["target"]*np.exp(-max(0.,v["strike"]-1)/2)*f.knob["lock"]
    steer += v["palm"]*slap*(.12+.23*hot)+.12*np.sin(t*.57)
    if n//8%2:
        steer = -steer
    v["twist"] += (steer-v["twist"])*(1-np.exp(-b/.102))
    # Freewheel and catch. Each chorus has a different steering manoeuvre.
    v["wheel"] += b*.41*hot
    turn = v["twist"]
    if mode==1:
        turn += (n//2%4)*.5*hot
    elif mode==2:
        turn += .78*np.sin(t*np.pi/4)*hot
    elif mode==3:
        turn += .68*v["palm"]*(1-slap)*hot
    elif mode==4:
        turn += v["wheel"]
    stop = min(1.,age/(2.25 if mode%2==0 else 3.6))
    spin = v["sign"]*(4 if mode<2 else 8)*(1-(1-stop)**2)
    turn = (turn+spin)*way
    catch = 1-abs(2*stop-1)
    # Kerbs: the kick accelerates the checks, the bass widens the wheels.
    v["car"] += way*b*(.18+hot*(.6+.76*gas+2.25*piston))
    j = v["road"]
    d = v["d"]
    phase = d*(1.6+.45*(n//16%2))-v["car"]+.5*(v["track"]^v["left"])
    patch = abs(phase-np.rint(phase)) < .088+.09*gas+.05*piston
    tyre = (v["low"] | (big>.2) | ((v["left"]==(v["palm"]>0)) & (slap>.32)))
    ink(rgb,j,c["stripe"],patch*tyre*(.22+.55*hot+.26*piston))
    air = min(1.,2.3*e.air)*max(0.,1-abs(f.audio.beat-.51)*5)
    ink(rgb,j,c["stud"],~v["low"]*(abs(d-.34)<.28)*air*hot)
    if big:
        rgb[v["back"]] += c["glove"]*big*(.45+.45*piston)
    # The black wheel has two rubber grip panels and three short spoke roots.
    i,a = v["rim"],v["a"]
    u = gap(a-turn)
    takeover = (big>.05 or (mode in (1,4) and s.storm>.6))
    leather,mark = (c["stripe"],c["glove"]) if takeover else (c["glove"],c["stripe"])
    ridge = abs(abs(u)-1.)
    spoke = np.minimum(ridge,abs(abs(u)-2.))
    rubber = (ridge<.36+.22*gas) & (v["outer"] | v["lace"])
    ink(rgb,i,c["rubber"],rubber*(.35+.36*hot))
    ink(rgb,i,c["stripe"],(spoke<.065+.13*piston)*(.38+.51*hot))
    # A clap slashes across the lower rim, towards the side sliding out.
    slide = gap(a-2.)*v["palm"]
    streak = abs(slide+.78-2.9*v["clap"])<.33
    ink(rgb,i,c["glove"],streak*(.36+.64*hot))
    # The two hands slip independently before catching the wheel.
    fingers = v["pull"]
    hands = (turn-spin*way)*(.72+.28*fingers)+way*spin*(1-catch)
    if mode==1:
        hands += .5*catch
    if mode==4:
        hands = .45*v["twist"]+.5*np.sin(t*1.7)
    if age<3:
        hold = way*(v["twist"]+stop) if mode%2==0 else turn-.5*catch
        hands += gap(hold-hands)*min(1.,(3-age)*2)
    spread = .91-.27*catch+.14*np.sin(.72*t)+.08*(n//16%2)
    grip = gap(a-hands)
    hand = np.sign(grip)
    dist = (abs(grip)-spread)/f.knob["grip"]
    palm = abs(dist)<.35+.085*fingers+.09*big
    seams = abs(dist*5-np.rint(dist*5))
    if s.opened < 16 and not v["section"] and age>10:
        palm &= hand<0
    bend = (seams<.25+.10*fingers)
    rgb[i[palm]] = 0.
    bright = .54+.37*fingers+.22*(hand==v["palm"])*slap
    ink(rgb,i,leather,palm*bend*(bright+.22*big))
    ink(rgb,i,c["stud"],palm*(seams<.14)*v["outer"]*fingers*.75)
    ink(rgb,i,leather,(abs(dist-.48)<.064+.058*piston)*(.56+.4*hot))
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.19*hit)
    # The steering stripe cuts a black channel clear through both gloves.
    centre = abs(u)
    width = .123+.095*hit+.064*gas+.092*big
    rgb[i[centre<width+.052]] = 0.
    ink(rgb,i,mark,(centre<width)*(.65+.39*hit+.18*big)*s.hero_light)
    ink(rgb,i,c["stud"],(centre<.07)*max(hit,h.level)*s.hero_light)
    rgb *= min(1.,.22+f.energy*3.2)
