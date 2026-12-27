"""Come To Brazil. A silver tour plane rocks its wings overhead. Each shout
throws another football scarf up the front truss and hooks it to the plane.
The drums stamp in the terraces below. Before the chorus the scarves pull
taut, then the plane dives down one upright as the grandstand jumps to the
roof. Later the plane splits into a formation and both dive together."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero, Place

API = 1
SONG = {"title": "Come To Brazil", "artist": "The Offspring", "bpm": 179.65, "seconds": 259}
SWATCHES = {"foil": "#ebfaff", "canary": "#ffcc03", "leaf": "#70e500",
            "bottle": "#00c45a", "deep": "#008439"}
KNOBS = {"Wingspan": Knob(1., .55, 1.8), "Tug": Knob(1., .45, 1.65)}
PADS = {"Heave": Pad("fire","foil"), "Scarf": Pad("fire","canary")}


def setup(cube):
    g = Place(cube)
    x, y, z = (cube.xyz/1.3).T
    m = np.maximum(abs(x), abs(y)) + 1e-6
    # Signed distance from the middle of the roof around the proscenium.
    u = np.where(abs(x)>abs(y), np.sign(x)*(1-.5*y/m),
                 np.where(y>0, .5*x/m, np.sign(x)*2-.5*x/m))
    i = np.flatnonzero(z>.77)
    j = np.flatnonzero((y<-.77) & (z<=.77))
    k = np.flatnonzero((y>.77) & (z<=.77))
    a = np.flatnonzero((z<-.77) & cube.posts)
    return dict(hero=Hero("voice", 360, 1120), score=Score(), front=i, u=u[i],
                lane=g.lane[i].astype(np.float32), floor=j, sky=k, rear=a, y=y[a], x=x[a],
                seat=(np.where(abs(x)<abs(z), x, z)+1)*.5, 
                ropes=[], flight=0., wing=0., call=0, dive=99., start=0., sign=1,
                double=False, kick=9., clap=9., jump=0., clock=0., base=0)


def band(x, w):
    return np.clip((w-np.abs(x))*75+.5,0,1)


def render(f, rgb):
    st, c = f.state, f.colour
    if f.discontinuity:
        st.update(ropes=[], dive=99., kick=9., clap=9., jump=0., clock=0., base=0,
                  hero=Hero("voice",360,1120))
    h = st["hero"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    st["clock"] += dt
    t = st["clock"]
    if s.drop:
        st["base"] = e.beats
    n = e.beats-st["base"]
    act = (s.scene+s.drops)%4
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["clap"] = 0. if e.snap else st["clap"]+dt
    st["jump"] += (e.rumble-st["jump"])*(1-np.exp(-dt/.15))
    bass = st["jump"]
    st["dive"] += dt
    st["flight"] += dt*(.28+.22*s.drive)/(1+.17*len(st["ropes"]))*f.knob["Tug"]
    sky = .41*np.sin(st["flight"])+.032*np.sin(3*t)
    # Through a long chorus the crowd gets another go on every other phrase.
    encore = e.beat and n%64==48 and s.drive>.65 and s.storm>.64 and s.togo>12
    if s.drop or f.pad["Heave"].pressed or encore:
        st.update(dive=0., start=sky, sign=1 if sky>0 else -1,
                  double=(s.drops%2==0) ^ bool(encore))
        st["ropes"].clear()
    age = st["dive"]
    surge = min(1.,max(0.,(10-age)/2))
    drive = max(s.drive,surge)
    gain = min(1.,.12+3*f.energy)
    lift = max(0.,min(1.,(12-s.togo)/10))
    if age < 2:
        # Accelerate round the corner and through the floor.
        plane = st["start"]+(1.96*st["sign"]-st["start"])*(age/2)**1.55
    elif age < 7:
        plane = st["sign"]*(1.96+(4-st["sign"]*sky-1.96)*(1-(1-(age-2)/5)**2))
    else:
        plane = sky
    pair = st["double"] and age<7
    if h.note or f.pad["Scarf"].pressed:
        st["call"] += 1
        side = (-1 if st["call"]%2 else 1)*(-1 if n//8%2 else 1)
        st["ropes"] = st["ropes"][-2:]+[[0.,side,h.pitch,st["call"]%3]]
    i, u = st["front"], st["u"]
    lane = st["lane"]
    k, a = st["kick"], st["clap"]
    # Home and away terraces. The bass stretches each flag and the kick
    # launches it up the uprights. A clap tears off the top row.
    j = st["floor"]
    d = st["seat"][j]
    waved = d*(3 if n//16%2 else 4)+.24*np.sin(t*1.4+4*d)
    flag = band(waved-np.rint(waved), .035+.09*bass+.06*surge)
    rgb[j] += (flag*(.19+.39*drive+.17*e.thump))[:,None]*c["bottle"]
    face = np.zeros((i.size,3),np.float32)
    boot = np.abs(u)-1.54+min(k*1.02,1.24)
    face += (band(boot,.11+.073*bass)*max(0.,1-k)*(.25+.57*drive))[:,None]*c["leaf"]
    foot = np.abs(u)-1.53-.27*np.sin(t*.82)*np.sign(u)*drive
    face += (band(foot,.08+.19*bass+.09*surge)*(.41+.26*drive))[:,None]*c["bottle"]
    j = st["sky"]
    d = st["seat"][j]
    clap = band(abs(d-.5)-.66*a,.093)*max(0.,1.2-a)
    rain = band(5*d+.31*t-np.rint(5*d+.31*t),.049)
    rgb[j] += (clap*(.17+.42*drive)+rain*(.32*drive+.5*surge))[:,None]*c["canary"]
    j = st["rear"]
    wave = st["y"]-.53*np.sin(1.4*t+st["x"]*(1.5 if act%2 else .3))
    rgb[j] += (band(wave,.066+.10*bass)*drive*.43)[:,None]*c["deep"]
    # The crowd jumps as one and ripples back, inverting on the return pass.
    if surge:
        q = min(1.,age/1.75) if age<2 else .5+.5*np.cos((age-2)*np.pi/2)
        if pair:
            q = 1-abs(2*q-1)
        shout = band(abs(u)-(1.58-1.2*q),.26)
        face += (shout*surge)[:,None]*c["bottle"]
        rgb[j] += (band(st["y"]+1-2*q,.34)*surge*.63)[:,None]*c["leaf"]
    # Shouts. A solid leading knot and flapping bands of cloth. When the
    # ropes are tight the gaps close. Leave a hole around the silver nose.
    gold = np.zeros_like(u)
    green = np.zeros_like(u)
    knot = np.zeros_like(u)
    for r in st["ropes"]:
        r[0] += dt
        b, side, pitch, row = r
        reach = min(1.,(b/.95)**.78)
        tail = 1.57-max(0.,b-1.25)*.47*(1-lift)
        head = 1.57-(1.57-side*sky)*reach
        d = side*u-head+.055*np.sin(15*u-4*t+lane*5)*(1-lift)
        strip = (d>0)&(side*u<tail)
        fold = np.sin(23*d+row*2+lane*2)
        cloth = strip*(fold>.48-.59*lift)*min(1.,max(0.,(4.8-b)/2))
        np.maximum(gold if row else green,cloth,out=gold if row else green)
        np.maximum(knot,band(d,.092+.05*pitch)*max(0.,1.25-b),out=knot)
    st["ropes"] = [r for r in st["ropes"] if r[0]<4.8]
    st["wing"] += dt
    base = (.34+.21*drive+.25*surge)
    face += (gold*base)[:,None]*c["canary"]+(green*(1-.8*gold)*base)[:,None]*c["leaf"]
    face += (band(abs(u)-.46-.81*a,.104)*max(0.,1-a)*drive*(.35+.46*(u*(1 if n%4<2 else -1)>0)))[:,None]*c["canary"]
    face += (knot*.96)[:,None]*c["canary"]
    dim = s.light*(1-.77*lift)*gain
    rgb *= dim
    face *= dim
    for sign in ((1,-1) if pair else (1,)):
        direction = st["sign"] if age<7 else (1 if np.cos(st["flight"])>0 else -1)
        gap = direction*(plane-sign*u)
        gap -= 4*np.rint(gap*.25)
        size = f.knob["Wingspan"]*(1+.55*surge+.28*h.level)
        edge = band(gap,.076*size)
        wing = band(gap-.16*size,.043*size)*(.55+.45*np.cos(4*st["wing"]+lane*5))
        tail = np.clip(1-gap/(.38+.34*surge),0,1)*(gap>.17*size)
        face *= (1-.94*band(gap-.05,.215*size))[:,None]
        face += (tail*(.42+.56*surge)*gain*s.light)[:,None]*c["canary"]
        face += ((edge+wing)*gain*s.hero_light*(1+.36*h.level))[:,None]*c["foil"]
    rgb[i] = face
