"""Lisa in the sky. The piebald passenger is on a bungee behind a violet
flying saucer. Bass plucks the cord and each chirp tilts her yellow bell.
First drop she swings right over the roof. Next time two ships slingshot
their passengers. Then the cow pulls the ship and finally they tumble
nose to tail, shedding little rings of Saturn down the depth rails."""
import numpy as np
from cube_dance.songkit import Score, Hero
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Riding Spaceships - Ardalan's Lisa In The Sky Remix", "artist": "Justin Martin, Leroy Peppers, Ardalan", "bpm": 127.0, "seconds": 358}
SWATCHES = {"hull": "#982bff", "space": "#4915d8", "bell": "#ffd220", "milk": "#fff7eb"}
KNOBS = {"elastic": Knob(1.,.48,1.32), "orbit": Knob(1.,.45,1.65)}
PADS = {"sling": Pad("fire","bell"), "twins": Pad("toggle","hull")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Continuous square orbit, one side is two units. A body can straddle
    # a corner without skipping from one edge to the next.
    r = np.maximum(abs(x),abs(y))
    a,b = x/r,y/r
    orbit = np.where(b>=abs(a),a+1,np.where(a>=abs(b),3-b,np.where(-b>=abs(a),5-a,7+b)))
    front = np.flatnonzero(z>.76)
    depth = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    rear = np.flatnonzero(z<-.78)
    return dict(hero=Hero("bass",48,235), whistle=Hero("lead",320,980), score=Score(),
                front=front, arc=orbit[front], outer=(r[front]>.89), glass=(z[front]>.89),
                brace=cube.diagonals[front], depth=depth, dist=1-z[depth],
                high=y[depth]>0, left=x[depth]<0,
                rear=rear, rim=orbit[rear], trim=cube.diagonals[rear],
                flight=0, t=0., phase=0., ping=9., pitch=.5,
                pull=9., kick=9., clap=9., toss=99., start=0, side=1, low=0.,
                length=1.9, speed=0., wind=0.)


def wrap(x, span=8.):
    return x-span*np.rint(x/span)


def paint(rgb, i, colour, value):
    for k in range(3):
        rgb[i,k] += value*colour[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",48,235),whistle=Hero("lead",320,980),
                 flight=0,t=0.,phase=0.,ping=9.,pull=9.,kick=9.,
                 clap=9.,toss=99.,start=0,side=1,length=1.9,speed=0.,wind=0.)
    h,w = v["hero"],v["whistle"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    w.hear(f.audio,e,f.dt,s.span)
    v["t"] += dt
    v["toss"] += dt
    v["pull"] += dt
    v["ping"] += dt
    if w.note or (w.on and abs(w.pitch-v["pitch"])>.16 and v["ping"]>.24):
        v.update(ping=0., pitch=w.pitch)
    if s.drop:
        flight = s.drops
        if f.track and f.track.phrase:
            ps = f.track.phrases
            flight = sum(p.kind=="chorus" and (j==0 or ps[j-1].kind!="chorus")
                         for j,p in enumerate(ps) if p.time<=f.track.phrase.time)
        v.update(flight=flight,start=e.beats,phase=0.,side=1 if flight%2 else -1)
    if s.drop or f.pad["sling"].pressed:
        v.update(toss=0.,speed=1.45,length=2.1)
    age = v["toss"]
    n, trip = e.beats-v["start"], v["flight"]
    fan = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,fan)
    twin = f.pad["twins"].active or (trip in (2,4) and (fan or s.storm>.64))
    kick = v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    clap = v["clap"] = 0. if e.snap or s.drop else v["clap"]+dt
    if h.note or s.drop:
        v["pull"] = 0.
        v["speed"] -= 1.45+.55*h.pitch
        v["wind"] += .21
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.16))
    low, bass = v["low"],np.exp(-v["pull"]/.39)
    t = v["t"]
    # Spring with a movable anchor. Bass contracts the line, which
    # overshoots and rebounds. At rest the cow hangs below the dome.
    want = 2.12+.27*np.sin(t*1.55)-.66*low-.37*bass
    want += .36*np.sin(v["phase"]*1.57) if trip else .33
    v["speed"] += dt*(30*(want-v["length"])-6*v["speed"])
    v["length"] = np.clip(v["length"]+dt*v["speed"],1.07,3.06)
    length = np.clip(v["length"]*f.knob["elastic"],1.03,2.88 if not twin else 2.68)
    v["wind"] += dt*(.4+go+.58*h.level)
    v["phase"] += dt*f.knob["orbit"]*(.48+.57*go+.5*fan+.32*(trip==4))
    arc = v["phase"]
    pendulum = .44*np.sin(t*.81)+.18*np.sin(t*1.59)
    docked = not trip or s.calm>6
    if docked:
        # The pilot banks and swings her across the canopy every two bars.
        bank = np.clip(2.45*np.cos(np.pi*t/8.),-1.,1.)
        ship = 1+pendulum+.34*bank

    elif (trip==1 or trip==3) and n//16%2==0:
        ship = 1+v["side"]*2.52*np.sin(arc*.53)+pendulum
    else:
        ship = 1+v["side"]*arc+pendulum
    if age<3.:
        ship += 1.45*np.sin(np.pi*age/3.)
    # The underside of the field tumbles into view on the kick.
    # A snare shoots two discs from the bay. Hats skip across their rims.
    j,z,top,left = v["depth"],v["dist"],v["high"],v["left"]
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else kick%1
    hat = max(0.,1-abs(phase-.52)*5.4)*min(1.,e.air*3)
    side = left==bool(n//8%2)
    shock = abs(z-(.17+2.44*kick))
    ripple = (shock<.21+.14*low)*max(0.,1.22-kick)
    wave = abs(z-(.18+2.85*clap))
    eject = (wave<.33)*max(0.,1.14-clap)
    ribs = abs(wrap(z*2.1-.35*v["wind"],1.))<.092+.028*low
    paint(rgb,j,c["space"],ribs*(.09+.50*go+.18*fan))
    paint(rgb,j,c["hull"],go*(ripple*(~top)+eject*top))
    paint(rgb,j,c["bell"],ribs*hat*(side^top)*.63)
    if fan:
        ring = abs(z-.97-.52*np.sin(t*2.4+left*3.14))<.23
        paint(rgb,j,c["bell"],ring*fan*.7)

    # A deep echo delayed by half a revolution.
    j,u = v["rear"],v["rim"]
    echo = abs(wrap(u-ship-4.,4. if twin else 8.))
    paint(rgb,j,c["space"],(echo<.39+.22*low)*(.53*go+.07))
    paint(rgb,j,c["hull"],v["trim"]*(.09*go+.35*fan))
    if fan:
        paint(rgb,j,c["hull"],(abs(echo-1.31)<.34)*fan*.88)

    i,u = v["front"],v["arc"]
    frame = np.zeros((len(i),3),np.float32)
    # A crater dents the floor. As gravity turns inside out in the
    # third flight the crater appears on the roof instead.
    crater = abs(wrap(u-(1 if trip==3 else 5)))
    k = min(1.75,2.32*kick)
    frame += ((abs(crater-k)<.34)*max(0.,1.25-kick)*go)[:,None]*c["hull"]
    frame += ((abs(crater-.56)<.27)*(.13+.4*low))[:,None]*c["space"]
    frame += (v["brace"]*(.07+.13*go+.47*fan)*(np.cos(u*1.57+t*.91)>-.18))[:,None]*c["hull"]
    if docked:
        length *= abs(bank)
    for j in range(2 if twin else 1):
        pos = ship+4*j
        direction = v["side"]*(-1 if trip==3 else 1)
        if docked:
            direction = 1 if bank>=0 else -1
        d = wrap(pos-u)*direction
        # One gold cord per passenger. The dark spaces compress visibly
        # around the cow at the start of each bass note.
        freq = 3 if n//8%2 or twin else 4
        loop = abs(wrap(freq*d/max(.1,length)+v["wind"],1.))
        line = (d>.36)&(d<length)&((loop<.13+.13*bass)|(v["glass"]&v["outer"]))
        frame += (line*(.42+.43*low+.23*bass))[:,None]*c["bell"]
        flare = abs(abs(d)-.46-1.62*clap)<.21
        frame += (flare*max(0.,1-clap)*go)[:,None]*c["hull"]
        # Dome above a broad elliptical rim and three punched windows.
        disc = abs(d)<np.where(v["outer"],.34,.67+.09*low)
        ports = (abs(wrap(d,.28))<.031)&v["glass"]
        frame[disc] = c["hull"]*(.73+.32*go)
        frame[disc&ports] = c["bell"]*(.61+.33*w.level)
        # Black gaps travel with the passenger's hide. Her bell rings
        # towards the saucer, even when her feet point straight up.
        q = wrap(d-length)
        body = (q>-.22)&(q<.32)
        spots = np.cos(14*q+v["glass"]*2.+v["outer"]*3.1+t*1.75)>.38
        ears = (q>-.51)&(q<-.31)&(~v["outer"] | (q>-.42))
        feet = (q>.33)&(q<.53)&(~v["glass"])
        collar = abs(q+.25+.078*np.sin(v["ping"]*12)*np.exp(-v["ping"]*2))<.084
        frame[abs(q)<.58] = 0
        frame[(body&~spots)|feet|ears] = c["milk"]*(.76+.21*bass+.12*fan)
        frame[collar] = c["bell"]*(.61+.62*np.exp(-v["ping"]/.36))
        if v["ping"]<.65:
            clang = abs(abs(q+.25)-.56-v["ping"]*1.24)<.102
            frame[clang] += c["bell"]*(1-v["ping"]/.65)
    rgb *= s.light
    rgb[i] = frame*s.hero_light
    rgb *= min(1.,.18+3*f.energy)*(.24+.76*max(0.,min(1.,s.togo/8)))
