"""Ready or Not. Two white trainers split-step under a violet racket. The
machine feeds a ball down the side and the snare volleys it back overhead.
A pause buys a pleading wave of the racket. At the drop the entire magazine
fires six abreast. Later volleys cross, rebound and bury the player's feet."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ready or Not", "artist": "Jungle Shit", "bpm": 169.6, "seconds": 433}
SWATCHES = {"felt":"#91ff00", "chalk":"#e2f5ff", "grip":"#8e24ff", "court":"#3932da",
            "bounce":"#f9ff9a"}
KNOBS = {"Pace": Knob(1,.55,1.6), "Reach": Knob(1,.55,1.4)}
PADS = {"Volley": Pad("fire","grip"), "Jam": Pad("fire","felt")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.3
    # Front perimeter, measured from the middle of the floor in edge lengths.
    u = np.where(abs(x)>abs(y), np.sign(x)*(1+.5*y), np.where(y<0,.5*x,2-.5*x))
    face = (z>.75) & (cube.posts | cube.corners | (abs(x)<abs(z)))
    depth = cube.rails & (abs(z)<abs(x))
    front = np.flatnonzero(face)
    feed = np.flatnonzero(depth)
    floor = np.flatnonzero((y<0) & ~cube.posts & (z>-.72))
    net = (np.abs(x)+np.abs(y)) > 1.86
    return dict(score=Score(),drums=Hero("stab",310,1120), start=0, swing=9., side=1,
                flight=9., feedSide=-1, t=0., jam=99., roll=0., low=0., foot=0., goal=0.,
                thud=9., hop=0., front=front, u=u[front], outer=net[front], feed=feed,
                floor=floor, x=x, y=y, z=z, collar=np.flatnonzero((z<-.79)&(y>0)&(abs(x)<.44)),
                posts=np.flatnonzero(cube.posts), 
                tread=np.where(abs(x)>abs(z),np.sign(x)*(2-z),x)[floor])


def put(rgb,i,tone,power):
    j = np.flatnonzero(power>.01)
    if j.size:
        rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(drums=Hero("stab",310,1120),start=0, swing=9., flight=9., jam=99.,
                 roll=0., foot=0., goal=0., thud=9., hop=0., low=0.)
    h = v["drums"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    if s.drop:
        v.update(start=e.beats,roll=0.)
    n = e.beats-v["start"]
    cross, back = n//8%2, n//16%2
    drill = (s.scene+s.drops)%4
    v["jam"] = 0. if s.drop or f.pad["Jam"].pressed else v["jam"]+b
    jam = min(1.,max(0.,(11-v["jam"])/3))
    go = max(s.drive,jam)
    busy = max(go,.65*e.drive)
    v["t"] += b
    t = v["t"]
    pace = f.knob["Pace"]
    v["roll"] += b*pace*(.28+.41*go+.34*jam)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.13))
    low = v["low"]
    if e.kick or s.drop:
        v.update(thud=0., flight=0., feedSide=-v["feedSide"])
        v["goal"] = v["feedSide"]*(.24+.34*low) if drill!=2 else .58*np.sin(n*1.7)
    else:
        v["flight"] += b*pace
        v["thud"] += b
    if e.snap or f.pad["Volley"].pressed or s.drop:
        v.update(swing=0., side=-v["side"])
    else:
        v["swing"] += b
    if h.note:
        v["hop"] = 1.
    v["hop"] *= np.exp(-b/.35)
    v["foot"] += (v["goal"]-v["foot"])*(1-np.exp(-b/.19))
    k,hand = v["thud"],v["swing"]
    push = np.exp(-k/.48)
    # The squat machine. Its jaws widen with the bass, the kick ejects
    # a long green streak from the back to the player's chosen sideline.
    i = v["collar"]
    d = abs(v["x"][i])
    put(rgb,i,c["court"],(d<.27+.15*low)*(.38+.36*go))
    put(rgb,i,c["felt"],(abs(d-.12-.17*low)<.08)*(.4+.58*push))
    i = v["feed"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    top = y>0
    lane = x*v["feedSide"]>0
    a = (1+z)*.5
    flight = v["flight"]
    delay = flight*1.7-a
    active = (top==bool(back)) & (lane | (go>.68))
    trail = np.clip(1-delay/.52,0,1)*(delay>=0)
    put(rgb,i,c["felt"],active*trail*(.55+.57*busy))
    # The return comes on the opposite pair of rails.
    away = hand*1.55-(1-a)
    put(rgb,i,c["grip"],(top!=bool(back))*(away>0)*np.clip(1-away/.68,0,1)*busy)
    hat = e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    put(rgb,i,c["chalk"],(abs(a-.5)<.14)*top*hat)

    # Bass rattles a bank of balls at knee level. Zigzagging feet leave two
    # violet skid marks, with a dark gap between their white toes.
    i = v["posts"]
    y = v["y"][i]
    front = v["z"][i]>0
    rise = .19+.48*low+.27*jam+.12*push
    rows = (y+.79+.06*np.sin(t*2.6+v["x"][i]))*4.7
    pile = (y<rise-.78) & (abs(rows-np.rint(rows))<.32)
    put(rgb,i,c["felt"],pile*(.16+.33*busy+.10*jam)*np.where(front,1.,busy*.74))
    i = v["floor"]
    foot = v["tread"]-v["foot"]
    gap = abs(abs(foot)-.24-.15*push)
    put(rgb,i,c["court"],(gap<.28)*(.28+.42*busy))
    put(rgb,i,c["chalk"],(gap<.107+.036*v["hop"])*(.69+.23*push)*(1-.62*jam))
    if jam>.01:
        q = v["tread"]*2.9+.09*np.sin(t*5)
        put(rgb,i,c["felt"],(abs(q-np.rint(q))<.29)*jam*.74)

    # A kick bounces off a front post, then travels across the lintel.
    i,u = v["front"],v["u"]
    pos = (.54+min(2.83,flight*(.94+.45*busy)))*v["feedSide"]
    delta = u-pos
    delta -= 4*np.rint(.25*delta)
    tail = -delta*v["feedSide"]
    power = max(0.,min(1.,(3.1-flight)*1.6))
    put(rgb,i,c["felt"],(tail>0)*np.clip(1-tail/.61,0,1)*power*.76)
    put(rgb,i,c["bounce"],(abs(delta)<.087)*power)
    # Six balls land on the perimeter at once. Change the rebound on each
    # return of the chorus, from a single volley to a split and a crossfire.
    if s.drops or jam:
        turn = (1-2*cross)*v["roll"]
        rebound = abs(turn%4-2) if drill in (0,3) else turn
        path = abs(u) if (s.drops%2==0) != bool(back) else u
        q = 1.5*(path-rebound)
        dist = abs(q-np.rint(q))
        weight = max(jam, busy*(.65 if s.storm>.65 else .32))
        put(rgb,i,c["felt"],(dist<.098+.053*jam)*weight)
        put(rgb,i,c["bounce"],(dist<.046)*weight*.52)
        if jam or (cross and busy>.7):
            q = (a+np.where(lane,1,-1)*rebound)*3
            put(rgb,v["feed"],(c["bounce"] if back else c["felt"]),
                (abs(q-np.rint(q))<.195)*weight*(.37+.27*jam))
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    # The racket sweeps over the head from the last hand to the new one.
    # Alternate the stroke with a low forehand. In the break, wave for mercy.
    swing = min(1.,hand/(.64 if go>.4 else 1.35))
    sweep = -np.cos(np.pi*swing)*v["side"]
    pivot = 2 if drill!=3 or jam or s.calm>3 else 0
    at = pivot+sweep*(.84+.11*np.sin(t*.91))
    if s.calm>3 and hand>1.4:
        at = 2+.64*np.sin(1.52*t)
    d = u-at
    d -= 4*np.rint(.25*d)
    d *= v["side"]/f.knob["Reach"]
    head = abs(d)<.264
    handle = (d<-.26)&(d>-.64)&v["outer"]
    strings = abs(d*9-np.rint(d*9))<.19
    strike = np.exp(-hand/.48)
    grip = .7+.3*strike
    rgb[i[head]] *= .13
    put(rgb,i,c["grip"],(head | handle)*grip*s.hero_light)
    put(rgb,i,c["chalk"],head*((abs(d)>.207) | strings)*(.22+.41*strike+.15*v["hop"])*s.hero_light)
    # Limit the green channel when multiple balls cross in one corner.
    np.minimum(rgb, .78, out=rgb)
    np.minimum(rgb[:,1], .54, out=rgb[:,1])
    rgb *= min(1.,.15+f.energy*3.5)
