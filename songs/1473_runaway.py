"""Raggamuffin. A downhill soapbox cart rattles round the front square,
its lime scarf snapping out on the voice. Every kick bangs the axle and
each snare flings a plank across the road. At the kerb the crate bursts.
Four loose wheels race on, first overtaking, then head-on in pairs and
finally bouncing back from the corners. One still has the scarf attached."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Raggamuffin", "artist":"Ed Solo/GU:STUFF", "bpm":175.0, "seconds":201}
SWATCHES = {"pine":"#fb7309","oak":"#b63706","rim":"#06bdaf","hub":"#ffe394",
            "scarf":"#99ff04","fringe":"#f2ffab"}
KNOBS = {"speed":Knob(1,.45,1.65), "silk":Knob(1,.4,1.7)}
PADS = {"wreck":Pad("fire","pine"), "brake":Pad("hold","rim")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # A wheel rolls an equal distance on all four sides. Include the corner
    # lacing in the arc so a hub stays visible all the way round the bend.
    around = np.where(abs(y)>abs(x),np.where(y>0,1+x,5-x),np.where(x>0,3-y,7+y))*.5
    depth = cube.rails & (abs(z)<abs(x))
    face = np.flatnonzero(~depth & (z>0))
    lane = np.flatnonzero(depth)
    rear = np.flatnonzero(~depth & (z<0))
    return dict(score=Score(), hero=Hero("voice",290,790), face=face, road=around[face],
                lane=lane, dist=(1-z[lane])*.5, sign=np.sign(x[lane]*y[lane]),
                low=y[lane]<0, rear=rear, back=around[rear], edge=cube.diagonals[face],
                clock=0., wheel=np.array([.87,.21,1.87,3.21]), axle=.87, start=0,
                kick=9., snap=9., word=9., bump=0., spill=99., count=0, lowpass=0.,
                step=0, direction=1, pin=.4, slack=0.)


def wrap(x):
    return x-4*np.rint(.25*x)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",290,790),kick=9.,snap=9.,word=9.,bump=0.,spill=99.,
                 count=0,clock=0.,start=0,step=0,lowpass=0.,slack=0.,axle=.87)
        v["wheel"][:] = [.87,.21,1.87,3.21]
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,count=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            phrases = f.track.phrases
            v["count"] = max(s.drops,sum(q.kind=="chorus" and
                (not j or phrases[j-1].kind!="chorus") for j,q in enumerate(phrases)
                if q.time<=f.track.elapsed+.4*s.span))
    if s.drop or f.pad["wreck"].pressed:
        v.update(spill=0.,bump=.24)
    v["clock"] += b
    v["spill"] += b
    v["word"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] += b
    if e.snap:
        v.update(snap=0.,direction=-v["direction"],pin=v["axle"])
    if h.note:
        v.update(word=0.,slack=.13+.23*h.pitch)
    v["lowpass"] += (e.rumble-v["lowpass"])*(1-np.exp(-b/.11))
    low = min(1.,v["lowpass"])
    t,age = v["clock"],v["spill"]
    blast = max(0.,min(1.,(10-age)*.5))
    go = max(s.drive,blast)
    race = age<12 or (s.storm>.63 and s.drops and s.calm<3)
    n = e.beats-v["start"]
    mode = (max(0,v["count"]-1)+n//32)%3
    flip,paired = n//8%2,n//16%2
    if e.kick:
        v["bump"] += .12*go
        v["step"] += 1
    jump = v["bump"]*(1-np.exp(-b/.17))
    v["bump"] -= jump
    brake = .13 if f.pad["brake"].held else 1.
    move = (b*(.074+.18*go+.14*low)+jump)*f.knob["speed"]*brake
    v["axle"] = (v["axle"]+move)%4
    p = v["axle"]
    wheels = v["wheel"]
    if race:
        if mode==0:
            speeds = np.array([1.,1.34,.76,1.64])
        elif mode==1:
            speeds = np.array([1.32,-1.12,1.02,-1.49])
        else:
            speeds = np.array([1.,-1.,-1.,1.])*(1-2*(n//2%2))
        if flip:
            speeds = speeds[[1,0,3,2]]
        wheels += move*speeds
        if age<1.35:
            goal = p+np.array([0.,-1.,1.,2.])
            wheels += wrap(goal-wheels)*(1-np.exp(-b/.29))
        elif paired:
            wheels[2:] += wrap(wheels[:2]+2-wheels[2:])*(1-np.exp(-b/.33))
    else:
        wheels += move
        wheels += wrap(p+np.array([0.,-.77,1.,-1.77])-wheels)*(1-np.exp(-b/.31))
    wheels %= 4
    i,u = v["face"],v["road"]
    # Slats slide backwards off the axle on the snare. After the crash
    # they fall down opposite sides of the cube in ragged pairs.
    off = wrap(p-u)
    rr = abs(off-.38)
    if not race:
        width = .47+.20*low
        plank = (rr<width) & ((off*5.8+.09*np.sin(13*t))%1<.71)
        rgb[i[plank]] = c["pine"]*(.54+.32*go)
        rgb[i[(rr<width)&v["edge"]]] = c["oak"]
    snap = v["snap"]
    if snap<1.6:
        loose = abs(wrap(u-v["pin"]+v["direction"]*(.27+1.27*snap)))
        if race or flip:
            loose = np.minimum(loose,abs(2-loose))
        rgb[i[loose<.21]] = c["pine"]*(1-.49*snap)*(.42+.64*go)
        rgb[i[abs(loose-.16)<.032]] = c["hub"]*(1-.5*snap)
    # The road falls away behind the axle. The kick throws sleepers
    # towards us. Bass widens the wheel ruts, hats pick out the nails.
    k = v["kick"]
    j,d = v["lane"],v["dist"]
    rut = (d*2.6+p*v["sign"]+.3*flip)%1
    marks = (rut<.095+.15*low) & (v["low"]|bool(paired)|bool(blast))
    rgb[j[marks]] = c["oak"]*(.38+.61*go)
    if k<1.2:
        hit = abs(d-(.90-.94*k))
        rgb[j[hit<.105]] = c["pine"]*(.4+.53*go)
        rgb[j[hit<.042]] = c["hub"]*go
    if age<8:
        scatter = (d*3-age*.93+.17*v["sign"])%1
        rgb[j[scatter<.36]] = c["pine"]*blast
        rgb[j[scatter<.095]] = c["hub"]*blast
    j,r = v["rear"],v["back"]
    rut = (r*2-p*1.5)%1
    rgb[j[rut<.069+.065*low]] = c["oak"]*(.18+.48*go)
    if age<8:
        rgb[j[abs(rut-.52)<.13]] = c["rim"]*blast*.85
    # A tyre has two lips and a bright eccentric hub. The kick moves
    # the hubs out as a pair of axles, the bass stretches the contact patch.
    knock = max(0.,1-k*1.5)
    for m,pos in enumerate(wheels):
        if not race and m>1 and go<.35:
            continue
        radius = (.128,.155,.112,.14)[m]+.074*low+.046*knock+.05*blast
        dist = wrap(u-pos)
        edge = abs(dist)/radius
        band = (edge<1)&(edge>.47)
        rgb[i[band]] = c["rim"]*(.59+.36*go) if m%2==0 or (race and m==1) else c["pine"]*(.56+.42*go)
        rgb[i[edge<.47]] *= .07
        nut = abs(dist/radius-.23*np.sin(12*pos+2*m))<.17+.14*knock
        rgb[i[nut]] = c["hub"]*(.72+.31*go)
    # The two kerbs opposite each other break loose at impact.
    if age<2.4:
        line = np.abs(wrap(u-.32-.62*age))
        splinter = abs(line-1)<.14
        rgb[i[splinter]] = c["rim"]*min(1.,2.4-age)
    nails = v["edge"] & (np.cos(3.14159*u+v["step"]*3.14159)>0)
    rgb[i[nails]] += c["hub"]*min(.39,e.air*.55)*go
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))
    # A syllable snaps the free end straight before it curls back.
    v["slack"] *= np.exp(-b/.46)
    power = max(np.exp(-v["word"]/.42),h.level)
    end = (.28+.27*power+v["slack"])*f.knob["silk"]
    cloth = wrap(wheels[0]-u)-.16
    cord = (cloth>0)&(cloth<end)
    fold = np.cos(15*cloth-6*t)
    rgb[i[cord]] = c["scarf"]*((.72+.27*fold[cord,None])*(.67+.37*power)*s.hero_light)
    rgb[i[abs(cloth-end)<.047+.045*power]] = c["fringe"]*(.46+.59*power)*s.hero_light
    rgb *= min(1.,.14+3*f.energy)
