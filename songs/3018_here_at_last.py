"""An old lift out of order. Each piano note moves the shadow of a tired
climber up another stair. Behind the rattling brass grille a warm car rises
floor by floor, with its counterweight going down the other side.
At last the red jewel turns green and the lattice concertinas open. A room
of mirrors races away from us. On subsequent arrivals the gate pulls to
one side, the mirrors flip overhead and finally the lift runs in reverse."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"The Time Is Here At Last (feat. Hybrid Minds)", "artist":"Etherwood", "bpm":172.0, "seconds":379}
SWATCHES = {"brass":"#ce6818","lamp":"#ff1203","here":"#0bff79","toast":"#ffb52e",
            "mirror":"#fff0bd","wire":"#819aab"}
KNOBS = {"floors":Knob(1.,.5,1.6),"rattle":Knob(1.,0.,2.)}
PADS = {"call":Pad("fire","here"),"gate":Pad("hold","brass")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # On the horizontal beams two slats lean in opposite directions
    # on the two halves of the truss.
    post = np.flatnonzero(cube.posts)
    gate = np.flatnonzero(cube.rails & (abs(z)>.80))
    way = np.flatnonzero(cube.rails & (abs(z)<=.80))
    corner = np.flatnonzero(cube.corners)
    return dict(hero=Hero("lead",420,1170),score=Score(),
                posts=(post,(y[post]+1)*.5,x[post]>0,z[post]>0,abs(x[post])+abs(z[post])>1.86),
                gate=(gate,x[gate],y[gate]>0,z[gate]>0,np.sign(abs(y[gate])-.92)),
                way=(way,z[way],y[way]>0,np.sign(x[way])),
                trim=(corner,x[corner]>0,y[corner]>0,z[corner]>0,cube.diagonals[corner]),
                t=0., piano=9.,step=0, kick=9.,snare=9.,start=0,trip=0,arrive=999.,
                side=False,low=0.,busy=0.,speed=0.,floor=.12,echo=0.)


def stripe(x,w):
    return np.clip(.5+80*(w-abs(x)),0,1)


def paint(rgb,idx,col,ink):
    a = np.flatnonzero(ink>.006)
    if a.size:
        rgb[idx[a]] += col*ink[a,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",420,1170),piano=9.,step=0,kick=9.,snare=9.,
                 start=0,trip=0,arrive=999.,busy=0.,echo=0.,floor=.12,low=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["arrive"] += b
    if s.drop or f.pad["call"].pressed:
        v.update(arrive=0.,start=e.beats,trip=max(1,s.drops))
        ph = getattr(f.track,"phrases",None)
        if s.drop and ph:
            v["trip"] = sum(p.kind=="chorus" and (j==0 or ph[j-1].kind!="chorus")
                            for j,p in enumerate(ph) if p.time<=(f.track.elapsed or 0)+.1) or v["trip"]
    t,a,n = v["t"],v["arrive"],e.beats-v["start"]
    k = v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    clap = v["snare"] = 0. if e.snap else v["snare"]+b
    if e.snap:
        v["side"] = not v["side"]
    v["piano"] += b
    if h.note or (h.on and abs(h.pitch-v.get("pitch",0.))>.17 and v["piano"]>.35):
        v.update(piano=0.,step=(v["step"]+1)%12,pitch=h.pitch)
    note = max(np.exp(-v["piano"]/.66),.66*h.level)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = v["low"]
    rise = np.clip(1-s.togo/48,0,1)
    land = np.clip((12-a)/3,0,1)
    v["busy"] += (s.drive-v["busy"])*(1-np.exp(-b/.95))
    go = max(land,v["busy"])
    if not v["trip"] and s.opened<48:
        go *= .24+.76*s.opened/48
    # The music may briefly lose its drums between two rooms.
    v["echo"] += (float(v["trip"]>0 and s.calm<6)-v["echo"])*(1-np.exp(-b/2))
    room = max(land,v["echo"])*(1-rise)
    phase = (s.scene+v["trip"])%4
    v["speed"] += b*(.016+.105*go+.076*low)*f.knob["floors"]
    travel = v["speed"]*(-1 if v["trip"]==4 else 1)
    target = .14+.72*rise if rise else .15+.68*(.5-.5*np.cos(travel*1.7))
    if not v["trip"] and not rise:
        target = .12+.055*(v["step"]%9)
    v["floor"] += (target-v["floor"])*(1-np.exp(-b/1.55))
    opening = room*(.18+.82*min(1.,a/2.6)**.7)
    if a>12:
        opening *= .54+.34*np.cos(.39*t)+.12*e.thump
    if f.pad["gate"].held:
        opening = 0.
    weight = (.30+.58*go+.32*land)
    light = s.light*(1-.73*np.clip(1-s.togo/9,0,1))

    # The cables strum and the counterweight answers the car. The piano
    # walks a black notch with a glint on its leading edge up the lit side.
    i,u,right,front,wire = v["posts"]
    slant = .022*np.sin(16*u+t*3.1)*f.knob["rattle"]*e.air
    side = right ^ bool(n//16%2)
    floor = v["floor"]
    if room>.4:
        floor = .5+.33*np.sin(3.14*travel)
    cab = np.where(side,1-floor,floor)
    distance = u-cab+slant
    stair = (v["step"]%6+.5)/6
    shadow = abs(u-stair)<.095
    near = (right==(v["step"]>=6)) & front
    facing = np.where(front,1.,.09+.34*room).astype(np.float32)
    body = stripe(distance,.078+.065*low+.036*land)*(~(near & shadow))*facing
    paint(rgb,i,c["toast"],body*(.44+.46*go+.25*land))
    paint(rgb,i,c["wire"],wire*front*(abs(distance)>.25)*(u>cab)*(u<cab+.45)*(.20+.22*e.air)*facing)
    paint(rgb,i,c["mirror"],stripe(abs(distance)-.116-.066*low,.017)*facing*weight)
    # The kick pulls the cable out in one stroke. A second bank of
    # lifts runs the opposite way in the mirror.
    if k<1.15:
        sweep = np.where(side & (phase!=2),u,1-u) if phase!=3 else abs(2*u-1)
        pull = stripe(sweep-1.17*k,.112+.035*land)
        paint(rgb,i,c["here"] if room>.45 else c["brass"],pull*facing*weight*(.12+.88*go))
    if land or (room>.46 and n//8%2):
        paint(rgb,i,c["toast"],stripe(u-(1-cab),.065+.036*land)*facing*weight)

    # Gate folds into the jambs. On alternate arrivals a single long
    # grille folds all the way over to one side.
    j,x,top,face,lean = v["gate"]
    tilt = (.046+.036*e.crack)*lean
    single = v["trip"] in (2,4) and room>.1
    door = (1+x*(1 if v["trip"]==2 else -1))*.5 if single else abs(x)
    reveal = np.where(face,opening,.86*opening)
    fold = (door-reveal+tilt*(1-reveal))/(1.12-reveal)
    folds = fold*(8 if single else 4)+.2*e.crack*f.knob["rattle"]
    brass = stripe(folds-np.rint(folds),.164)*(door>reveal)
    panel = np.where(face,1.,.07+.33*room)
    paint(rgb,j,c["brass"],brass*panel*(.39+.54*go))
    paint(rgb,j,c["toast"],stripe(door-reveal,.055)*panel*(.4+.58*go))
    # Snare ricochets in the mirrors, seen first in the threshold.
    if clap<1.26:
        glint = np.where(top ^ v["side"],x,-x)
        ribbon = stripe(glint+.81-1.58*clap,.19+.045*low)
        paint(rgb,j,c["mirror"],ribbon*panel*weight*(.1+.9*go))
    if room>.02:
        inside = stripe(abs(x)-.47-.19*np.sin(3.14*travel),.11+.065*land)
        paint(rgb,j,c["toast"],inside*panel*room*(.62+.43*land)*min(1.,a/2.5))
    depth,z,ceiling,sign = v["way"]
    rail = z*.61+(.13*sign if phase%2 else 0)+travel*np.where(ceiling,1.,-1.)
    far = stripe(rail-np.rint(rail),.075+.036*low)
    paint(rgb,depth,c["brass"],far*weight*(.64+.31*room)*(ceiling | (room>.2) | (n//8%2==1)))
    if room>.04:
        streak = stripe(z-1+2*(k%1),.18+.095*land)*(k<1)
        paint(rgb,depth,c["mirror"],streak*room*(.51+.39*land))
    q,right_,high,front_,lace = v["trim"]
    bank = (right_ ^ high)==bool(n//8%2)
    paint(rgb,q,c["brass"],lace*bank*front_*(.25+.5*low))
    paint(rgb,q,c["here"],(~lace)*front_*(high ^ (v["trip"]==3))*room*.77)
    rgb *= light

    # Piano and indicator remain visible until the very last beat.
    paint(rgb,i,c["mirror"],stripe(u-stair-.026,.066+.037*note)*near*(.56+.68*note)*s.hero_light)
    bulb = stripe(x,.085+.041*note+.108*land)*face*top
    rgb[j] *= (1-bulb[:,None])
    paint(rgb,j,c["here"] if room>.46 else c["lamp"],bulb*(.72+.48*note)*s.hero_light)
    rgb *= min(1.,.22+3.4*f.energy)
