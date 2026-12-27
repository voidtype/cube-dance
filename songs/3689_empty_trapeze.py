"""Paradise Circus. Little footlights, a brass carriage that bows to nobody,
a tightrope dented by invisible feet. A single rose followspot follows each
sung syllable round the proscenium. The empty trapeze suddenly swings at
human scale on the drop, kicking up sawdust. Then two swings pass through
each other, and on the last entrance a third goes over the top."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Paradise Circus - Gui Boratto Remix", "artist": "Massive Attack, Hope Sandoval, Gui Boratto", "bpm": 126.0, "seconds": 487}
SWATCHES = {"rose": "#ff0969", "silk": "#ffadca", "velvet": "#8a034a",
            "gold": "#ffb52b", "dust": "#ec6713"}
KNOBS = {"arc": Knob(1,.48,1.24), "spot": Knob(1,.56,1.62)}
PADS = {"encore": Pad("fire","gold"), "twins": Pad("toggle","rose")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    across = np.abs(x)<np.abs(z)
    front = np.flatnonzero((z>.75)&(~cube.rails | across))
    # The unfolded lower and upper halves share the posts. The followspot
    # can go right around the arch without changing its speed at a bend.
    u = np.where(cube.posts, (2+y)*np.sign(x),np.where(y>0,4-x,x))
    u[cube.corners] = (2+y[cube.corners])*np.sign(x[cube.corners])
    floor = np.flatnonzero(cube.rails&(y<0))
    roof = np.flatnonzero(cube.rails&(y>0))
    posts = np.flatnonzero(cube.posts | cube.corners)
    axis = np.where(across,x,z)
    return dict(hero=Hero("voice",310,990), score=Score(), front=front,
                u=u[front], x=x[front], y=y[front], floor=floor, roof=roof,
                boards=axis[floor], apron=z[floor]>.72, bulbs=abs(y[floor])>.96, wire=axis[roof], upstage=z[roof]<.71,
                thin=(np.maximum(abs(x[roof]),abs(z[roof]))>.96), inside=abs(x[roof])+abs(z[roof])+abs(y[roof])-abs(axis[roof])<1.86,
                grain=cube.rng.random(len(floor)).astype(np.float32),
                posts=posts, height=y[posts], side=np.sign(x[posts]), back=z[posts]<0,
                string=(abs(x[posts])>.96)&(abs(z[posts])>.96), lace=cube.diagonals[posts], knots=cube.corners[posts],
                clock=0., pendulum=0., low=0., kick=9., snap=9., note=9.,
                aim=2., lamp=2., turn=0, act=0, start=0, entrance=99., sag=0., spin=0.)


def light(rgb,i,tone,value):
    j = np.flatnonzero(value>.01)
    rgb[i[j]] += tone*value[j,None]


def dist(u,p):
    a = np.abs(u-p)%8
    return np.minimum(a,8-a)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",310,990), kick=9., snap=9., note=9., start=0,
                 act=0, entrance=99., clock=0., low=0., sag=0., pendulum=0., aim=2., lamp=2.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["encore"].pressed:
        v.update(entrance=0., pendulum=0., act=v["act"]+1, start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=f.track.phrase.time)
    else:
        v["entrance"] += b
    age = v["entrance"]
    entrance = np.clip((10-age)/2,0.,1.)
    n = e.beats-v["start"]
    swap = 1-2*(n//8%2)
    turn = n//16%2
    act = (s.scene+v["act"])%4
    go = max(s.drive, entrance)
    build = np.clip(1-s.togo/12,0.,1.)
    power = s.light*(1-.79*build)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.21))
    v["clock"] += b
    v["note"] += b
    low,k,a,t = v["low"],v["kick"],v["snap"],v["clock"]
    if h.note:
        v["turn"] += 1
        v["note"] = 0.
        # Short leaps within a line, a sweep across the arch between lines.
        j = v["turn"]%4
        dest = (.94+2.75*h.pitch+.23*(j%2))*(1 if j<2 else -1)*swap
        v["aim"] = dest
    v["lamp"] += ((v["aim"]-v["lamp"]+4)%8-4)*(1-np.exp(-b/.19))
    v["lamp"] = (v["lamp"]+4)%8-4
    note = max(h.level,np.exp(-v["note"]/.46))
    v["spin"] += b*(.18+.49*go+.32*low)
    v["pendulum"] += b*np.pi*(.25 if act==2 or go<.4 else .5)
    angle = v["pendulum"]
    scale = max(entrance, s.storm if v["act"] else .26*go)
    arc = (.38+1.95*scale+.38*low)*f.knob["arc"]*(1-.78*build)
    seat = min(2.77,arc)*np.cos(angle)
    pair = (v["act"]>=2 and (age<12 or turn)) or f.pad["twins"].active
    # First the lamps around the ring. A pair of wheels rolls through them,
    # brakes and bows. The kick lands where the swing crossed the boards.
    i,q = v["floor"],v["boards"]
    bulbs = (abs(q*4-np.rint(q*4))<.107)&v["bulbs"]
    warm = .51+.23*np.sin(5*q+v["spin"])+.23*low
    light(rgb,i,c["gold"],bulbs*power*warm)
    wheel = .57*np.clip(1.4*np.sin(.3927*t),-1.,1.)
    bow = max(0.,np.cos(.7854*t-np.pi))**6
    ax = q-wheel
    tyres = (abs(abs(ax)-.22)<.062)&v["apron"]
    light(rgb,i,c["dust"],(abs(ax)<.17)*v["apron"]*(1-.83*bow)*power*(1-scale)*.85)
    light(rgb,i,c["gold"],tyres*(1-.85*scale)*power)
    d = abs(q-.24*swap)
    dust = (abs(d-1.5*k)<.16+.055*low)*(.09+.91*(v["grain"]>.34))
    light(rgb,i,c["silk"],dust*go*power*max(0,1-.88*k))
    # Tightrope. The wire changes from the high strand to the low one under
    # each foot. A snap sends a pair of dents running out from that foot.
    i,q = v["roof"],v["wire"]
    step = ((n%8)-3.5)*.19*swap
    v["sag"] += (low-v["sag"])*(1-np.exp(-b/.12))
    dent = abs(q-step)
    rope = (v["inside"]==(dent<.15+.43*v["sag"]))
    thread = np.where(v["upstage"],.07+.15*go,.82)
    light(rgb,i,c["velvet"],rope*v["thin"]*thread*power*(.55+.55*go))
    recoil = abs(dent-1.8*a)<.18
    light(rgb,i,c["gold"],recoil*power*go*thread)
    hat = min(1.,e.air*5)*max(0,1-abs(f.audio.beat-.51)*5)
    light(rgb,i,c["silk"],(abs(q*5-np.rint(q*5))<.13)*hat*power)
    # Hanging cords and tassels. The bass shortens one cord and lengthens
    # the other. The unseen passenger changes sides every eight beats.
    i,y,x = v["posts"],v["height"],v["side"]
    heel = -.38+.72*low*x*swap+.22*np.sin(angle+x)
    cord = v["string"]&(y>heel)&(x==swap)
    tassel = (abs(y-heel)<.123+.058*scale)
    depth = np.where(v["back"],.035+.12*scale,1.)
    light(rgb,i,c["gold"],cord*depth*power*(.48+.28*go))
    light(rgb,i,c["rose"],tassel*depth*power*(.29+.38*go))
    landing = (abs(y+1-1.65*k)<.26)&(v["lace"]|(y>-.75))
    light(rgb,i,c["dust"],landing*depth*go*power*max(0,1-k)*1.2)
    # A broad brass seat with two pale ferrules. At full scale the seat
    # travels along the entire U. The last partner swings from the roof.
    i,u = v["front"],v["u"]
    seats = [seat]
    if pair:
        seats.append(-seat)
    if v["act"]>=3 and (age<10 or act==3):
        seats.append(4+1.76*np.sin(angle))
    for j,p in enumerate(seats):
        gap = dist(u,p)
        length = .20+.24*scale+.12*entrance
        light(rgb,i,c["gold"] if j!=1 else c["dust"],(gap<length)*power*(.68+.49*scale))
        light(rgb,i,c["silk"],(abs(gap-length)<.075)*power*(.5+.36*scale))
    if entrance:
        # Rosettes turn inside out at the four knots.
        rosette = v["knots"] & (v["lace"] ^ (np.sin(angle+v["side"]*swap)>0))
        light(rgb,v["posts"],c["rose"],rosette*entrance*depth*.75)
    # Keep the singer alone in her own pool of light, even over the swing.
    gap = dist(u,v["lamp"]+.13*np.sin(.58*t))
    width = (.38+.16*note+.12*entrance)*f.knob["spot"]
    spot = np.clip((width-gap)*9,0,1)
    rgb[i] *= (1-.88*spot)[:,None]
    light(rgb,i,c["rose"],spot*s.hero_light*(.68+.48*note))
    light(rgb,i,c["silk"],(gap<width*.36)*s.hero_light*(.36+.51*note))
    rgb *= min(1.,.22+3*f.energy)
