"""Nine lives on a wall of death. The two lamps have become green eyes with
black vertical pupils. The bass growl opens them. Three claw marks tear out
with each snare, and four hot paws catch the kick. On the drop the cat falls
off the ceiling, turns over and lands, losing a life every four bars.
The second descent tumbles sideways. On nine there's only a hole edged in fire."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hellcat - Annix Remix", "artist": "MUST DIE!", "bpm": 174.0, "seconds": 228}
SWATCHES = {"fur":"#ff3900", "ember":"#c40800", "iris":"#45ff04", "glint":"#ddffac"}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # On each half of the proscenium measure from top centre round to bottom centre.
    q = np.where(abs(x)>abs(y),2-y,np.where(y>0,abs(x),4-abs(x)))
    front = np.flatnonzero(z>.78)
    floor = np.flatnonzero((y<-.75)&((abs(x)>.72)|(z>.75)))
    over = np.flatnonzero((y>.79)&(abs(x)>.68))
    return dict(score=Score(), hero=Hero("bass",46,245), front=front, q=q[front],
                side=np.sign(x[front]), diag=cube.diagonals[front], grain=cube.rng.random(cube.n).astype(np.float32),
                outer=(abs(x[front])>.93), post=cube.posts[front], floor=floor, over=over,
                x=x, y=y, z=z, rear=np.flatnonzero(cube.posts&(z<0)),
                time=0., start=0, kick=9., tear=9., note=9., blink=1, rev=0., leap=0, flip=1, rounds=0)


def paint(rgb,i,col,level):
    k = np.flatnonzero(level>.018)
    rgb[i[k]] += level[k,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",46,245),time=0.,start=0,kick=9.,tear=9.,note=9.,
                 blink=1,rev=0.,leap=0,flip=1,rounds=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,leap=0,flip=1,rounds=s.drops)
        if f.track and f.track.phrase:
            parts = f.track.phrases
            v["rounds"] = max(s.drops,sum(part.kind=="chorus" and (not j or parts[j-1].kind!="chorus")
                                          for j,part in enumerate(parts) if part.time<=(f.track.elapsed or 0)))
    v["time"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["tear"] = 0. if e.snap else v["tear"]+b
    if e.snap:
        v["flip"] *= -1
    v["note"] += b
    if h.note:
        v.update(blink=-v["blink"],note=0.)
    v["rev"] += (h.level-v["rev"])*(1-np.exp(-b/.24))
    rev = max(v["rev"],.75*e.rumble)
    roar = np.exp(-v["note"]/.39)
    n = e.beats-v["start"]
    turn = n//8%2
    burst = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,burst)
    # One new attempt each sixteen beats. A quiet break brings back all nine.
    hunting = s.drops and (s.storm>.44 or go>.52) and s.since<195
    if hunting and e.beat:
        v["leap"] = min(8,n//16)
    life = v["leap"] if hunting else 0
    second = v["rounds"]%2==0 and v["rounds"]>0
    ghost = life==8
    t = v["time"]
    p = (s.since%16) if hunting else 12.
    if ghost:
        p = s.since%8
    drop = min(1.,p/(2.1-.095*life))
    dive = drop*drop
    return_up = min(1.,max(0.,(p-3)/4))
    landing = max(0.,1-abs(p-(2.1-.095*life))/.88)
    height = (1.24+.13*np.sin(.7*t)) + (1.45+.057*life)*dive*(1-return_up)
    if not hunting:
        height = 1.63+.33*np.sin(.31*t)-.42*e.lift
    elif p>=7:
        height = 1.89+(.32+.23*turn)*np.sin(.84*t)+.23*e.thump
    i = v["front"]
    q,side = v["q"],v["side"]
    # Opposite banks of the cage roll past one another in the air.
    roll = np.sin(np.pi*drop)*(1.18 if second else .61)*(-1 if life%2 else 1)
    if second:
        height = 4-height
    gaze = height + side*(roll+.11*v["blink"]*roar+.09*np.sin(.86*t))
    d = q-gaze
    away = abs(d)
    fur = c["fur"]
    # Two pointed ears made from the actual corner cross-bracing.
    ear = ((q<1.17) if not second else (q>2.83)) & v["diag"]
    paint(rgb,i,fur,ear*(.47+.41*e.air+.24*roar))
    ruff = .43+.16*rev+.19*burst
    rag = v["grain"][i]
    outline = abs(away-ruff)
    rim = np.clip((.215+.12*go+.08*rag-outline)*8,0,1)
    rim *= (away>.29)*(.48+.24*go+.22*rev)
    if ghost:
        rim = np.clip((.35+.14*roar-abs(away-.66-.19*rag-.24*rev))*7,0,1)
    paint(rgb,i,fur,rim)
    if ghost:
        paint(rgb,i,c["iris"],(outline<.073)*(away>.56)*roar)
    # Nine scars along the outside of one foreleg. A life goes out on impact.
    steps = (q-1.18)*5.48
    marks = (v["outer"] & v["post"] & (side==(-1 if second else 1)) &
             (steps>0) & (steps<9-life-int(hunting and drop>=1)) & (steps%1<.48))
    rgb[i[v["outer"] & v["post"] & (side==(-1 if second else 1))]] *= .13
    paint(rgb,i,fur,marks*.96)
    # Three hooked scratches from the snare, in towards the eyes. Bass
    # backfires into the pair of shoulder rails behind the ears.
    a = v["tear"]
    if a<1.1:
        scratch = abs(q-(2.-v["flip"]*(1.35-1.7*a)))
        slash = (scratch<.68) & ((scratch*4.2)%1<.57)
        paint(rgb,i,fur,slash*(.28+.72*go)*min(1.,(1.1-a)*2))
    j = v["over"]
    z = v["z"][j]
    flame = (.27+.85*rev+.53*roar+.45*burst)
    tip = 1-z
    neck = (tip<flame)&(tip>.28)&((v["x"][j]*v["blink"]>0)|turn|bool(burst))
    paint(rgb,j,fur,neck*(.33+.53*rev+.31*roar)*(.38+.62*go))
    # Paw prints on four ends of the floor runners, with a pad and three toes.
    j = v["floor"]
    z = np.where(v["z"][j]>.75, np.minimum(abs(v["x"][j]),v["z"][j]), v["z"][j])
    k = min(1.,v["kick"])
    pad = abs(z)-(.82-.65*k*k)
    toes = (pad>.24)&(pad<.65)&((pad*7.5)%1>.43)
    weight = max(landing,burst*.66,1-k)
    paint(rgb,j,fur,((abs(pad)<.185+.13*landing)|toes)*weight*(.34+.72*go))
    # A long reverse skid is visible only in the air and after a heavy landing.
    j = v["rear"]
    line = abs(2-v["y"][j]-height)
    paint(rgb,j,c["ember"],(line<.14+.32*rev+.24*burst)*go*(.42+.32*rev+.26*burst))
    if burst or landing:
        j = v["over"] if second else v["floor"]
        paint(rgb,j,c["ember"],(abs(v["z"][j])<.66)*(.68*burst+.32*landing))
    rgb *= s.light*(.14+.86*min(1.,max(0.,s.togo/9)))
    # Black sockets with bright, divided green lenses. A note changes the
    # leading eye and snaps both pupils to narrow slits. The ninth falls through.
    pupil = .08-.058*roar+.015*h.pitch
    radius = .19+.105*rev+.083*roar+.055*burst
    eye = (away<radius)&(away>pupil)
    rgb[i[away<(.55 if ghost else radius+.055)]] = 0
    if not ghost:
        glare = (.65+.37*rev+.42*roar)*s.hero_light*(.72+.28*(side==v["blink"]))
        paint(rgb,i,c["iris"],eye*glare)
        paint(rgb,i,c["glint"],eye*(d>radius-.072)*(.51+.49*roar)*s.hero_light)
    rgb *= min(1.,.18+3.6*f.energy)
