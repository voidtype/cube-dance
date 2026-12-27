"""The Giver. A pear tree trained along the truss, its jade branches bending
with the bass. One gold pear ripens per sung call. On the drop they all let
go, bounce off the ground and roll into a heap between the roots. The second
crop falls upwards. In the last harvest one tree gives to the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Giver - Original Mix", "artist": "Duke Dumont", "bpm": 124.0, "seconds": 389}
SWATCHES = {"leaf": "#00cd68", "wood": "#017448", "pear": "#ff7500", "sun": "#fff68a"}
KNOBS = {"fruit": Knob(1., .62, 1.43), "bend": Knob(1., .1, 1.9)}
PADS = {"harvest": Pad("fire", "pear"), "invert": Pad("toggle", "leaf")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Each of six spurs has a height, one side, and an order of ripening.
    spurs = np.array([.22,.66,-.31,.61,-.25,.14],np.float32)
    hand = np.array([-1,1,1,-1,-1,1],np.float32)
    return dict(score=Score(), hero=Hero("voice",295,740), x=x,y=y,z=z,spurs=spurs,hand=hand,
                rim=np.flatnonzero(cube.rails & (z>-.33)), joint=np.flatnonzero(cube.corners & (z>0)),
                post=np.flatnonzero(cube.posts), front=z>.8, diag=cube.diagonals,
                side=np.sign(x), twig=(abs(x)>.92), lane=(abs(z)>.92),
                u=np.where(abs(x)<abs(z),x,z), ripe=np.array([.86,.34,0,0,0,0],np.float32),
                age=80., season=0, note=8., chosen=0, pitch=.5, start=0, time=0.,
                bass=0., kick=9., clap=9., wind=1, flower=0)


def light(rgb, i, tone, strength):
    j = np.flatnonzero(strength>.008)
    rgb[i[j]] += tone*strength[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,740),age=80.,season=0,note=8.,start=0,time=0.,
                 kick=9.,clap=9.,bass=0.,chosen=0,flower=0)
        v["ripe"][:] = 0.
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    v["time"] += dt
    v["age"] += dt
    v["note"] += dt
    v["clap"] = 0. if e.snap else v["clap"]+dt
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+dt
    if e.snap:
        v["wind"] *= -1
    if s.drop or f.pad["harvest"].pressed:
        v.update(age=0.,season=v["season"]+1,start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["season"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                    for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)))
        v["ripe"][:] = 1.
    t,k,clap,age = v["time"],v["kick"],v["clap"],v["age"]
    n = e.beats-v["start"]
    reverse = (v["season"]==2) ^ f.pad["invert"].active
    twist = v["season"]>=3 and age<32
    act = (s.scene+v["season"])%4
    swap, pair = n//8%2,n//16%2
    crop = min(1.,max(0.,(10-age)/2))
    go = max(s.drive,crop)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-dt/.13))
    low = v["bass"]
    bend = (.08+.18*low)*f.knob["bend"]
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.19 and v["note"]>.35):
        v["flower"] += 1
        index = (v["flower"]*(5 if swap else 1)+2*int(h.pitch*3))%6
        if index==v["chosen"]:
            index = (index+1)%6
        v.update(chosen=index,pitch=h.pitch,note=0.)
        v["ripe"][index] = 1.
    v["ripe"] *= np.exp(-dt/(5.5 if go>.5 else 3))
    bloom = max(h.level,np.exp(-v["note"]/.63))
    # The roots fork from the middle on a kick. The clap shakes a branch
    # right along the top and the hats turn its leaves edge on.
    i = v["rim"]
    side, u, front = v["side"][i],v["u"][i],v["front"][i]
    along = np.where(front,abs(u),1.68-u)
    top = (v["y"][i]>0)^reverse
    if twist:
        top ^= side>0
    spread = along-2.5*k
    sap = np.clip(1.2-abs(spread)*2.4,0.,1.)*max(0.,1.-k*.85)
    fork = np.cos(along*13-4*low+pair*1.6)
    light(rgb,i,c["wood"],(~top)*(fork>.05)*(along<.42+1.42*low)*(.35+.64*go)*(front | (side==v["wind"])))
    light(rgb,i,c["leaf"],(~top)*sap*(.35+.92*go))
    gust = np.abs(u*v["wind"]+.86-min(2.,clap*2.7))
    flutter = min(1.,e.air*3.5)*max(0.,1-abs(f.audio.beat-.52)*5)
    bud = np.cos((16+4*swap)*along+.7*np.sin(t)+3.1*flutter)
    light(rgb,i,c["leaf"],top*(bud>.03)*(front | (side==v["wind"]))*(.57+.4*go))
    light(rgb,i,c["sun"],top*(gust<.32)*(front | (side==v["wind"]))*max(0.,1-clap)*(.4+.65*go))
    light(rgb,i,c["pear"],top*(bud<-.64)*flutter)
    # Sapwood along a single rod. A bass note bows the six distinct spurs.
    j = v["post"]
    hand, near = v["side"][j],v["front"][j]
    y = v["y"][j]*(-1 if reverse else 1)
    if twist:
        y = np.where(hand>0,-y,y)
    wave = np.cos(11*y+1.25*t+hand*1.7)
    leaf = (wave>.38) & v["twig"][j]
    branch = v["lane"][j] & (~v["twig"][j])
    light(rgb,j,c["wood"],branch*(y<.54)*near*.68)
    light(rgb,j,c["leaf"],leaf*(y<.61+low*.28)*(.55+.43*low)*np.where(near,1.,.62*go*(hand==v["wind"])))
    # Fruit detaches in order from the outer boughs. Heights are in half
    # edges. Accelerate to the floor, bounce twice and roll to the centre.
    settled = np.zeros_like(u)
    fruit = np.zeros_like(y)
    shine = np.zeros_like(y)
    pip = np.zeros_like(u)
    for m,(level,direction) in enumerate(zip(v["spurs"],v["hand"])):
        chosen = m==v["chosen"]
        weight = max(v["ripe"][m],.72*crop)
        if weight<.34 and not chosen:
            continue
        fresh = bloom if chosen else 0.
        sway = np.sin(1.45*t+m*1.3) if act!=2 else direction*np.sin(t*1.57)
        height = level-.65*bend+(.05+.04*pair)*sway+.13*e.crack*direction*v["wind"]
        height = min(.69,max(-.65,height))
        width = (.061+.074*weight+.105*fresh+.032*crop)*f.knob["fruit"]
        fall = age-.28*m if age<8.0 else -1.
        if fall>=0:
            land = np.sqrt((height+.75)/1.8)
            after = fall-land
            if after<0:
                height -= 1.8*fall*fall
            else:
                bounce = max(0.,1-(after/.38-1)**2)*.38+max(0.,1-((after-.76)/.22-1)**2)*.13
                height = -.75+bounce
                centre = max(.135+.25*(m//2)+.045*e.thump,.86-.58*after)
                size = np.clip((.114+.022*fresh-abs(u-direction*centre))*48,0.,1.)*(~top)*front
                settled = np.maximum(settled,size)
                pip = np.maximum(pip,size*(abs(u-direction*centre)<.048)*(.6+.6*fresh))
                if after>1.17:
                    if not chosen or fresh<.2:
                        continue
                    height = level-.08
        d = y-height
        # Round belly across the post and a narrow stem above.
        reach = width*np.where(v["twig"][j],1.,.73)
        shape = ((abs(d)<reach) | ((d>0)&(d<width*1.55)&branch)) & (hand==direction)
        fruit = np.maximum(fruit,shape*(.38+.62*weight)*np.where(near,1.,.55*go*(crop or (pair and m%2==swap))))
        shine = np.maximum(shine,(abs(d+.03)<width*.56)*shape*near*(.18*weight+.9*fresh+.45*crop))
    joint = v["joint"]
    high = (v["y"][joint]>0)^reverse
    if twist:
        high ^= v["side"][joint]>0
    light(rgb,joint,c["leaf"],v["diag"][joint]*np.where(high,e.crack,e.thump)*go*(v["side"][joint]==v["wind"]))
    light(rgb,joint,c["pear"],(~high)*(~v["diag"][joint])*crop*.85)
    rgb *= s.light*(1-.27*bloom)*(.20+.80*min(1.,max(0.,s.togo/8)))
    ripe = s.hero_light*(.38+.62*min(1.,max(0.,s.togo/6)))
    light(rgb,j,c["pear"],fruit*ripe)
    light(rgb,j,c["sun"],shine*ripe)
    light(rgb,i,c["pear"],settled*crop*1.2)
    light(rgb,i,c["sun"],pip*crop*.8)
    rgb *= min(1.,.19+3.6*f.energy)
