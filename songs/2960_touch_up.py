"""Hideous. A cracked gilt icon looks out of the front. A loaded brush
answers each growl and drags one eye down the cheek. Snare chips fly off
the frame. The sheet drops and the pink mouth eats the gold, tooth by
tooth. At later unveilings even the eyes and beard swap places."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Hideous - Black Sun Empire VIP", "artist": "Black Sun Empire, Noisia", "bpm": 174.0, "seconds": 397}
SWATCHES = {"gilt":"#ffbb42","umber":"#aa4212","rose":"#ff1679","flesh":"#ff815c","milk":"#fff0c9"}
KNOBS = {"bristles":Knob(1,.45,1.65),"jaw":Knob(1,.4,1.4)}
PADS = {"daub":Pad("fire","rose"),"invert":Pad("toggle","gilt")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    front=(z>0)&~(cube.rails&(abs(z)<abs(x)))
    # Distance along the forehead and down each cheek. Lips use it upside down.
    i=np.flatnonzero(front)
    j=np.flatnonzero(cube.rails&(abs(z)<abs(x)))
    u=np.where(cube.posts | cube.corners,2-y,abs(x))
    u=np.where(cube.rails & (y<0),4-abs(x),u)
    lane=np.zeros(cube.n,np.float32)
    for run in cube.runs:
        lane[run]=cube.rng.uniform(-1,1)
    grain=cube.rng.random(cube.n).astype(np.float32)
    return dict(hero=Hero("bass",55,275),score=Score(),front=i,side=j,u=u[i],y=y[i],
                sign=np.sign(x[i]),lane=lane[i],grain=grain[i],depth=(1-z[j])*.5,
                quadrant=np.sign(y[j]*x[j]),diagonal=cube.diagonals[i],spots=grain[j],
                back=np.flatnonzero((z<0)&cube.corners&cube.diagonals),
                t=0.,start=0,version=0,paint=9.,chew=9.,chip=9.,
                eye=1,aim=.5,bass=0.,hand=1,damage=0.,)


def paint(rgb,i,col,a):
    take=np.flatnonzero(a>.015)
    rgb[i[take]]+=col*a[take,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",55,275),paint=9.,chew=9.,chip=9.,damage=0.,start=0,version=0,t=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,version=s.drops,damage=1.)
        if f.track and f.track.phrase:
            v["version"]=sum(p.kind=="chorus" and (k==0 or f.track.phrases[k-1].kind!="chorus")
                             for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.1)
    n=e.beats-v["start"]
    v["t"]+=b
    v["chew"]=0. if e.kick or s.drop else v["chew"]+b
    v["chip"]=0. if e.snap else v["chip"]+b
    if e.snap:
        v["eye"]*=-1
    v["paint"]+=b
    if h.note or f.pad["daub"].pressed or s.drop:
        v.update(aim=h.pitch,hand=-v["hand"],paint=0.)
        v["damage"]=min(1.,v["damage"]+.09)
    v["damage"]*=np.exp(-b/(58 if s.drive>.4 else 12))
    v["bass"]+=(min(1.,.6*e.rumble+.55*h.level)-v["bass"])*(1-np.exp(-b/.14))
    t,low=v["t"],v["bass"]
    unveil=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,unveil)
    wild=max(unveil,s.storm if s.drops and s.drive>.4 else 0.)
    act=(s.scene+v["version"])%5
    flip=bool(f.pad["invert"].active) ^ (wild>.55 and (act==3 or act==4 and n//8%2==1))
    damage=max(wild,v["damage"]*min(1.,t/62))
    beat=v["chew"]
    bite=np.exp(-beat/.43)
    i,j=v["front"],v["side"]
    q,sign,lane=v["u"],v["sign"],v["lane"]
    u=4-q if flip else q
    y=v["y"]*(-1 if flip else 1)
    d=v["depth"]
    # Leaf laid in uneven sheets. The snare knocks the flakes into depth.
    edge=np.minimum(u,4-u)
    crack=(np.sin(31*q+lane*1.3)+np.sin(13*q)>.98)|(v["grain"]>.94)
    frame=(abs(edge-1)<.36)&~crack
    holes=(np.sin(edge*17-3.1*t*go+sign)>-.28)
    paint(rgb,i,c["umber"],frame*(.35+.41*low)*(1-.89*wild*holes))
    paint(rgb,i,c["gilt"],frame*(v["diagonal"]|(lane>.43))*(.39+.38*bite)*(1-wild*holes))
    dust=abs(d-v["chip"]*1.18)
    bank=v["quadrant"]==v["eye"]
    paint(rgb,j,c["gilt"],(dust<.19)*bank*(v["spots"]<.66)*(.38+.57*go))
    paint(rgb,j,c["umber"],(d<.08+.38*low)*(~bank)*(.4+.56*go))
    rgb[v["back"]]+=c["gilt"]*(.5*e.crack*go)
    # The forehead sprouts whiskers, uneven on the four rods of the truss.
    reach=.08+.26*damage+.12*low
    hairs=(np.sin(u*53+lane*3+t*1.8)>-.25)
    beard=(u<reach)&hairs
    paint(rgb,i,c["umber"],beard*(.65+.28*damage))
    # The dust sheet falls, with the wet pink hem still clinging to one corner.
    if s.since<2.3 or s.togo<8:
        centre=1.14-1.25*s.since if s.since<2.3 else 1.1-.22*s.togo
        fold=y-centre+.16*lane+.13*sign
        paint(rgb,i,c["milk"],(abs(fold)<.28)*(.54+.24*lane))
        paint(rgb,i,c["rose"],(abs(fold+.28)<.07)*.93)
    # Chew up both sides. Teeth come out of the gilt and snap into the lip.
    jaw=(.27+.35*low+.34*go*bite+wild*(.78+.44*np.sin(t*1.55+sign)))*f.knob["jaw"]
    if act==2:
        jaw*=1+sign*.32*damage
    if act==0 and wild>.5:
        jaw+=.48*(sign==v["eye"])
    lip=4-u-jaw-.08*lane
    rgb[i[abs(lip)<.29]]*=.04
    paint(rgb,i,c["rose"],(abs(lip)<.17+.05*wild)*(.8+.34*low))
    gum=(lip<-.28)&(lip>-.59-.42*wild)
    teeth=np.sin((lip+lane*.028)*22+sign*1.9)>.1
    paint(rgb,i,c["flesh"],gum*(~teeth)*(.09+.24*wild))
    paint(rgb,i,c["milk"],gum*teeth*(.18+.59*wild+.16*bite))
    if wild>.1:
        # Chunks of gilt shoot down alternate side rails with each bite.
        chip=(abs(d-1.3*beat)<.27)&(np.sin(22*d+v["quadrant"]*2)>.0)
        paint(rgb,j,c["rose"],chip*wild)
        paint(rgb,j,c["gilt"],(d<.25+.5*low)*(v["spots"]>.71)*wild*.64)
    rgb*=s.light*(.16+.84*min(1.,max(0.,s.togo/8)))
    # Eye sockets. One slips off the forehead while the other watches the brush.
    age=v["paint"]
    shift=.15*np.sin(.53*t)+.16*(v["aim"]-.5)
    lost=sign==(-1 if act in (1,3) else 1)
    eye=.48+shift*sign+lost*damage*(.68+.65*low+.4*np.sin(.71*t))
    r=abs(u-eye)
    width=.244+.045*damage+.064*unveil
    lid=r<width+.091
    rgb[i[lid]]*=.06
    pupil=abs(u-eye-.066*v["eye"])
    paint(rgb,i,c["milk"],(r<width)*(pupil>.114)*(.64+.36*h.level)*s.hero_light)
    paint(rgb,i,c["rose"],(pupil<.037)*s.hero_light)
    # A palette knife's worth of fresh paint on a single broad brush.
    if age<1.85:
        along=age/1.85
        pos=.72+(2.1+v["aim"])*along**.69
        if n//16%2:
            pos=3.8-pos
        bristle=u-pos+.17*lane
        load=(sign==v["hand"])*(1-along**3)*s.hero_light
        paint(rgb,i,c["rose"],(abs(bristle)<.29*f.knob["bristles"])*load)
        paint(rgb,i,c["flesh"],(abs(bristle-.23)<.12)*load)
        paint(rgb,i,c["milk"],(abs(bristle-.36)<.065)*load)
    rgb*=min(1.,.22+f.energy*3.4)
