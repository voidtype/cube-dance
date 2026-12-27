"""A black locomotive picked out in gold on a railway turntable. The two ends of the
bridge move together around the pit. A huge direction indicator over the doors copies
the turn and Gloria's voice throws the headlamp ahead of it. Kicks shove the ratchet
on, bass opens the shutters, and percussion rattles them back down. The bridge runs
away on the chorus. On its return the indicator tears free and spins the other way."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Turn The Beat Around", "artist": "Gloria Estefan", "bpm": 130.04, "seconds": 234}
SWATCHES = {"door":"#e20a04","brick":"#9d0813","brass":"#ff9f00","lamp":"#fff3ae","copper":"#ff3b00"}
KNOBS = {"gears": Knob(1.,.4,1.75), "beam": Knob(1.,.5,1.65)}
PADS = {"reverse": Pad("toggle","brass"), "whistle": Pad("fire","lamp")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    floor=np.flatnonzero((y<0)&~cube.posts)
    door=np.flatnonzero(cube.posts)
    roof=np.flatnonzero((y>0)&~cube.posts)
    face=np.flatnonzero(z>.79)
    # One unit per side and zero at the centre of the audience rail.
    pit=(np.arctan2(x,z)*(2/np.pi)).astype(np.float32)
    dial=(np.arctan2(x,-y)*(2/np.pi)).astype(np.float32)
    return dict(hero=Hero("voice",395,1230),score=Score(),floor=floor,door=door,roof=roof,face=face,
                pit=pit,dial=dial,y=y,side=np.sign(x),front=z>.74,
                far=np.where(z>.74,1.,.094).astype(np.float32),
                track=(abs(y)>.95),cross=cube.diagonals,bank=(x>0)*1+(z<0)*2,
                time=0.,wheel=0.,pointer=0.,kick=9.,clap=9.,call=9.,blast=9.,
                catch=0.,sign=1,step=0,start=0,low=0.,tilt=0.,pulse=np.zeros(4,np.float32))


def dist(x):
    return np.abs(x-4*np.rint(x*.25))


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",395,1230),time=0.,wheel=0.,pointer=0.,kick=9.,clap=9.,
                 call=9.,blast=9.,catch=0.,sign=1,step=0,start=0,low=0.,tilt=0.)
        v["pulse"].fill(0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    v["time"]+=b
    t=v["time"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.11))
    if s.drop:
        v.update(wheel=0.,pointer=0.,start=e.beats,catch=0.,blast=0.)
        v["pulse"][:]=1.
    n=e.beats-v["start"]
    act=(s.scene+s.drops)%4
    turn=(1 if n//16%2==0 else -1)*(-1 if f.pad["reverse"].active else 1)
    if s.drops%2==0 and s.drops:
        turn*=-1
    answering=n//8%2
    rush=min(1.,max(0.,(12-s.since)/4))
    go=max(rush,s.drive)
    race=max(rush,go*s.storm)
    low=v["low"]
    if e.kick:
        v["catch"]+=.23 if act in (0,2) else .36
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["blast"]=0. if f.pad["whistle"].pressed else v["blast"]+b
    if e.snap:
        v["sign"]*=-1
    v["call"]+=b
    if h.note:
        v["step"]+=1
        v["call"]=0.
        v["tilt"]=h.pitch
    k,clap=v["kick"],v["clap"]
    # Spring ratchet, free run and a cam which trips each door in passing.
    impulse=v["catch"]*(1-np.exp(-b/.13))
    v["catch"]-=impulse
    travel=(b*(.06+.08*go+.54*race+.28*rush)+impulse*go)*turn*f.knob["gears"]
    v["wheel"]=(v["wheel"]+travel)%4
    v["pointer"]=(v["pointer"]+travel*(-1 if s.drops>=2 else 1))%4
    w=v["wheel"]
    v["pulse"]*=np.exp(-b/.54)
    for j,stop in enumerate((-.5,.5,-1.5,1.5)):
        if dist(stop-w)<.105 or dist(stop-w-2)<.105:
            v["pulse"][j]=1.
    if e.snap:
        v["pulse"][int(v["sign"]>0)]=1.
        v["pulse"][int(v["sign"]<0)+2]=.86
    voice=max(h.level,.98*np.exp(-v["call"]/.35))
    dim=s.light*min(1.,max(.22,s.togo/8))*(.86+.14*rush)
    def add(i,colour,w):
        keep=np.flatnonzero(w>.016)
        if keep.size:
            ix,amt=i[keep],w[keep].astype(np.float32)
            for ch,scale in enumerate(c[colour]):
                rgb[ix,ch]+=scale*amt

    # The locomotive has a black boiler, a gold rim at either end, a hot
    # firebox behind and sleepers clanking out beneath the leading wheels.
    i=v["floor"]
    p=v["pit"][i]
    lead,tail=dist(p-w),dist(p-w-2)
    near=np.minimum(lead,tail)
    metal=v["far"][i]
    add(i,"brass",((near>.122)&(near<.208+.083*low))*(.48+.35*go)*(.19+.81*metal))
    add(i,"door",(tail<.085)*(.42+.49*low)*(.21+.79*metal))
    add(i,"lamp",(lead<.095)*(.64+.26*e.thump))
    ties=np.abs(np.sin(6*np.pi*p))<.34
    add(i,"brick",ties*(near>.35)*v["track"][i]*metal*(.46+.54*low))
    gap=abs(abs(p)-min(1.,k*1.48))
    add(i,"copper",(gap<.118)*max(0.,1-k)*go*.95)
    # Shutter slats bounce as the bridge hits the stop. Tall and short
    # doors swap banks, then all four open for the runaway train.
    i=v["door"]
    y,hand=v["y"][i],v["side"][i]
    lock=v["pulse"][v["bank"][i]]
    front=v["front"][i]
    side=hand*(1 if answering else -1)
    height=.38+.47*low+.23*side+.41*lock+.57*rush
    up=y+1 if act!=2 else 1-y
    teeth=up*(2.7 if act<2 else 3.65)+lock*.55+side*.17
    slat=abs(teeth-np.rint(teeth))<.193+.054*rush
    add(i,"brass" if rush>.6 else "door",slat*(up<height)*v["far"][i]*(.52+.43*go))
    add(i,"brass",(abs(up-height)<.058)*(.27+.62*lock)*v["far"][i])
    crack=abs(y-v["sign"]*hand*(.82-2.8*clap))
    add(i,"copper",(crack<.17)*max(0.,1-clap)*go*(.12+.88*front))
    # A kick turns the coupling rods on both front posts.
    rod=abs(y+.54-.31*hand*np.cos(2*np.pi*min(1.,k)))
    add(i,"brass",(rod<.10)*front*go*max(0.,1-1.23*k))

    # Red enamel number plates. Treble sets their brass studs ringing.
    i=v["roof"]
    p=v["pit"][i]
    mark=p*3
    plate=abs(mark-np.rint(mark))<.151
    rung=abs(mark-np.rint(mark))<.048
    air=min(1.,e.air*2.1)*max(0.,1-4.7*abs(f.audio.beat-.51))
    add(i,"brick",plate*v["far"][i]*v["track"][i]*(.51+.41*go))
    add(i,"brass",rung*v["front"][i]*(.22+.69*air)*v["far"][i])
    clang=abs(abs(p)-.04-1.54*clap)
    add(i,"door",(clang<.122)*go*max(0.,1-clap))
    if race>.48:
        add(i,"copper",(dist(p+w)<.24)*race*.73)
    rgb*=dim*(1-.19*voice)

    # A front dial the size of the roundhouse. The counterweight is two
    # copper stripes. The headlamp swings ahead to a new detent on each call.
    i=v["face"]
    dial=v["dial"][i]
    arm=v["pointer"]
    d=dist(dial-arm-2)
    add(i,"copper",(abs(d-.126)<.056)*(.49+.33*go)*dim)
    off=turn*(.14+.33*v["tilt"])*(-1 if v["step"]%2 else 1)
    spot=dist(dial-arm-off*voice)
    whistle=max(0.,1-v["blast"]/1.6)
    wide=(.139+.123*voice+.145*race+.17*whistle)*f.knob["beam"]
    add(i,"brass",(spot<wide)*(.55+.36*voice)*s.hero_light)
    add(i,"lamp",(spot<.38*wide)*(.37+.63*voice)*s.hero_light)
    if whistle:
        ring=abs(spot-1.42*v["blast"])
        add(i,"lamp",(ring<.112)*whistle*.86*s.hero_light)
    np.minimum(rgb,.92,out=rgb)
    rgb*=min(1.,.17+f.energy*3)
