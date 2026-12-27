"""A drum major in emerald. Kick steps the white braids down the tunic, bass fills
the cuffs, snare flicks the shoulder fringe. Every sax attack turns the gold mace
on the crowd side. It flies out of sight on the drop, leaving four beats of marching
drums before the catch. Two majors exchange maces at the last parade."""
import numpy as np
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Destination Calabria (Radio Edit)","artist":"Alex Gaudino","bpm":128.04,"seconds":180}
SWATCHES = {"coat":"#00b656","silk":"#00ff8d","ivory":"#fff6d6","gold":"#ffae0b","cord":"#e25405"}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Each end of the mace has a continuous address around the front frame.
    u=np.arctan2(y,x)*2/np.pi
    post=np.flatnonzero(cube.posts)
    foot=np.flatnonzero(cube.rails & (y<0))
    hat=np.flatnonzero(cube.rails & (y>0))
    front=np.flatnonzero(z>.77)
    flat=np.where(abs(x)<abs(z),x,z)
    return dict(score=Score(),sax=Hero("lead",375,995),p=post,f=foot,h=hat,face=front,
                pos=u[front],y=y[post],lead=z[post]>0,left=x[post]<0,heel=abs(flat[foot]),
                row=flat[hat],direct=z[hat]>.7,trim=np.flatnonzero(cube.corners),
                front=z>.7,lace=cube.diagonals,side=x*y>0,high=y>0,
                kick=9.,clap=9.,attack=9.,low=0.,count=0,t=0.,target=0.,spin=0.,
                pitch=.5,step=0.,stride=0.,turn=1)


def put(rgb,i,c,w):
    j=np.flatnonzero(w>.009)
    p=i[j]
    v=w[j]
    for axis in range(3):
        rgb[p,axis]+=v*c[axis]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(sax=Hero("lead",375,995),kick=9.,clap=9.,attack=9.,count=0,t=0.,
                 target=0.,spin=0.,low=0.,step=0.,stride=0.,turn=1)
    h=a["sax"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    a["t"]+=dt
    if s.drop:
        a.update(count=e.beats,t=0.,spin=1.,target=1.,stride=0.,step=0.)
    n=e.beats-a["count"]
    t=a["t"]
    act=(s.scene+int(s.drops>=2))%4
    high=min(1.,max(0.,(11-s.since)/3))
    go=max(high,s.drive)
    a["low"]+=(min(1.,max(e.rumble,f.audio.bass))-a["low"])*(1-np.exp(-dt/.11))
    low=a["low"]
    a["kick"]=0. if e.kick or s.drop else a["kick"]+dt
    a["clap"]=0. if e.snap else a["clap"]+dt
    k,b=a["kick"],a["clap"]
    if e.kick:
        a["stride"]+=.52 if n//8%2 else 1.
    a["step"]+=(a["stride"]-a["step"])*(1-np.exp(-dt/.18))
    if e.snap:
        a["turn"]*=-1
    # Jackets in ranks. The rear rank marches half a step behind.
    j,y=a["p"],a["y"]
    direct=a["lead"]
    leg=np.where(a["left"],1.,-1.)
    pace=(3. if act%2==0 else 2.35)
    height=y if act!=2 else abs(y)-.41
    step=a["step"]*(leg if act in (1,2) else 1.)
    seam=height*pace+step+.48*(~direct)+.12*leg*np.sin(t*.81)
    line=abs(seam-np.rint(seam))
    jacket=(line<.097+.068*low+.065*high)
    braid=abs(line-.29)<.033+.02*e.thump
    row=np.where(direct,1.,go*.4*((leg*y>0) & (high>.3)))
    put(rgb,j,c["coat"],jacket*(.66+.28*go)*row)
    put(rgb,j,c["ivory"],braid*row*(.34+.36*e.thump+.15*high))
    ankle=np.abs(y+.82-2.55*k)
    put(rgb,j,c["silk"],(ankle<.25)*go*row*.78)
    # Bass widens the boot toes, the kick stamps out from the centre.
    j,r=a["f"],a["heel"]
    weight=np.where(a["front"][j],1.,.46*go*(a["side"][j]==bool(n//4%2)))
    put(rgb,j,c["coat"],(r<.065+.37*low)*weight*(.52+.4*low))
    put(rgb,j,c["gold"],(abs(r-.07-k*1.22)<.12)*go*weight*.86)
    # Braided epaulettes. A snare pulls the fringe sideways in sections.
    j,x=a["h"],a["row"]
    fringe=abs(x*3+.24*a["turn"]+1.6*min(1.,b)-np.rint(x*3+.24*a["turn"]+1.6*min(1.,b)))
    hat=np.where(a["direct"],1.,go*.48*(a["side"][j]!=bool(n//4%2)))
    put(rgb,j,c["gold"],(fringe<.072+.10*e.crack)*hat*(.38+.45*e.crack))
    put(rgb,j,c["silk"],(abs(x*a["turn"]+.72-2.3*b)<.32)*hat*go)
    # The mace is above the frame for a bar. The band steps forward underneath.
    j=a["trim"]
    pair=a["side"][j]==bool(n%2)
    thread=a["lace"][j]
    put(rgb,j,c["coat"],pair*(~thread)*a["front"][j]*(.44+.4*low))
    put(rgb,j,c["gold"],thread*(~pair)*a["front"][j]*go*(.33+.48*e.crack))
    if high:
        put(rgb,j,c["silk"],(~pair)*(~thread)*a["front"][j]*high*.73)
        put(rgb,a["h"],c["coat"],(fringe>.35)*high*hat*.81)
    rgb*=s.light*(.19+.81*min(1.,max(0.,s.togo/8)))

    # A new articulation, including legato changes of pitch, gives the mace another toss.
    a["attack"]+=dt
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.115 and a["attack"]>.24):
        travel=(.58+.65*h.pitch)*(1 if n//8%2==0 else -1)
        if act==3:
            travel*=a["turn"]
        a.update(attack=0.,pitch=h.pitch,target=a["target"]+travel)
    a["spin"]+=(a["target"]-a["spin"])*(1-np.exp(-dt/.112))
    if s.since>=3.65:
        j,u=a["face"],a["pos"]
        hit=max(h.level,np.exp(-a["attack"]/.57))
        caught=max(0.,1-abs(s.since-4.)*.65)
        tilt=.25*np.sin(t*.79)+.19*np.sin(min(1.,a["attack"]*1.95)*np.pi)
        q=a["spin"]+tilt
        if s.since<4.4:
            q=1.+(q-1.)*min(1.,(s.since-3.65)/.75)
        lag=((q-u)*(1 if n//8%2==0 else -1)+.5)%4-.5
        if s.drops>=2 or act==2:
            lag=(lag+.5)%2-.5
        shaft=(lag>.14)&(lag<.84)
        knot=abs(lag)<.12+.055*hit+.045*caught
        silk=(lag>.86)&(lag<1.18+.19*caught)&(np.sin(lag*44+t*4)>-.3)
        strength=max(.36+.61*hit,caught)*s.hero_light
        rgb[j[knot|shaft|silk]]*=.23
        put(rgb,j,c["gold"],knot*strength)
        put(rgb,j,c["ivory"],(abs(lag)<.064)*strength)
        put(rgb,j,c["cord"],shaft*strength)
        put(rgb,j,c["ivory"],((abs(lag-.79)<.046)|silk)*strength)
    np.minimum(rgb,.79,out=rgb)
    rgb*=min(1.,.14+3*f.energy)
