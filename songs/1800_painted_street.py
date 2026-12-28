"""Time To Pretend. A Hollywood street of painted flats. Mint cornices,
pink shutters and butter windows light up one room for each synth note.
The moving spotlight gives away the wooden braces behind the houses.
Kick knocks out the props and the facades tip out into the crowd, leaving
crossed stars hanging in place of the windows. They fall together first,
then in two halves, then a whole street folds down like dominoes.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Time To Pretend (High Contrast Remix)", "artist":"MGMT", "bpm":88.82, "seconds":258}
SWATCHES = {"paint":"#ff2465", "mint":"#18e5ae", "lamp":"#ffcf49",
            "wood":"#c5551d", "sky":"#4821d8", "star":"#e1fff9"}
KNOBS = {"shutters": Knob(1,.54,1.38), "gravity": Knob(1,.5,2)}
PADS = {"topple": Pad("fire","mint"), "matinee": Pad("hold","lamp")}


def setup(cube):
    p=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    # Four tiers in each tower and six dormers across the top. A
    # single window spans all four rods, with a dark central mullion.
    posts=np.flatnonzero(cube.posts & (z>0))
    rails=np.flatnonzero(cube.rails & (z>.78) & (abs(x)<abs(z)))
    trim=np.flatnonzero(cube.corners & (z>0))
    d=np.where(abs(x)<abs(z),x,z)
    front=(z>.78)
    face=np.where(abs(x)<abs(z),np.where(z>0,0,2),np.where(x>0,1,3))
    u=(y[posts]+.84)/1.68
    index=np.clip((u*4).astype(int),0,3)
    slot=np.clip(((d[rails]+.84)*6/1.68).astype(int),0,5)
    braces=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    behind=np.flatnonzero(cube.rails & (z<-.78) & (abs(x)<abs(z)))
    return dict(braces=braces,behind=behind,u=u,index=index,local=abs(4*u-index-.5),slot=slot,
                half=abs((d[rails]+.84)*6/1.68-slot-.5),score=Score(),hero=Hero("lead",352,948),posts=posts,rails=rails,trim=trim,
                x=x,y=y,z=z,front=front,face=face,d=d,diag=cube.diagonals,grain=p.grain,
                outer=(abs(x)+abs(z)>1.87),levels=np.zeros(8,np.float32),
                roof=np.zeros(6,np.float32),t=0.,age=999.,step=0,number=0,start=0,
                low=0.,knock=9.,crack=9.,flip=1,note=9.,pitch=.5,room=1)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["levels"][:]=v["roof"][:]=0
        v.update(hero=Hero("lead",352,948),age=999.,start=0,low=0.,knock=9.,crack=9.,note=9.,shine=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if f.audio.bpm>140:
        b*=.5
    v["age"]+=b
    v["t"]+=b
    if s.drop or f.pad["topple"].pressed:
        order=s.drops
        if s.drop and f.track and f.track.phrase:
            P=f.track.phrases
            order=sum(p.kind=="chorus" and (j==0 or P[j-1].kind!="chorus")
                      for j,p in enumerate(P) if p.time<=(f.track.elapsed or 0)+.1)
        v.update(age=0.,number=order,start=e.beats)
    age,t=v["age"],v["t"]
    n=e.beats-v["start"]
    act=n//16%3
    flip=n//8%2
    show=np.clip((12-age)/2,0,1)
    go=max(s.drive,show)
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.14))
    low=v["low"]
    v["knock"]=0. if e.kick else v["knock"]+b
    v["crack"]=0. if e.snap else v["crack"]+b
    if e.snap:
        v["flip"]*=-1
    k,r=v["knock"],v["crack"]
    v["note"]+=b
    v["levels"]*=np.exp(-b/.74)
    v["roof"]*=np.exp(-b/.48)
    # A repeated note switches houses. A pitch jump climbs a storey
    # without waiting for a gap in the fuzzy synth.
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.148 and v["note"]>.14):
        floor=min(3,max(0,int(4*h.pitch)))
        side=1-v["room"]//4
        room=4*side+floor
        v.update(note=0.,pitch=h.pitch,room=room,step=v["step"]+1)
        v["levels"][room]=1.
        v["roof"][(v["step"]+floor)%6]=1.
    v["levels"][v["room"]]=max(v["levels"][v["room"]],.73*h.level)
    # The little houses fold outwards around the pavement. We see the
    # descending cornices cut the uprights and uncover each floor.
    i=v["posts"]
    left=v["x"][i]<0
    front=v["front"][i]
    y=v["y"][i]
    u,index=v["u"],v["index"]
    column=index+4*(~left)
    variant=v["number"]%3
    lag=0 if variant==1 else (.86*left if variant==2 else .68*(~left)+1.5*(~front))
    theta=np.clip((age*f.knob["gravity"]-lag)/1.85,0,1)*np.pi/2
    sill=2*np.cos(theta)-1
    night=show*(y>sill)
    if f.pad["matinee"].held:
        night=0.*y
    face=.58+.42*go
    tower=np.zeros((len(i),3),np.float32)
    # Open a different pair of shutters at each kick. The bass decides
    # how wide the split becomes. Snare pulls the blind up in one stroke.
    local=v["local"]
    selected=(index+left+flip+int(n//2))%2==0
    width=f.knob["shutters"]*(.21+.085*low+.046*e.thump)
    pane=(local<width)&(local>.054)
    lit=v["levels"][column]
    open_=np.maximum(lit,.73*selected+.07*low)
    blind=abs(u-(.03+min(1.22,1.90*r)))<.11
    outline=(local>.425)&v["outer"][i]
    paint=np.where(left^bool(flip),c["paint"][:,None],c["mint"][:,None]).T
    tower+=paint*((pane*open_+.51*outline)*(1-night)*face)[:,None]
    tower+=c["mint"]*(blind*go*max(0.,1-1.28*r)*face)[:,None]
    falling=abs(y-sill)<.25
    tower+=c["paint"]*(falling*show*face)[:,None]
    # Stars retain the exact grid of the windows, but shed their frames.
    core=(local<.11+.06*low)
    halo=(local<.24)&(v["grain"][i]>.36)
    glint=.53+.23*np.cos(3.1*t+4.5*column)
    tower+=c["sky"]*((halo+.38*core)*face*night)[:,None]
    tower+=c["star"]*(core*night*glint*face)[:,None]
    # A warm room wins over the paint, then becomes a white point.
    hot=(local<.39)*lit*front
    tower*=1-.79*hot[:,None]
    tower+=c["lamp"]*(hot*(1-night))[:,None]+c["star"]*(hot*night)[:,None]
    rgb[i]=tower

    # Raked braces down the side rails. The spotlight picks them out
    # behind the facade and they slip off their marks on the kick.
    i=v["rails"]
    d=v["d"][i]
    sky=v["y"][i]>0
    facade=v["face"][i]
    front=facade==0
    slot,half=v["slot"],v["half"]
    bays=half<.22
    beam=(abs(abs(d)-(.73-1.29*min(k,.57)))<.21)&~sky
    weight=.44+.56*go
    out=np.zeros((len(i),3),np.float32)

    out+=c["paint"]*(beam*weight*max(0.,1-1.35*k))[:,None]
    # Rows of awnings flip their colours in pairs. A crack tears across
    # the roof and pushes them towards the other end of the street.
    valance=(slot+flip+(act==2)*int(n%2))%2
    out+=c["mint"]*(bays*sky*valance*weight*(1-show))[:,None]
    out+=c["paint"]*(bays*sky*(1-valance)*weight*(1-show))[:,None]
    clap=abs(d*v["flip"]+.78-3.3*r)<.37
    out+=c["star"]*(clap*sky*go*max(0.,.78-r))[:,None]
    out+=c["lamp"]*(v["roof"][slot]*sky*front)[:,None]
    # The knocked-out scenery slides towards us and the street goes dark
    # between separate star clusters. Bass expands the constellations.
    dust=abs(d*2.9+.30*np.sin(2*t+facade)-np.rint(d*2.9+.30*np.sin(2*t+facade)))
    out+=c["sky"]*((dust<.24+.12*low)*weight*show)[:,None]
    out+=c["star"]*((dust<.105)*weight*show*(.52+.28*sky))[:,None]
    out+=c["mint"]*((half<.26)*~sky*weight*(.34+.54*low)*(1-show))[:,None]
    # From the side only the timber and the moving foot of the flat
    # are visible. A single star row stays behind it at the fall.
    rgb[i]=out
    i=v["braces"]
    d=v["z"][i]
    facade=v["face"][i]
    swing=np.sin(t*.73)*(1 if flip else -1)
    brace=abs(d-.5*swing)<.15+.13*low
    beam=(abs(abs(d)-(.73-1.29*min(k,.57)))<.17)&(v["y"][i]<0)
    prop=(facade==(1 if flip else 3)) & brace
    rgb[i[prop]]=c["wood"]*(weight*.65*(1-show))
    if k<.68:
        rgb[i[beam]]+=c["paint"]*((.68-k)*go)
    if show:
        i=v["behind"]
        dist=v["d"][i]*2.9+.30*np.sin(2*t+2)
        rgb[i[abs(dist-np.rint(dist))<.13]]=c["sky"]*(show*.64)

    # The crossed lacing is an actual four-point star, with the frame
    # around it removed. One diagonal pair answers the other.
    i=v["trim"]
    pick=((v["x"][i]>0)^(v["y"][i]>0))==bool(n%2)
    cross=v["diag"][i]
    front=v["front"][i]
    corners=np.zeros((len(i),3),np.float32)
    corners+=c["star"]*(cross*show*(.42+.34*pick)*front)[:,None]
    corners+=c["sky"]*(~cross*show*pick*.46*front)[:,None]
    corners+=c["paint"]*(~cross*front*pick*(1-show)*(.42+.46*e.thump))[:,None]
    corners+=c["mint"]*(cross*front*~pick*(1-show)*(.36+.39*e.crack))[:,None]
    rgb[i]=corners
    rgb*=.93*s.light*(.24+.76*np.clip(s.togo/7,0,1))*min(1.,.13+f.energy*3)
