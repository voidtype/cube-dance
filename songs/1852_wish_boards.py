"""Three petitions on a shrine rack. The singer inks the boards in turn.
The bass rocks the timber, a kick knocks its foot and a snare slaps the
plaques sideways. At a drop they clack together three times. The cords part
and the wishes take wing, first up the posts, later in crossing flocks."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Please Please Please (Play This On The Radio)", "artist":"Rockwell", "bpm":175.0, "seconds":419}
SWATCHES = {"wood":"#d35a09", "seal":"#ff1b03", "cedar":"#ffb51b", "paper":"#fff0af"}
KNOBS = {"gust":Knob(1.,.25,1.65), "wings":Knob(1.,.48,1.48)}
PADS = {"petition":Pad("fire","paper"), "cut cords":Pad("hold","seal")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    rack=np.flatnonzero(cube.rails)
    post=np.flatnonzero(cube.posts)
    knots=np.flatnonzero(cube.corners)
    # Three plaques fitted to each rail, each swinging on its own pivot.
    along=np.where(abs(z[rack])>abs(x[rack]),x[rack],z[rack])
    u=np.clip(1.5+along*1.84,.001,2.999)
    cell=u.astype(int)
    lane=np.where(abs(y[rack])>.92,1.,-1.).astype(np.float32)
    return dict(score=Score(),hero=Hero("voice",370,1130),rack=rack,post=post,knots=knots,
                x=x,y=y,z=z,cell=cell,local=u-cell.astype(np.float32)-.5,lane=lane,
                front=z[rack]>.78,top=y[rack]>0,edge=g.edge[rack],side=x[rack]>0,
                diag=cube.diagonals[knots],run=g.lane[post].astype(np.float32),
                ink=np.zeros(3,np.float32),pick=-1,age=9.,clap=9.,kick=9.,hand=1,
                clock=0.,rock=0.,low=0.,loose=0.,flight=0.,start=0,verse=0,wing=0.)


def show(rgb,i,tone,light):
    j=np.flatnonzero(light>.006)
    if j.size:
        dst=i[j]
        a=light[j].astype(np.float32)
        for k in range(3):
            rgb[dst,k]+=a*tone[k]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",370,1130),pick=-1,age=9.,clap=9.,kick=9.,hand=1,
                 clock=0.,rock=0.,low=0.,loose=0.,flight=0.,start=0,verse=0,wing=0.)
        v["ink"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    if s.drop:
        v.update(start=e.beats,verse=s.drops,pick=-1,flight=0.,loose=0.)
        if f.track and f.track.phrases:
            v["verse"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12)
    n=e.beats-v["start"]
    flip=n//8%2
    fold=n//16%2
    verse=v["verse"]
    act=(s.scene+verse)%3
    rush=min(1.,max(0.,(11-s.since)/3))
    go=max(s.drive,rush)
    v["clock"]+=b
    t=v["clock"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if e.snap:
        v["hand"]*=-1
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.12))
    bass=v["low"]
    v["rock"]+=b*(.56+.81*bass+.47*go)
    v["age"]+=b
    v["ink"]*=np.exp(-b/.84)
    if h.note or f.pad["petition"].pressed or s.drop:
        if v["age"]>3:
            v["pick"]=-1
        v["pick"]=(v["pick"]+1)%3
        v["ink"][v["pick"]]=1.
        v["age"]=0.
    # The massed clack is spatial. Each beat flips another board from
    # gold to scarlet. The rack stays lit between hits.
    triple=s.since<3
    cut=(3<=s.since<16 or (s.storm>.58 and (fold or act==2)))
    v["loose"]+=(max(cut,f.pad["cut cords"].held)-v["loose"])*(1-np.exp(-b/.43))
    loose=v["loose"]
    v["flight"]+=b*(.27+.33*go+.39*loose+.21*bass)
    v["wing"]+=b*(1.66+2.52*go)
    i=v["rack"]
    cell,top,front=v["cell"],v["top"],v["front"]
    # The call reads from left to right, the lower rail answers in reverse.
    key=np.where(top ^ bool(flip),cell,2-cell)
    hot=v["ink"][key]
    if triple:
        hot=np.maximum(hot,(key==int(s.since))*.92)
    slap=v["clap"]
    wind=np.sin(v["rock"]+cell*(0. if triple else 1.48)+.46*v["edge"])
    shear=np.sin(min(1.,slap*1.23)*np.pi)*v["hand"] if slap<.81 else 0.
    tip=(wind*(.09+.12*bass)+.24*shear)*f.knob["gust"]
    if triple:
        tip=.25*np.cos(2*np.pi*s.since)
    # Shorter outer rail makes the peaked end of each plaque.
    u=v["local"]-tip*(.65+.35*v["lane"])
    width=(.238+.046*v["lane"]+.029*go+.048*rush)*(1-.43*loose)
    board=np.clip((width-abs(u))*29+.5,0.,1.)
    side=(v["side"]==bool(fold))^(~top)
    reach=np.where(front,1.,np.where(side,.061+.14*go+.49*rush,.024+.12*rush))
    reach*=np.where(v["z"][i]<-.78,.16,1.)
    # The kick folds both bottom banks towards the centre. The snare
    # exposes the vermilion backs on the upper rack.
    k=v["kick"]
    strike=max(0.,1-k*1.34)
    stamp=(abs(u+.11*v["lane"])<.076+.05*bass)
    turn=np.where(top,abs(shear),strike)
    body=board*reach*(.40+.26*go+.20*rush)
    body*=1-.91*hot
    show(rgb,i,c["wood"],body)
    show(rgb,i,c["seal"],body*(stamp+turn*.83))
    show(rgb,i,c["cedar"],body*(1-stamp)*(.26+.52*turn+.32*rush))
    # The strings pull taut with each low note. A gust travels up one
    # post before the other, then a pair of broken cords runs down.
    j=v["post"]
    x,y,z=v["x"][j],v["y"][j],v["z"][j]
    near=np.where(z>0,1.,.05+.06*go+.44*rush)
    dy=y*np.where((x>0)&(act==2),-1.,1.)
    if act==0 and fold:
        dy=abs(y)*2-.81
    slant=x*(.11+.23*np.sin(v["rock"]))*(1-.89*rush)
    cord=(dy+.18*v["run"]+.27*np.sin(v["rock"]+x))*(1.48 if flip else 1.95)
    cord=abs(cord-np.rint(cord))
    tassel=(cord<.088+.105*bass)*(1-loose)
    show(rgb,j,c["seal"],tassel*near*(.49+.39*bass+.19*go))
    if k<.94:
        heel=abs(y+.92-1.73*k)
        show(rgb,j,c["wood"],(heel<.225+.159*go)*near*(.41+.53*go)*(1-.92*loose))
        show(rgb,j,c["cedar"],(heel<.08)*near*(.27+.44*go))
    if slap<.86:
        lash=abs(y-.84+2.36*slap+.18*x*v["hand"])
        show(rgb,j,c["seal"],(lash<.215)*near*(.42+.57*go))
    # As the boards escape, their two halves flap on opposite sides of
    # each upright. Later flocks cross and meet in the middle.
    wing=np.sin(v["wing"]+v["run"]*3.1)*.142*f.knob["wings"]
    rise=dy+slant+wing-v["flight"]+.22*z
    bird=abs(rise-np.rint(rise/1.12)*1.12)
    airborne=max(loose,.67*rush,.28*go if fold else 0.)
    show(rgb,j,c["cedar"],(bird<.17*f.knob["wings"])*near*airborne*.82)
    show(rgb,j,c["paper"],(bird<.063)*near*airborne*.48)
    # Knots break in diagonal pairs. The hats shake their loose ends.
    q=v["knots"]
    pair=(v["x"][q]*v["y"][q]>0)==bool(flip)
    knot=(v["z"][q]>0)&pair&v["diag"]
    air=e.air*max(0.,1-abs(f.audio.beat-.5)*5)
    show(rgb,q,c["seal"],knot*(.23+.45*go+.36*air)*(1-.8*loose))
    show(rgb,q,c["cedar"],(~pair)*(~v["diag"])*(v["z"][q]>0)*(.52*loose+.15*e.crack+.17*rush))
    rgb*=s.light*(.16+.84*min(1.,s.togo/8))*(1-.18*h.shine)
    # Ink over the wood, with a bright brush tip. The last syllable
    # continues to hold its board until the singer lets go.
    ink=np.maximum(hot,(key==v["pick"])*h.level*.74)*front
    brush=abs(u-.22*np.sin(5*min(.61,v["age"])))<.094
    show(rgb,i,c["seal"],board*ink*1.28*s.hero_light)
    show(rgb,i,c["paper"],(brush*.86)*ink*board*s.hero_light)
    rgb*=min(1.,.23+3.4*f.energy)
