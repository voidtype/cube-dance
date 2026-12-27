"""A dream of fishing. One nylon filament leaves the cork grip at bottom
left and bends above a submerged fish. Each note turns the chrome reel,
drawing a luminous float back, while the bass spreads the tail fins.
On the drop the fish runs, stripping green line off a smoking reel.
Next time the run dives underneath, then it breaks into two reflections."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "All In A Dream", "artist": "LP Giobbi, DJ Tennis, Joseph Ashworth", "bpm": 120.0, "seconds": 230}
SWATCHES = {"nylon":"#63cfff", "chrome":"#d4fff5", "cork":"#e69340", "fin":"#0066ed", "line":"#62ff0c"}
KNOBS = {"drag":Knob(1,.48,1.6), "fins":Knob(1,.55,1.55)}
PADS = {"run":Pad("fire","line"), "wind":Pad("hold","chrome")}


def setup(cube):
    g=Place(cube)
    x,y,z=cube.xyz.T.astype(np.float32)
    # Six metres from handle to water. Choose one rod, even at each elbow.
    path=(z>.94)&((cube.posts)|(g.edge==10)&cube.rails|(cube.corners&(y>0)))
    i=np.flatnonzero(path)
    u=np.where(cube.posts,np.where(x<0,1+y,5-y),3+x)
    u=np.where(cube.corners,np.where(x<0,2.,4.)+.44*(x-np.sign(x)*1.15),u)
    strand=(z>1.25)&np.where(cube.posts,abs(x)>1.24,
              np.where(cube.corners,(y>1.27)|(abs(x)>1.27),y>1.24))
    # Unfold the three water edges, stopping just before the far bank.
    bottom=cube.rails & (y<0) & ((g.edge==1)|(abs(x)>.99))
    water=np.flatnonzero(bottom | ((y<0)&cube.corners&(z>0)))
    a=np.where(g.edge==1,x,np.sign(x)*(2.38-z))
    a=np.where(cube.corners,np.sign(x)*1.16,a)
    reel=np.flatnonzero(cube.corners & (x<0)&(z>0)&(y<0))
    angle=np.arctan2(y[reel]+1.15,x[reel]+1.15)
    bank=np.flatnonzero(cube.rails & (y>0)&(abs(x)>.99))
    return dict(score=Score(),hero=Hero("lead",315,815),g=g,path=i,u=u[i],thread=strand[i],
                water=water,a=a[water],fin=(g.lane[water]>.5),bank=bank,z=z[bank],reel=reel,
                spoke=angle,grip=i[(u[i]<.4)&(x[i]<0)],grain=g.grain[i],lane=g.lane[i].astype(np.float32),
                past=np.zeros((cube.n,3),np.float32),clock=0.,age=99.,kick=99.,snap=99.,run=99.,spool=0.,pull=0.,float=4.7,
                pitch=.45,fish=0.,bass=0.,begin=0,cast=0,notes=0)


def add(rgb,i,tone,val):
    j=np.flatnonzero(val>.008)
    rgb[i[j]]+=tone*val[j,None]


def render(f,rgb):
    v,c,k=f.state,f.colour,f.knob
    if f.discontinuity:
        v["past"].fill(0)
        v.update(hero=Hero("lead",315,815),clock=0.,age=99.,kick=99.,snap=99.,run=99.,spool=0.,
                 pull=0.,float=4.7,pitch=.45,fish=0.,bass=0.,begin=0,cast=0,notes=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for name in ("clock","age","kick","snap","run"):
        v[name]+=b
    if s.drop or f.pad["run"].pressed:
        v.update(begin=e.beats,run=0.,cast=v["cast"]+1,float=.42,pull=0.)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            p=f.track.phrases
            v["cast"]=sum(q.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                          for j,q in enumerate(p) if q.time<=(f.track.elapsed or 0)+.2*s.span) or s.drops
    if e.kick or s.drop:
        v["kick"]=0.
    if e.snap:
        v["snap"]=0.
    if h.note or (h.on and v["age"]>.33 and abs(v["pitch"]-h.pitch)>.18):
        v["age"]=0.
        v["pitch"]=h.pitch
        v["pull"]+=.37+.42*h.pitch
        v["notes"]+=1
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.13))
    low,t,r=v["bass"],v["clock"],v["run"]
    n=e.beats-v["begin"]
    act=(max(0,v["cast"]-1)+s.scene)%3
    full=max(0.,min(1.,(11-r)/3))
    go=max(s.drive,full)
    tug=max(np.exp(-v["age"]/.51),.63*h.level)
    wild=max(full,.8*s.storm*go if s.drops else 0.)
    step=v["pull"]*(1-np.exp(-b/.12))
    v["pull"]-=step
    # The reel has inertia, each detected note takes one bite out of the slack.
    wind=f.pad["wind"].held
    reel=(step+b*(.07+.25*go+1.8*wind))*k["drag"]
    if r<8 and not wind:
        reel=-b*(1.49+.39*low+.22*act)*k["drag"]
    v["spool"]+=reel
    v["float"]=.35+(v["float"]-.35-reel)%5.48
    v["fish"]+=b*(.22+.39*go+.26*low+.25*full)
    # The fish bends around the foot of the cube. Head, blue flank, fork and wake.
    i,a=v["water"],v["a"]
    phase=v["fish"]
    centre=(1.09+.66*go)*np.sin(phase)
    way=1 if np.cos(phase)>=0 else -1
    if n//8%2:
        centre=-centre
        way=-way
    behind=(centre-a)*way
    wing=v["fin"]
    tail=1.04+.23*np.sin(phase*5)*np.where(wing,1.,-1.)
    size=(.36+.42*low)*k["fins"]
    fin=abs(behind-tail)<size*.63
    belly=(behind>-.22)&(behind<.65)
    scales=(np.sin(behind*17+phase*4)>.04)
    add(rgb,i,c["fin"],belly*(.56+.41*low)+fin*(.42+.47*go))
    add(rgb,i,c["nylon"],(belly&scales)*(.26+.49*go))
    add(rgb,i,c["chrome"],(abs(behind+.14)<.073)*(.66+.39*tug))
    # Bass opens a pair of long caustics on the banks. The kick parts them from the nose.
    d=abs(a-centre)
    wake=abs(d-(.43+1.31*low))<.14+.19*low
    add(rgb,i,c["fin"],wake*(.34+.46*go))
    ripple=abs(d-3.7*v["kick"])<.23
    add(rgb,i,c["nylon"],ripple*.76*go*max(0.,1-v["kick"]*.77))
    if act==1 or n//16%2:
        depth=abs(a+centre)
        add(rgb,i,c["nylon"],(abs(depth-.7)<.18)*(.32+.39*wild))
    # Snare spray scatters sideways across the banks and splits the thread at the float.
    j=v["bank"]
    spray=abs(1-v["z"]-3.24*v["snap"])<.34
    add(rgb,j,c["nylon"],spray*(.26+.58*go))
    i,u=v["path"],v["u"]
    pos=v["float"]
    gap=abs(u-pos)
    snap=abs(gap-2.9*v["snap"])
    add(rgb,i,c["chrome"],(snap<.20)*(v["grain"]>.23)*max(0.,1-v["snap"])*go)
    # A pressure wave out of the reel travels the length of the line with the kick.
    wave=u-6.2*v["kick"]
    add(rgb,i,c["fin"],(wave<.14)*(wave>-.82)*go*.89)
    add(rgb,i,c["nylon"],(abs(wave)<.12)*go*.85)
    ink=c["nylon"]*(1-wild)+c["line"]*wild
    add(rgb,i,ink,v["thread"]*(.49+.39*tug+.25*low))
    if wild>.06:
        lane=v["lane"]
        spool=v["spool"]
        q=u if act==0 else 6-u if act==1 else abs(u-3)
        loops=(q+spool+.24*lane)%1.67
        add(rgb,i,c["line"],(loops<.46+.19*low)*wild*.78)
        if full:
            haze=u-1.38*r*(.49+lane)
            smoke=(haze<.21)&(haze>-2.28)&(v["grain"]>.38)
            add(rgb,i,c["chrome"],smoke*full*.92)
            j=v["bank"]
            add(rgb,j,c["fin"],((v["z"]+spool)%1.6<.51)*full*.82)
            if act:
                j=v["water"]
                add(rgb,j,c["line"],((a+spool)%1.91<.44)*full*.76)
    rgb[v["grip"]]+=c["cork"]*.67
    j=v["reel"]
    tooth=np.cos(v["spoke"]*2+8*v["spool"])>.02
    add(rgb,j,c["chrome"],tooth*(.56+.5*tug))
    add(rgb,j,c["line"],(~tooth)*wild)
    rgb*=s.light*(.21+.79*max(0,min(1,s.togo/8)))*(1+.22*full)
    # A short phosphor decay on the overlapping ripples keeps the glints distinct.
    past=v["past"]
    np.minimum(rgb,1.,out=rgb)
    past+=(rgb-past)*(1-np.exp(-b/(.108+.054*wild)))
    rgb[:]=past*.8+rgb*.2
    rgb*=1+.25*max(0.,1-r)
    rgb[rgb<.055]=0.
    # A travelling float. Each attack expands the dark collar and relights the tip.
    core=.16+.15*tug
    collar=i[gap<core+.12]
    rgb[collar]*=.10
    add(rgb,i,c["cork"],(gap<core)*.93*s.hero_light)
    add(rgb,i,c["chrome"],(gap<core*.35)*(.58+.7*tug)*s.hero_light)
    rgb*=min(1.,.13+4*f.energy)
