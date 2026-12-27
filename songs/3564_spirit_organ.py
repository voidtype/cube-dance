"""Chuckie's spirit organ. The planchette hits a different letter with
each attack, leaving it depressed in the red manual. The kick works the
pedals, the clap kicks the hammers out behind the keys. At the drop the
board splits and the blue reflection plays the inverted part. On its
return the two eyes trade keyboards, then lock into parallel octaves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Ghosts 'n' Stuff - Chuckie Remix", "artist": "deadmau5/Rob Swire/Chuckie", "bpm": 128.0, "seconds": 363}
SWATCHES = {"lacquer":"#ef1604", "brass":"#ff760e", "spirit":"#008aff", "ivory":"#fff1c7"}
KNOBS = {"sustain": Knob(1.,.25,2.), "iris": Knob(1.,.48,1.48)}
PADS = {"couple": Pad("toggle","spirit"), "gliss": Pad("fire","ivory")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Each half has a continuous register running from bottom centre,
    # round a front corner, up the post and back to top centre.
    q=np.where(abs(y)<abs(x),2+y,np.where(y>0,4-abs(x),abs(x)))
    front=np.flatnonzero(z>.78)
    q=q[front]
    pos=np.clip(q*3,0,11.999)
    key=pos.astype(int)
    half=(x[front]>0).astype(int)
    # Three differently cut ranks. In the corners the diagonals are black keys.
    outer=(np.maximum(abs(x[front]),abs(y[front]))>.93)
    black=(key%5==1)|(key%5==3)
    cut=np.where(black,.23,.315)
    teeth=(abs(pos-key-.5)<cut)&(outer|~black)
    teeth=np.where(cube.corners[front],cube.diagonals[front]&outer,teeth)
    rails=np.flatnonzero(cube.rails & (abs(x)>abs(z)))
    rear=np.flatnonzero(cube.posts & (z<0))
    return dict(score=Score(),hero=Hero("lead",305,810),front=front,half=half,q=q,
                key=key,teeth=teeth,rails=rails,rear=rear,x=x,y=y,z=z,
                held=np.zeros((2,12),np.float32),side=0,spot=5,age=99.,knock=9.,clap=9.,
                pitch=.4,shut=0.,gliss=9.,hammers=0,bank=0,low=0.,start=0,foot=0)


def ink(rgb,i,c,a):
    j=np.flatnonzero(a>.008)
    rgb[i[j]]+=c*a[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["held"].fill(0)
        v.update(hero=Hero("lead",305,810),age=99.,knock=9.,clap=9.,gliss=9.,
                 shut=0.,bank=0,low=0.,start=0,foot=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats,bank=v["bank"]%3+1,shut=1.,foot=0)
        v["held"].fill(0.)
    n=e.beats-v["start"]
    split=s.since<10 or (s.storm>.58 and s.drive>.4)
    v["shut"]+=(float(split)-v["shut"])*(1-np.exp(-b/.95))
    duet=max(v["shut"],float(f.pad["couple"].active))
    go=max(s.drive,duet)
    bank=(v["bank"]+s.scene)%3
    flip=n//8%2
    if e.kick or s.drop:
        v["foot"]=(v["foot"]+1)%4
        v["knock"]=0.
    else:
        v["knock"]+=b
    if e.snap:
        v["clap"]=0.
        v["hammers"]^=1
    else:
        v["clap"]+=b
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.13))
    v["gliss"]=0. if f.pad["gliss"].pressed else v["gliss"]+b
    v["age"]+=b
    low=v["low"]
    k=max(0.,1-v["knock"]/.85)
    clap=max(0.,1-v["clap"]/.74)
    # Re-articulate a pitch change even when a long note has no gap.
    press=h.note or (h.on and abs(h.pitch-v["pitch"])>.125 and v["age"]>.23)
    if press or s.drop:
        v.update(age=0.,pitch=h.pitch,side=1-v["side"])
        v["spot"]=int(np.clip(1+round(h.pitch*9),1,10))
    if v["gliss"]<2:
        v.update(age=0.,spot=int(11.99*v["gliss"]/2),side=flip)
    key,side=v["spot"],v["side"]
    other=11-key if bank==1 else (key+5)%12 if bank==2 else key
    v["held"]*=np.exp(-b/(f.knob["sustain"]*(1.6+2*(1-go))))
    if v["age"]<.13 or h.on:
        v["held"][side,key]=1.
        v["held"][1-side,other]=duet
    voice=max(h.level,np.exp(-v["age"]/.42))
    # Bass pedals. Each kick plants one foot on a different pair, the
    # whole lower register sinks from the front with the weight of the bass.
    i=v["rails"]
    x,y,z=v["x"][i],v["y"][i],v["z"][i]
    heel=(x>0)==bool((v["foot"]//(1+flip))%2)
    depth=.82-z
    stroke=abs(depth-(1-k)*1.9)<.35
    pedals=(y<0)&(depth<.28+low*.97)&(abs(z*2-np.rint(z*2))<.26)
    ink(rgb,i,c["lacquer"],pedals*(.29+.57*low)*(.24+.76*go))
    ink(rgb,i,c["brass"],stroke*(y<0)*(.3+.7*heel)*k*go)
    # Each clap throws a row of hammers out behind the high keys.
    upper=y>0
    travel=np.where((x>0)==v["hammers"],depth,1.64-depth)
    ink(rgb,i,c["spirit"],upper*(abs(travel-1.8*(1-clap))<.43)*clap*(.24+.76*go))
    hat=max(0.,1-abs(f.audio.beat-.5)*5)*min(1.,e.air*3)
    ink(rgb,i,c["ivory"],upper*(abs(z*3-np.rint(z*3))<.115)*hat*.65)
    # The two ghost ranks answer at the back only once the board opens.
    i=v["rear"]
    d=v["y"][i]*np.sign(v["x"][i])
    holes=abs(d*2.5+.27*flip-np.rint(d*2.5+.27*flip))<.195
    ink(rgb,i,c["spirit"],holes*duet*(.28+.36*low)*(abs(d-(other-6)/9)<.68))
    i=v["front"]
    q,a,keys=v["q"],v["half"],v["key"]
    primary=a==side
    # The manual rocks on its hinge every eight beats. Bass changes the
    # number of open stops, clap flicks a comb of keys at the opposite end.
    top=q>2
    rank=(keys+flip+a*(n//16%2))%2
    warm=np.where(rank,.15,.61)*(.46+.54*go)
    stops=(q<.73+1.17*low)
    knock=(abs(q-(.23+1.65*(1-k)))<.44)
    hammer=(abs(4-q-(.19+1.97*(1-clap)))<.52)
    grille=v["teeth"]
    ink(rgb,i,c["lacquer"],grille*(warm+.32*stops*low))
    ink(rgb,i,c["brass"],(knock&~top)*k*(.31+.48*go))
    ink(rgb,i,c["ivory"],hammer*(a==v["hammers"])*clap*.77)
    ink(rgb,i,c["spirit"],grille*top*rank*(.21+.64*duet))
    heat=v["held"][a,keys]
    ink(rgb,i,c["brass"],heat*grille*.67)
    # A split seam starts at the front centre and breaks round both sides.
    if s.since<4:
        seam=abs((q if bank!=2 else 4-q)-1.37*s.since)
        ink(rgb,i,c["spirit"],(seam<.58)*.95)
        ink(rgb,i,c["ivory"],(seam<.14)*.85)
    rgb*=s.light*(.22+.78*np.clip(s.togo/8,0,1))*(1-.22*voice)
    # The planchette is deliberately solid. Cut a moat around each pupil
    # so even a repeated note has a clean black attack.
    centre=np.where(primary,key,other)/3+1/6
    gap=abs(q-centre)
    iris=(.30+.085*voice+.032*k)*f.knob["iris"]
    power=np.where(primary,1.,duet)
    rgb[i]*=(1-(gap<iris+.18)*power)[:,None]
    cold=primary!=(bank==2 and duet>.5)
    level=power*(.55+.45*voice)*s.hero_light
    ring=(gap<iris)&(gap>iris*.48)
    ink(rgb,i,c["brass"],ring*~cold*level)
    ink(rgb,i,c["spirit"],ring*cold*level)
    ink(rgb,i,c["ivory"],(gap<iris*(.12+.15*voice))*level*1.22)
    rgb*=min(1.,.14+3.4*f.energy)
