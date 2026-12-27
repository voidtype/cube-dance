"""How you feel versus the reading. An ice-white line insists the temperature
never moves. Leven's voice pulls an apricot meniscus above it, the bass pumps
the bulbs and a gust knocks it down into lilac. At the chorus it boils over.
First the hot spill pours off the lintel in unison, then in alternating waves,
finally in four staggered falls leaving the white line intact."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"How You Feel (feat. Leven Kali)", "artist":"ANOTR, Leven Kali, Erik Bandt", "bpm":128.0, "seconds":361}
SWATCHES = {"ice":"#d3f7ff", "cool":"#9050ff", "warm":"#ff7215", "blood":"#ff3005", "glass":"#ffa12f"}
KNOBS = {"mercury":Knob(1.,.5,1.48), "spill":Knob(1.,.55,1.5)}
PADS = {"boil":Pad("fire","blood"), "chill":Pad("hold","cool")}
MARK = -.18


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    i=np.flatnonzero(cube.posts)
    # The return path for the overflow is on the outside of each tube.
    out=abs(x[i])+abs(z[i])>1.88
    col=(x[i]>0).astype(int)+2*(z[i]<0)
    rail=np.where(abs(x)<abs(z),x,z)
    def deck(top):
        j=np.flatnonzero(~cube.posts & ((y>0)==top))
        return (j,abs(rail[j]),np.sign(rail[j]),np.where(z[j]>.78,1.,np.where(z[j]<-.78,.31,.62)).astype('f'),
                cube.diagonals[j],abs(x[j])>abs(z[j]))
    return dict(hero=Hero("voice",285,795),score=Score(),i=i,y=y[i],out=out,col=col,
                top=deck(True),base=deck(False), front=(z[i]>0), ref=i[abs(y[i]-MARK)<.046], tick=abs(y[i]*6-np.rint(y[i]*6))<.105,
                level=np.full(4,MARK,'f'), crest=np.zeros(4,'f'), t=0., note=9., pitch=.4, side=0,
                spill=30., kick=9., wind=9., start=0, chorus=0, low=0., chill=0.)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",285,795), note=9., kick=9., wind=9., spill=30.,
                 start=0, chorus=0, t=0., low=0., chill=0., side=0)
        v["level"][:]=MARK
        v["crest"][:]=0
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    t=v["t"]
    if s.drop:
        v.update(start=e.beats,chorus=s.drops)
        if f.track and f.track.phrase:
            v["chorus"]=max(s.drops,sum(p.kind=="chorus" and (j==0 or f.track.phrases[j-1].kind!="chorus")
                    for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.35*s.span))
    n=e.beats-v["start"]
    scene=(s.scene+v["chorus"])%4
    v["spill"]=0. if s.drop or f.pad["boil"].pressed else v["spill"]+b
    age=v["spill"]
    boil=min(1.,max(0.,(10-age)*.5))
    drive=max(s.drive,boil)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["wind"]=0. if e.snap else v["wind"]+b
    k,w=v["kick"],v["wind"]
    pump=np.exp(-k/.34)
    gust=np.exp(-w/.46)
    v["low"]+=(min(1.,1.45*e.rumble)-v["low"])*(1-np.exp(-b/.14))
    low=v["low"]
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.2 and v["note"]>.29):
        v.update(side=1-v["side"],note=0.,pitch=h.pitch)
    voice=max(h.level,np.exp(-v["note"]/.42))
    v["chill"]+=(float(f.pad["chill"].held)-v["chill"])*(1-np.exp(-b/.27))
    cold=v["chill"]
    # Pitch decides the interval between the two columns, stress decides
    # which one rises. Alternate phrases tilt or split the front reading.
    lead=1-2*(v["side"] ^ (n//8%2))
    bias=np.array([1,-1,-1,1],'f')*lead
    spread=(.22+.33*v["pitch"])*voice
    if scene==2:
        bias[1]=1
    if n//16%2:
        bias[2:]*=-1
    breath=np.sin(t*.82+np.arange(4)*1.57)
    heat=-.33+.85*low*drive+.27*pump*drive+.53*voice-.46*gust-.12*e.air
    tilt=.09*breath+spread*bias
    if scene==3:
        tilt+=.28*np.sin(t*1.57)*bias
    target=MARK+f.knob["mercury"]*(heat+tilt)
    target=target*(1-cold)-cold*.74
    rise=boil*max(.0,1-age/3)
    target=np.clip(target*(1-rise)+1.2*rise,-.81,.84)
    if age<.18:
        target[:]=.85
        v["level"][:]=.85
    v["level"]+=(target-v["level"])*(1-np.exp(-b/.135))
    # A high-water mark sticks after each sung syllable.
    v["crest"][:]=np.maximum(v["level"],v["crest"]-b*.25)
    i,y,col=v["i"],v["y"],v["col"]
    front,out=v["front"],v["out"]
    level=v["level"][col]
    d=abs(y-level)
    tube=np.where(front,1.,.32+.23*drive).astype('f')
    body=((y-MARK)*(y-level)<0)*tube*(.47+.32*low+.15*voice)
    body*=front & (~out | (boil>.5))
    warm=level>MARK
    tip=np.clip((.078+.045*voice-d)*33,0,1)*tube
    line=v['ref']
    high=(abs(y-v["crest"][col])<.029)&(d>.16)
    tick=v["tick"] & out & front & (d>.14)
    etched=tick*(.28+e.air*.51)+high*.44*front
    tip*=.83+.45*voice
    for j in range(3):
        fill=body*np.where(warm,c["warm"][j],c["cool"][j])
        fill+=tip*np.where(warm,c["glass"][j],c["cool"][j])
        rgb[i,j]=fill+c["ice"][j]*etched
    # The two bulbs under the posts squeeze inward on the kick. Pool
    # length follows the bass, with a clear space between bulb and piston.
    m,r,side,gain,lace,depth=v["base"]
    centre=.8-.82*min(1.,k*1.74)
    bulb=(r>.93-.36*low-.11*pump)&(~lace)&(gain>.8)
    piston=(abs(r-centre)<.19)*(k<.87)*((gain>.8) | (depth & (n//8%2==1)))
    rgb[m]+=c["blood"]*(bulb*gain*(.26+.66*drive))[:,None]
    rgb[m]+=c["warm"]*(piston*gain*drive*.93)[:,None]
    rgb[m]+=c["cool"]*(lace*(.22+.68*gust)*gain*(gain>.8))[:,None]
    # Air whips cold bands across the cap. Hats catch the scale divisions.
    m,r,side,gain,lace,depth=v["top"]
    sweep=r if n//16%2 else (.5+.5*r*side*lead)
    band=np.clip((.23-abs(sweep-min(1.2,w*1.46)))*28,0,1)*max(0.,1-w)
    hat=min(1.,e.air*3)*max(0.,1-abs(f.audio.beat-.51)*5)
    marks=(abs(5*r-np.rint(5*r))<.14)&~lace
    rgb[m]+=c["cool"]*((.43+.56*drive)*gain*(band+lace*gust)*(gain>.45))[:,None]
    rgb[m]+=c["ice"]*(marks*gain*hat*(gain>.45))[:,None]
    # The hot cap splits and pours down. Each new chorus delays different
    # corners, ending with a travelling spill and a drop hanging at its tip.
    if boil>0 or s.storm>.56:
        flow=max(boil,.69*s.storm)
        how=(v["chorus"]-1)%4
        delay=np.array([[0,0,0,0],[0,.7,.7,0],[.7,0,1.4,.7],[0,.5,1.5,1]],'f')[how]
        phase=(age-delay[col])% (2. if how<2 else 3.)
        trail=1.42*phase*f.knob["spill"]-(1-y)
        water=(trail>0)&(trail<.97)&out&(age>=delay[col])
        pearl=(trail>0)&(trail<.14)&water
        cap=(r<.87-.34*np.sin(age*np.pi)) if how%2==0 else (side*np.sin(age*np.pi)<.22)
        rgb[m]+=c["blood"]*(cap*gain*flow*(gain>.8))[:,None]
        rgb[i]+=c["blood"]*(water*flow)[:,None]
        rgb[i]+=c["glass"]*(pearl*flow)[:,None]
    rgb*=s.light*(.23+.77*min(1.,max(0.,s.togo/8)))
    # The reference stays perfectly level, even through an overflow.
    rgb[line]=c["ice"]*(.86*s.hero_light)
    rgb*=min(1.,.19+3*f.energy)
