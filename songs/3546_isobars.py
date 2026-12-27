"""Ride Like The Wind on a moving weather chart. A white rider skips from
one curved isobar to the next at every answer, pursued by a red light. Kicks
squeeze the contours and claps kink them. At the chorus they braid into one
rope of wind, he laps the front in a bar, then flees down the floor rail.
The next charts turn on their side and split around two pressure centres."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Ride Like The Wind - Yacht House Mix", "artist":"Christopher Cross, Party Pupils", "bpm":125.0, "seconds":193}
SWATCHES = {"warm":"#ff935d", "cold":"#00c2af", "hot":"#ff1422", "wind":"#fff8de"}
KNOBS = {"speed":Knob(1.,.45,1.8), "spacing":Knob(1.,.69,1.46)}
PADS = {"escape":Pad("fire","wind"), "pursuit":Pad("hold","hot")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T.astype('f')
    # The road starts in the middle of the front sill. Positive distance
    # runs up the right post, across the roof, down the left and home.
    road=np.where(abs(x)>abs(y),np.sign(x)*(2+y),np.where(y<0,x,4-x))%8
    front=np.flatnonzero(z>.8)
    exitway=np.flatnonzero((abs(x)>.82)&(y<-.82))
    along=road[front]
    # Sample the same pressure field at the rider's actual position.
    order=along.argsort()
    return dict(score=Score(),hero=Hero("voice",295,870), x=x,y=y,z=z,front=front,
                road=along, sorted=along[order], order=front[order], exit=exitway,
                lane=1-z[exitway], flank=np.sign(x[exitway]), deep=z<.58, chart=np.where(z<-.73,.105,np.where(z<.62,.48,.94)).astype('f'),
                lines=np.flatnonzero((abs(x)>.8)&(abs(y)>.8)&(z<.8)), 
                bend=x*y+.54*y*z-.49*x*z, curl=x*x-y*y+.53*x*z,
                clock=0.,turn=0.,jump=0.,pace=0.,age=12.,start=0,call=9.,snap=9.,
                pitch=.5,way=1,low=0.,kick=9.,gust=0.,slip=0.,police=2.,act=0)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",295,870),clock=0.,turn=0.,jump=0.,pace=0.,age=12.,
                 start=0,call=9.,snap=9.,way=1,low=0.,kick=9.,gust=0.,slip=0.,police=2.,act=0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["clock"]+=b
    if s.drop:
        v.update(start=e.beats,way=1,turn=0.,jump=0.)
    n=e.beats-v["start"]
    act=(s.scene+(1 if s.drops else 0))%4
    v["age"]+=b
    if s.drop or f.pad["escape"].pressed or (s.storm>.65 and n%32==0 and e.beat and v["age"]>24):
        v.update(age=0.,turn=0.,jump=0.,act=act)
    age=v["age"]
    rope=max(0.,min(1.,(8-age)/2))
    drive=max(s.drive,rope)
    build=min(1.,max(0.,1-s.togo/14)) if s.since>10 else 0.
    v["kick"]=0. if e.kick else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["call"]+=b
    if e.snap:
        v["way"]*=-1
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.22 and v["call"]>.32):
        v["call"],v["pitch"]=0.,h.pitch
        if age>5:
            v["jump"]+=.48+.63*h.pitch
    t=v["clock"]
    voice=max(np.exp(-v["call"]/.42),.58*h.level)
    k,a=v["kick"],v["snap"]
    kick=np.exp(-k/.35)
    clap=np.exp(-a/.54)
    v["low"]+=(min(1.,1.45*e.rumble)-v["low"])*(1-np.exp(-b/.135))
    low=v["low"]
    chase=f.pad["pursuit"].held
    v["police"]+=((.65 if chase else 2.5-.83*low-.56*build)-v["police"])*(1-np.exp(-b/.55))
    # The answer gives the rider an impulse. While the chart crowds
    # together he takes longer strides. A bar is one lap on the drop.
    sign=(-1 if (n//16+act)%2 else 1)*(-1 if f.reverse else 1)
    leap=v["jump"]*(1-np.exp(-b/.105))
    v["jump"]-=leap
    speed=(.22+.34*drive+.31*low+.62*build)*f.knob["speed"]
    if age<=5:
        sign=1 if v["act"]%2 else -1
        v["turn"]=sign*(2*min(age,4)+min(1.,max(0.,age-4)*2.4))
    elif not f.freeze:
        v["turn"]=(v["turn"]+sign*(b*speed+leap))%8
    pos=v["turn"]%8
    nearest=min(len(v["order"])-1,int(np.searchsorted(v["sorted"],pos)))
    mark=v["order"][nearest]
    # Pressure field. The kick folds the low side and the clap changes
    # the saddle's tilt. A sustained bass note pulls the lines together.
    v["gust"]+=(v["way"]*clap-v["gust"])*(1-np.exp(-b/.12))
    v["pace"]+=b*(.089+.081*drive+.08*low)
    angle=v["pace"]+.46*v["gust"]
    x,y,z=v["x"],v["y"],v["z"]
    p=x*np.float32(np.cos(angle))+y*np.float32(np.sin(angle))
    p+=z*np.float32(.61+.24*np.cos(t*.45))
    if act in (0,2):
        p+=v["bend"]*np.float32(.52+.26*np.sin(t*.33))
    else:
        p+=v["curl"]*np.float32(.42+.24*v["gust"])
    p+=np.float32(.31*kick*drive)*(1-y)*x
    spacing=(1.53-.22*drive-.21*low-.37*build)*f.knob["spacing"]
    # One moving contour is pinned to the rider. Between answers a
    # second, offset by half a pressure interval, crosses his wake.
    phase=(p-p[mark])/np.float32(spacing)
    dist=abs(phase-np.rint(phase))
    width=.045+.027*drive+.009*low
    cold=np.clip((width-dist)*33+.5,0,1)
    warm=np.clip((dist-.5+width*.71)*34+.5,0,1)
    weight=v['chart']*(.57+.32*drive)
    if n//8%2:
        cold,warm=warm,cold
    if n//16%2:
        weight*=np.where((y<-.1)&v["deep"],.11,1.)
    weight*=1-.89*rope
    for j in range(3):
        rgb[:,j]+=weight*(cold*c["cold"][j]+warm*c["warm"][j])
    # The warm and cool sides of the front zip together around the lap.
    i,u=v["front"],v["road"]
    behind=((pos-u)*sign+1)%8-1
    if rope:
        strand=behind+.1*np.sin(8*behind+5*t)
        long=4.79+.69*low
        cable=np.clip((long-strand)*8,0,1)*np.clip(strand*10,0,1)
        braid=np.sin(6*strand+3.14*t+v["z"][i]*12)
        rgb[i]+=c["cold"]*(cable*rope*(.64+.59*braid))[:,None]
        rgb[i]+=c["warm"]*(cable*rope*(.62-.57*braid))[:,None]
        # At each bend a bight of the rope snaps down the depth
        # rails and recoils before the next bend comes round.
        j=v["lines"]
        corner=np.where(v["x"][j]>0,2+v["y"][j],6-v["y"][j])
        lag=((pos-corner)*sign)%8
        loop=1-v["z"][j]
        offset=loop-1.72*np.sin(np.minimum(lag,3.8)*.823)
        bight=(abs(offset)<.71)&(lag<3.8)
        rgb[j]+=c["cold"]*(bight*rope*.96)[:,None]
        rgb[j]+=c["wind"]*(bight*(abs(offset)<.155)*rope*.66)[:,None]
        # Loose end runs over the border at the end of the bar.
        if age>4.3:
            j=v["exit"]
            gap=2.7*(age-4.36)-v["lane"]
            streak=(gap>-.15)&(gap<1.5)&(v["flank"]==sign)
            rgb[j]+=c["cold"]*(streak*np.clip(1.4-gap,0,1))[:,None]
            rgb[j]+=c["wind"]*(streak*(abs(gap)<.21))[:,None]
    # Kick pushes a pair of compressed fronts out from the sill.
    d=abs(u-4) if act==2 else 4-abs(u-4)
    gust=abs(d-.23-min(1.,k*1.38)*(1.36+.62*low))
    toe=np.clip((.31-gust)*12,0,1)*max(0.,1-k)*drive
    rgb[i]+=c["warm"]*toe[:,None]
    # A clap peels a bright stripe across the opposite side of the map.
    shear=abs((u-4-v["way"]*min(2.,a*2.55)+4)%8-4)
    rgb[i]+=c["cold"]*((shear<.54)*clap*drive)[:,None]
    rgb*=s.light*(1-.91*build)
    # A single pursuer loses ground on each sung leap.
    offset=v["police"]+.48*voice
    red=(behind-offset+4)%8-4
    tail=np.clip((.4-abs(red-.12))*12,0,1)
    lamp=np.clip((.165-abs(red))*20,0,1)
    pursuit=(.32+.63*drive+.44*chase)*s.hero_light
    rgb[i]*=(1-.86*tail[:,None])
    rgb[i]+=c["hot"]*((tail*.62+lamp)*pursuit)[:,None]
    # Ink-free space in front of the headlight, even on the bright rope.
    halo=np.clip((.39-abs(behind))*13,0,1)
    spot=np.clip((.155+.118*voice-abs(behind))*24,0,1)
    scarf=np.clip(1-behind/(.46+.61*voice),0,1)*(behind>0)
    rgb[i]*=(1-.93*halo[:,None])
    rgb[i]+=c["wind"]*((spot*1.26+scarf*.41)*s.hero_light)[:,None]
    rgb*=min(1.,.22+3*f.energy)
