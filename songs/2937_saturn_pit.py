"""Arkestra. Three little hooded lamps on each edge of Saturn's orchestra
pit. A violet hem passes in front of the scores and the soloist's stand
opens like a book. The drop throws the pit to the ceiling, trailing light
down the uprights. The next lift tips sideways, spilling half the players
back down to the floor while their partners keep playing overhead."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title":"Arkestra","artist":"Alix Perez, Ivy Lab","bpm":174.0,"seconds":293}
SWATCHES = {"hood":"#ffb000","paper":"#fff5cb","robe":"#7112ff",
            "fold":"#38089b","baton":"#d49aff"}
KNOBS = {"swing":Knob(1,.15,1.85),"tilt":Knob(1,0,1.8)}
PADS = {"solo":Pad("fire","paper"),"lift":Pad("hold","hood")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    i=np.flatnonzero(cube.rails)
    a,b=x[i],z[i]
    # Use the straight sections only, leaving a black gap at every corner.
    side=np.where(np.abs(a)<np.abs(b),np.where(b>0,0,2),np.where(a>0,1,3))
    u=np.choose(side,[a,-b,-a,b])
    seat=3*side+np.clip(np.floor((u+.79)*1.9).astype(int),0,2)
    pos=(u+.79)*1.9-(seat%3)-.5
    rank=np.array([1,0,2,4,9,7,8,11,10,6,5,3])
    post=np.flatnonzero(cube.posts)
    # A lamp has a coloured hood on the outer rods, a page below it,
    # and its own short pendulum. The three voices in a row have
    # different weights and slightly different natural frequencies.
    return dict(hero=Hero("lead",315,820),score=Score(),rail=i,post=post,x=x,y=y,z=z,
                seat=seat,pos=pos,top=y[i]>0,outer=np.abs(y[i])>.916,rank=rank,
                cell=np.arange(12),rod=np.abs(x[post])>.92,phase=rank*1.81,
                trim=np.flatnonzero(cube.corners),diag=cube.diagonals,
                speed=np.zeros(12),swing=np.zeros(12),nod=np.zeros(12),lit=np.zeros(12),
                height=0.,tilt=0.,cue=0,solo=1,t=0.,kick=9.,snap=9.,sweep=0.,
                low=0.,start=0,shift=0.,drop=0,roll=0.,accent=0.,push=0.)


def ink(rgb,i,tone,power):
    j=np.flatnonzero(power>.012)
    rgb[i[j]]+=power[j,None]*tone


def render(f,rgb):
    v,c=f.state,f.colour
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,min(.25,f.dt/s.span)
    if f.discontinuity:
        v.update(t=0.,start=0,height=0.,tilt=0.,kick=9.,snap=9.,shift=0.,drop=0,low=0.,accent=0.,push=0.)
        for key in ("lit","nod","swing","speed"):
            v[key][:]=0
    if s.drop:
        v.update(start=e.beats,height=0.,drop=s.drops,tilt=0.,push=1.)
        if f.track and f.track.phrase:
            v["drop"]=max(s.drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.15))
        v["lit"][:]=1.
        v["nod"][:]=1.
        v["speed"][:]=np.cos(v["phase"])*2.4
    n=e.beats-v["start"]
    act=s.scene%5
    swap=1-2*(n//8%2)
    split=n//16%2
    v["t"]+=b
    t=v["t"]
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    k,q=v["kick"],v["snap"]
    v["low"]+=(e.rumble-v["low"])*(1-np.exp(-b/.18))
    low=v["low"]
    launch=min(1.,max(0.,(11-s.since)/3))
    up=max(launch,float(f.pad["lift"].held),min(1.,max(0.,(s.storm-.46)*2.4)) if s.drops else 0.)
    go=max(launch,s.drive)
    # The winch hoists the pit in a little over a beat. In the second
    # chorus one end swings loose at a time, pivoting on the other end.
    target=up
    if s.since<1.6:
        p=s.since/1.6
        v["height"]=p*p*(3-2*p)
    else:
        v["height"]+=(target-v["height"])*(1-np.exp(-b/2.4))
    high=v["height"]
    seesaw=v["drop"]>1 or act in (2,4)
    rock=.70*np.sin(np.pi*s.since/8) if seesaw else .12*np.sin(np.pi*t/8)
    v["tilt"]+=(rock*high*f.knob["tilt"]-v["tilt"])*(1-np.exp(-b/.33))
    tilt=v["tilt"]
    # The players nod to the part they hear. The lead throws the baton
    # between the three front desks by pitch, changing pages on repeats.
    cell=v["cell"]
    voice=(cell+act+split)%3
    v["nod"]*=np.exp(-b/.62)
    v["accent"]*=np.exp(-b/.69)
    v["push"]*=np.exp(-b/1.3)
    if h.note or f.pad["solo"].pressed:
        pick=min(2,int(3*h.pitch))
        v["solo"]=pick if pick!=v["solo"] else (pick+swap)%3
        v["accent"]=1.
        v["cue"]+=1
        v["speed"][v["solo"]]+=2.1*swap
    if e.kick or e.snap:
        group=((voice==0)&e.kick)|((voice==1)&e.snap)
        v["nod"][group]=1.
        v["speed"][group]+=np.where(voice[group]==0,1.3,-1.6)*swap
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else t%1
    off=min(1.,3*e.air)*max(0.,1-abs(phase-.52)*5)
    v["nod"][voice==2]=np.maximum(v["nod"][voice==2],off)
    v["speed"]-=b*((7+.37*v["rank"])*v["swing"]+2.75*v["speed"])
    v["swing"]+=b*v["speed"]
    count=min(12.,2+t/3) if not s.drops else 5.+7*max(up,go)
    v["lit"]+=(np.clip(count-v["rank"],0,1)-v["lit"])*(1-np.exp(-b/.5))
    # The hood nods on the outside rail. A separate cream page
    # catches light underneath. A passing robe blacks out a whole desk.
    i=v["rail"]
    seat=v["seat"]
    u=v["pos"]
    roll=np.clip(high+tilt*v["x"][i],0.,1.)
    floor=np.where(v["top"],roll,1-roll)
    if seesaw and high>.92:
        floor=np.where(v["top"],np.clip(1.65*roll-.64,0,1),np.clip(1.65*(1-roll),0,1))
    v["sweep"]+=b*(.29+.51*low+.23*go)*(swap if act%2 else 1)
    shade=np.abs((cell-v["sweep"]+6)%12-6)
    shadow=1-.87*np.clip(1.37-shade,0,1)
    nod=v["nod"][seat]
    angle=.154*np.tanh(v["swing"]*2)+.041*np.sin(v["phase"]+t*1.35)
    axis=u-angle[seat]*f.knob["swing"]
    hood=np.abs(axis)<.212+.089*nod+.034*low
    page=np.abs(axis+.087*swap)<.108+.078*nod
    lit=floor*v["lit"][seat]*shadow[seat]*np.where(seat<3,1.,.51)
    lit*=np.where((seat>=6)&(seat<=8), .36+.6*nod,1.)
    level=(.51+.28*nod+.19*go+.22*launch)*lit
    ink(rgb,i,c["hood"],hood*level*(v["outer"]|(~page)))
    ink(rgb,i,c["paper"],page*level*(~v["outer"]))
    ink(rgb,i,c["robe"],(shadow[seat]<.45)*(np.abs(u)<.43)*floor*.75)

    # The bass moves the hem of the robe. The kick knocks the platform
    # and rings its underside. Snare splits the folds in opposite directions.
    i=v["post"]
    y=.5+.5*v["y"][i]
    hand=np.sign(v["x"][i])
    near=v["z"][i]>0
    height=np.clip(.12+.76*high+tilt*hand,.1,.9)
    edge=y-height
    weight=np.where(near,1.,.24*v["rod"])
    hem=.45+.22*np.sin(v["sweep"]*1.54+hand*1.58)+(.3*low-.13)*hand
    if act in (1,3):
        hem=np.where(hand==swap,hem,1-hem)
    folds=np.abs(y-hem)
    ink(rgb,i,c["robe"],(folds<.072+.105*low)*weight*(.47+.55*go))
    ink(rgb,i,c["fold"],(folds>.21)*(folds<.32)*weight*(.52+.37*go)*v["rod"])
    impact=np.abs(np.abs(edge)-.67*min(1.,k*1.36))
    ink(rgb,i,c["hood"],(impact<.102)*weight*max(0.,1-k)*(.43+.65*go))
    tear=np.abs(np.where(hand==swap,y,1-y)-q*1.16)
    ink(rgb,i,c["baton"],(tear<.103)*near*max(0.,1-q)*(.54+.46*go))
    if high>.04 or launch:
        gold=np.clip(1-np.abs(edge)/(.13+.15*low+.09*launch),0,1)
        ink(rgb,i,c["hood"],gold*weight*max(high,launch)*(.62+.38*go))
        ink(rgb,i,c["paper"],(np.abs(edge)<.059)*weight*launch)
    # On the return the low bank plays in violet against the high bank.
    if v["drop"]>1 and high>.5:
        i=v["rail"]
        below=(~v["top"])&(floor>.3)&(seat<3)&hood
        rgb[i[below]]=c["robe"]*(.67+.35*low)
        ink(rgb,i,c["baton"],below*page*(~v["outer"])*(.51+.38*nod))
    # The four pulleys take the weight in turn.
    i=v["trim"]
    on=(v["y"][i]>0)==(high>.5)
    pair=(v["x"][i]*v["z"][i]*swap>0)
    ink(rgb,i,c["robe"],on*pair*v["diag"][i]*(v["z"][i]>0)*(.41+.45*low))
    ink(rgb,i,c["hood"],on*(~v["diag"][i])*(v["z"][i]>0)*max(e.thump,launch)*go)
    rgb*=s.light*(.17+.83*min(1.,s.togo/8))*(1+.25*launch)
    # Front desk opens two pages. During travel it throws its score
    # from one post to the other on each solo.
    i=v["rail"]
    solo=(seat==v["solo"])
    a=max(v["accent"],h.level)
    book=(abs(axis)<.22+.23*a)&(abs(axis)>.036)
    ink(rgb,i,c["paper"],solo*book*floor*(.41+.72*a)*s.hero_light)
    if .1<high<.9:
        i=v["post"]
        ink(rgb,i,c["paper"],(abs(edge)<.16)*near*(hand==1-2*(v["cue"]%2))*a*s.hero_light)
    rgb*=min(1.,.2+3*f.energy)
