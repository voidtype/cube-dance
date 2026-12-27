"""Twelve children hold hands around a turning world. Half are in coral sunshine,
half in blue starlight. The whistle flies a kite between them, tugging the dawn along.
When the beat drops daylight spreads both ways round the circle. The last chorus
brings in a second sun opposite the first, the children skipping through both dawns."""
import numpy as np
from cube_dance.songkit import Score,Hero

API = 1
SONG = {"title":"World, Hold On","artist":"Bob Sinclair, Steve Edwards","bpm":127.0,"seconds":200}
SWATCHES = {"sun":"#ffc400","coral":"#ff4a26","white":"#fff3dc","sky":"#1f8dff","deep":"#0a3cc8"}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    u=np.arctan2(y,x)*6/np.pi
    i=np.flatnonzero(z>.77)
    r=np.flatnonzero(z<-.77)
    d=np.flatnonzero(abs(z)<=.77)
    return dict(score=Score(),voice=Hero("voice",330,940),kite=Hero("lead",960,1860),
                front=i,rear=r,ray=d,y=y[d],z=z[d],sunward=x[d],u=u[i],v=u[r],
                outside=cube.normals[i,2]>.15,clock=0.,dawn=0.,kick=9.,clap=9.,
                pitch=.5,skip=0.,dart=9.,side=1,low=0.,start=0,hand=0,grip=9.)


def add(rgb,i,c,v):
    j=np.flatnonzero(v>.01)
    k=i[j]
    w=v[j]
    for m in range(3):
        rgb[k,m]+=w*c[m]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(clock=0., dawn=0., kick=9., clap=9., skip=0., dart=9., low=0., start=0,
                 side=1,pitch=.5,hand=0,grip=9.,voice=Hero("voice",330,940),kite=Hero("lead",960,1860))
    voice=a["voice"]
    s=a["score"].follow(f,voice)
    e,dt=s.ear,f.dt/s.span
    kite=a["kite"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        a.update(start=e.beats,dawn=-3.,clock=0.)
    n=e.beats-a["start"]
    a["clock"]+=dt
    t=a["clock"]
    morning=min(1.,max(0.,(10-s.since)*.5))
    go=max(s.drive,morning)
    a["low"]+=(min(1.,max(e.rumble,f.audio.bass))-a["low"])*(1-np.exp(-dt/.14))
    low=a["low"]
    a["kick"]=0. if e.kick or s.drop else a["kick"]+dt
    a["clap"]=0. if e.snap else a["clap"]+dt
    k,b=a["kick"],a["clap"]
    a["grip"]+=dt
    if voice.note:
        a.update(hand=(a["hand"]+1)%6,grip=0.)
    a["dart"]+=dt
    if kite.note or (kite.on and abs(a["pitch"]-kite.pitch)>.17 and a["dart"]>.28):
        a.update(dart=0.,pitch=kite.pitch,side=-a["side"])
    wind=max(kite.shine,np.exp(-a["dart"]/.5))
    act=s.scene%4
    rise=1 if n//16%2==0 else -1
    a["dawn"]+=dt*rise*(.10+(.27+.11*act)*go+.47*wind)
    dawn=a["dawn"]
    double=s.drops>=2 or act==3
    # The earth tips. Every child jumps on one foot, changing feet after two bars.
    i,u=a["front"],a["u"]
    a["skip"]+=dt*(.05+.31*go)*(-1 if act%2 else 1)
    hop=go*np.sin(np.pi*min(1.,k*1.47))*.32
    step=u-a["skip"]-hop*(1 if n//8%2 else -1)
    if act==1:
        step+=.27*np.sin(u*np.pi/3+t)
    elif act==2:
        step+=.48*np.sin(t*.75)*np.cos(u*np.pi/6)
    gap=abs(step-np.rint(step))
    angle=(u-dawn)*np.pi/6
    sun=np.cos(angle*(2 if double else 1))
    # Blue gives way to two expanding crescents of sunlight.
    edge=.15*np.sin(.39*t)-morning*min(1.21,s.since*.73)
    day=sun>edge
    width=.117+.083*low+.059*hop+.08*morning
    coat=gap<width
    join=(gap>width+.05) & a["outside"] & (gap<.30+.15*voice.level)
    clasp=abs((step-a["hand"])%6-3)<1.25
    add(rgb,i,c["coral"],coat*day*(.69+.18*go))
    add(rgb,i,c["sky"],coat*(~day)*(.54+.19*go))
    add(rgb,i,c["white"],join*(.20+.28*voice.level+.29*clasp*np.exp(-a["grip"]/.66)))
    sunbeam=np.clip((.23+.13*low-abs(sun-edge))*5,0,1)
    add(rgb,i,c["sun"],sunbeam*(.45+.33*go))
    # Claps send sparks in both directions from the horizon.
    ray=abs(abs(sun-edge)-1.55*b)<.125
    add(rgb,i,c["sky"],ray*go*max(0.,.78-b))
    i,z=a["ray"],a["z"]
    light=a["sunward"]*np.cos(dawn*np.pi/6)+a["y"]*np.sin(dawn*np.pi/6)>0
    front=abs(z+.71-2.1*k)<.175+.078*morning
    add(rgb,i,c["sun"],front*light*go*.72)
    add(rgb,i,c["sky"],front*(~light)*go*.74)
    add(rgb,i,c["deep"],(abs(z-.41*np.sin(t*.88+a["y"]))<.052+.18*low)*(.36+.32*go))
    # Echo at the far horizon.
    v=a["v"]
    far=abs(np.sin((v+dawn)*np.pi/6))<.24+.20*morning
    add(rgb,a["rear"],c["deep"],far*go*.63)
    if morning:
        add(rgb,a["rear"],c["coral"],(np.cos((v-a["skip"])*np.pi)>.68)*morning*.7)
    rgb*=s.light*(.2+.8*min(1.,max(0.,s.togo/8)))

    # Diamond on the boundary. A whistle pitches it up, with a tail of three knots.
    p=dawn+a["side"]*(2.1+1.6*a["pitch"])+rise*(1-np.exp(-a["dart"]*3))
    d=((p-u+6)%12-6)*rise
    if double:
        d=(d+3)%6-3
    i=a["front"]
    head=abs(d)<.5+.14*wind
    bows=(d>.7)&(d<2.33)&(np.cos(11*d)>.08)
    rgb[i[head]]*=1-.88*wind
    add(rgb,i,c["sun"],(head|bows)*wind*s.hero_light)
    add(rgb,i,c["white"],(abs(d)<.29)*wind*s.hero_light)
    np.minimum(rgb,.86,out=rgb)
    rgb*=min(1.,.18+3*f.energy)
