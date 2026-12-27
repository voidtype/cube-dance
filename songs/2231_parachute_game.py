"""The children hold a play parachute in a ring. Their hands stay at the seams as the
singer pulls the panels taut. The kick sends a billow through it, the clap flips its hem.
On the first drop it balloons overhead, tossing a whistle kite between opposite hands.
The second drop turns the canopy inside out, sending two kites round its scalloped edge."""
import numpy as np
from cube_dance.songkit import Hero,Score

API = 1
SONG = {"title":"World, Hold On (Children Of The Sky) - Club Mix","artist":"Bob Sinclar/Steve Edwards","bpm":127.0,"seconds":487}
SWATCHES = {"sun":"#ffc400","coral":"#ff4a26","white":"#fff3dc","sky":"#1f8dff","deep":"#0a3cc8"}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    front=np.flatnonzero(z>.77)
    across=np.flatnonzero(abs(z)<=.77)
    back=np.flatnonzero(z<-.77)
    # One unit per panel. Even seams run through the four crossed corner pieces.
    u=np.arctan2(y,x)*(4/np.pi)-1
    seam=np.rint(u)
    return dict(score=Score(), voice=Hero("voice",300,920), kite=Hero("lead",960,2120),
                front=front, rear=back, across=across, u=u[front], v=u[back],
                depth=z[across], corner=seam[across], pole=seam[front], d=u[front]-seam[front],
                fold=(abs(x[front])+abs(y[front])>1.88) & cube.diagonals[front],
                t=0.,beat=0, punch=9., flip=9., dart=9., pitch=.5, from_hand=0., to_hand=0.,
                shift=0., turn=1., bass=0., sing=9., call=0)


def shine(rgb,i,level,c):
    j=np.flatnonzero(level>.01)
    k=i[j]
    amount=level[j]
    for axis in range(3):
        rgb[k,axis]+=c[axis]*amount


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(voice=Hero("voice",300,920),kite=Hero("lead",960,2120),t=0.,beat=0,
                 punch=9.,flip=9.,dart=9.,shift=0.,sing=9.,bass=0.,from_hand=0.,to_hand=0.)
    h=a["voice"]
    s=a["score"].follow(f,h)
    e,dt=s.ear,f.dt/s.span
    w=a["kite"].hear(f.audio,e,f.dt,s.span)
    if s.drop:
        a.update(beat=e.beats,shift=0.,t=0.)
    n=e.beats-a["beat"]
    a["t"]+=dt
    t=a["t"]
    burst=min(1.,max(0.,(12-s.since)/4))
    go=max(s.drive,burst)
    second=s.drops>=2
    act=(s.scene+2*second)%5
    a["punch"]=0. if e.kick or s.drop else a["punch"]+dt
    a["flip"]=0. if e.snap else a["flip"]+dt
    a["sing"]+=dt
    if h.note:
        a["sing"]=0.
        a["call"]+=1
    if e.snap:
        a["turn"]*=-1
    k,b=a["punch"],a["flip"]
    a["bass"]+=(max(e.rumble,f.audio.bass)-a["bass"])*(1-np.exp(-dt/.17))
    bass=min(1.,a["bass"])
    a["shift"]+=dt*(.16+go*(.43+.17*act))*(1 if n//16%2==0 else -1)
    # Four large alternating gores of cloth. A different pair of hands leads each figure.
    i,u,d,j=a["front"],a["u"],a["d"],a["pole"]
    phase=a["shift"]*np.pi
    if act==0:
        wave=np.cos(np.pi*j+phase)
    elif act==1:
        wave=np.sin(np.pi*.5*j-phase)
    elif act==2:
        wave=np.cos((j-1)*np.pi*.25+phase)*(-1 if n//8%2 else 1)
    elif act==3:
        wave=np.sin(abs(j-1)*np.pi*.5+phase)
    else:
        wave=np.cos(np.pi*j*.75-phase)*np.sin(t*.8)
    pump=np.clip(1.15-abs(abs(d)-k*.83)*9,0,1)*go
    reach=.066+.072*bass+.102*wave+.052*h.level+.125*burst
    if second:
        distance=.5-abs(d)
    else:
        distance=abs(d)
    if s.calm>5:
        distance=abs(d-.21*np.sin(t*.56+j*1.57))
    shown=(distance<reach) & ((j%2==0) | (go>.4) | (wave>0))
    colour=(j+n//8)%4
    weight=(.52+.15*wave+.13*go+.11*burst)
    for idx,hue in enumerate(("coral","sky","sun","deep")):
        shine(rgb,i,(shown & (colour==idx))*weight,c[hue])
    # The children at each seam, passing a squeeze from hand to hand.
    hold=(np.abs(d)<.056+.040*h.level) & ((j%2==0) | (h.level>.35))
    call=(j-a["call"])%4==0
    grip=hold*(.21+.20*h.level+.40*call*np.exp(-a["sing"]/.5))
    shine(rgb,i,grip*(~a["fold"]),c["white"])
    shine(rgb,i,pump*.52,c["sky"])
    lip=np.abs(d-a["turn"]*(min(1.,b*2)-.5))
    shine(rgb,i,(lip<.078)*max(0.,1.-b*1.4)*go*.76,c["sun"])

    # The slack falls away from the crowd. Bass moves the crease in depth and
    # every downbeat blows the hem out to the back, where it catches on the frame.
    i,z=a["across"],a["depth"]
    distance=abs(z-.42*np.sin(a["corner"]*1.57+phase))
    shine(rgb,i,(distance<.068+.15*bass)*(.28+.43*go),c["deep"])
    band=abs(z-.72+1.84*k)<.154+.042*burst
    shine(rgb,i,band*go*.67,c["coral"] if n//8%2 else c["sky"])
    i,v=a["rear"],a["v"]
    fold=abs(np.sin((v+a["shift"])*np.pi*.5))<.23+.08*burst
    use=np.cos(v*np.pi*.5-phase*.5)>.18
    shine(rgb,i,fold*(use | (burst>.3))*go*.44,c["sky"])
    if burst:
        # Ribs of sunlight appear through the canopy as it inflates.
        arch=np.abs(z-.7*np.cos(s.since*np.pi*.5))
        shine(rgb,a["across"],(arch<.21)*burst*.74,c["sun"] if not second else c["coral"])
        shine(rgb,i,(abs(v-np.rint(v))<.061)*burst*.54,c["sun"])
    rgb*=s.light*(.20+.80*min(1.,max(0.,s.togo/8)))

    # Whistle. Throw across the crown, land on a new seam and leave a row of bows.
    a["dart"]+=dt
    if w.note or (w.on and abs(w.pitch-a["pitch"])>.145 and a["dart"]>.27):
        a.update(from_hand=a["to_hand"],to_hand=(2.95-1.65*w.pitch if a["to_hand"]<1 else -.95+1.65*w.pitch),
                 dart=0.,pitch=w.pitch)
    flight=min(1.,a["dart"]/.66)
    p=a["from_hand"]+(a["to_hand"]-a["from_hand"])*(1-(1-flight)**2)
    p+=.23*np.sin(t*1.12)
    wind=max(w.shine,np.exp(-a["dart"]/.56))
    q=np.abs((u-p+4)%8-4)
    if second and go>.45:
        q=np.minimum(q,4-q)
    i=a["front"]
    rgb[i[q<.48]]*=1-.85*wind
    shine(rgb,i,((q<.34) | ((q<1.12)&(q>.42)&((q*4)%1<.42)))*wind*s.hero_light,c["sun"])
    shine(rgb,i,(q<.17)*wind*s.hero_light,c["white"])
    np.minimum(rgb,.87,out=rgb)
    rgb*=min(1.,.18+3*f.energy)
