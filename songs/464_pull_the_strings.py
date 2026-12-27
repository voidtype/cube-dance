"""Messiah Complex. An ivory marionette hangs from a mahogany control bar.
Two strings on either side work the hands and feet, the fifth pulls the
head sideways on each lead attack. The snare jerks the elbows and the kick
buckles the knees. At the drop the wires crumple. The puppet yanks its own
control bar down to its feet and makes the hand dance instead. The second
time the whole theatre hangs upside down, one side slipping before the other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Messiah Complex - Album Mix", "artist": "Urbandawn", "bpm": 173.0, "seconds": 278}
SWATCHES = {"bone":"#fff1d7","wire":"#ffa600","wood":"#af0929",
            "velvet":"#690019","knot":"#ff3420"}
KNOBS = {"Tension": Knob(1.,.4,1.65), "Stride": Knob(1.,.5,1.6)}
PADS = {"Tug": Pad("fire","wire"), "Cut": Pad("hold","knot")}


def setup(cube):
    x,y,z=(cube.xyz.astype('f')/1.3).T
    # Two separate rods of each truss carry the strings. The middle
    # of each beam is reserved for the bone and its dark hinge.
    p=np.flatnonzero(cube.posts)
    outside=abs(x[p])-abs(z[p])
    axis=np.where(abs(x)<abs(z),x,z)
    rails=np.flatnonzero(cube.rails)
    ends=np.flatnonzero(cube.corners)
    row=(x[p]>0).astype(int)+2*(z[p]<0)
    return dict(score=Score(),hero=Hero("lead",297,1020),
                p=p, y=y[p], row=row, fore=(z[p]>0),
                hand=outside>.035, foot=outside<-.035,
                rails=rails, u=axis[rails], at_front=z[rails]>.78,
                pair=x[rails]>0, side=abs(z[rails])<.78, top=y[rails]>0,
                ends=ends, high=y[ends]>0, right=x[ends]>0,
                crowd=z[ends]>0, diag=cube.diagonals[ends],
                t=0.,start=0,age=99.,scene=0,step=0,snap=1,hit=9.,crack=9.,
                note=9.,key=0.,hook=-1,low=0.,bar=1.,tilt=0.,
                angle=np.zeros(4,'f'),speed=np.zeros(4,'f'),shift=np.arange(4,dtype='f'))


def add(rgb,i,c,a):
    j=np.flatnonzero(a>.012)
    if len(j):
        k=i[j]
        v=a[j].astype('f',copy=False)
        for channel in range(3):
            rgb[k,channel]+=v*c[channel]


def block(distance,width):
    return np.clip((width-abs(distance))*42+.5,0,1)


def render(f,rgb):
    st,c=f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",297,1020),start=0,age=99.,scene=0,step=0,
                  hit=9.,crack=9.,note=9.,low=0.,bar=1.,tilt=0.)
        st["angle"].fill(0)
        st["speed"].fill(0)
    h=st["hero"]
    s=st["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    st["t"]+=b
    t=st["t"]
    st["age"]+=b
    if s.drop:
        st.update(age=0.,start=e.beats,scene=s.drops,bar=1.,tilt=0.,step=0)
        if f.track and f.track.phrase:
            seq=f.track.phrases
            st["scene"]=max(s.drops,sum(p.kind=="chorus" and (j==0 or seq[j-1].kind!="chorus")
                                for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0)+.12))
    age=st["age"]
    n=e.beats-st["start"]
    turned=st["scene"]>=2
    act=(s.scene+int(turned))%4
    flip=1-2*(n//8%2)
    duet=n//16%2
    drop=max(0.,min(1.,(11-age)/3))
    go=max(drop,s.drive)
    rebel=bool(st["scene"] and (drop or (s.storm>.62 and s.calm<5)))
    st["low"]+=(e.rumble-st["low"])*(1-np.exp(-b/.14))
    bass=st["low"]
    st["hit"]+=b
    st["crack"]+=b
    st["note"]+=b
    if e.kick or s.drop:
        st["hit"]=0.
        st["step"]=1-st["step"]
    if e.snap:
        st["crack"]=0.
        st["snap"]=1-st["snap"]
    if h.note or (h.on and abs(h.pitch-st["key"])>.2 and st["note"]>.28) or f.pad["Tug"].pressed:
        st.update(note=0.,key=h.pitch,hook=-st["hook"])
        st["speed"][int(st["hook"]>0)]+=1.65
    kick=max(0.,1-st["hit"]*1.45)
    crack=max(0.,1-st["crack"]*1.25)
    tug=max(.71*h.level,np.exp(-st["note"]/.40))
    cut=f.pad["Cut"].held
    # The first beat is slack. Over the next two the bar gathers speed
    # and hits the floor. On the return its two ends fight each other.
    release=min(1.,max(0.,(age-.65)/1.65)) if rebel else 0.
    slack=max(float(cut),drop*max(0.,1-age/1.65))
    goal=1-2*release**2
    if rebel and age>3:
        goal+=.16+.31*bass+.21*kick
        if act==2:
            goal+=.92*(.5+.5*np.cos(t*1.571))
    if cut:
        goal=-1.
    st["bar"]+=(goal-st["bar"])*(1-np.exp(-b/.13))
    st["tilt"]+=((.32*crack*flip+.23*st["hook"]*tug)*go-st["tilt"])*(1-np.exp(-b/.19))
    # Four damped shoulders. A plucked string overshoots before it
    # settles, with different tension and inertia at the far end.
    ids=st["shift"]
    hand=(ids%2==st["snap"]) | bool(duet)
    foot=(ids%2==st["step"]) | (act==3 and rebel)
    sign=1-2*(ids%2)
    load=.21*np.sin(t*(.64+go*.52)+ids*1.62)
    load+=.31*crack*hand+.17*(sign==st["hook"])*tug-.36*slack
    vel,angle=st["speed"],st["angle"]
    steps=max(1,int(np.ceil(b/.05)))
    dt=b/steps
    for _ in range(steps):
        vel+=dt*((load-angle)*60*f.knob["Tension"]-vel*8)
        angle+=dt*vel
    elbow=.32+np.clip(angle,-.38,.33)
    knee=-.63+f.knob["Stride"]*(.28*kick*foot+.14*bass+.065*np.sin(t*2+ids))
    knee=np.minimum(knee,elbow-.27)
    cross=st["bar"]+st["tilt"]*sign
    if turned and rebel:
        cross+=sign*.27*np.sin(1.56*t)
    i,row=st["p"],st["row"]
    inverted=turned and rebel
    y=-st["y"] if inverted else st["y"]
    power=np.where(st["fore"],1.,.06+.25*drop*crack).astype('f')
    # The unseen hand lifts just one wrist at a time before the drop.
    if not rebel:
        elbow+=.21*sign*np.sin(.83*t)
    elif act in (1,3):
        elbow+=.16*sign*flip*np.cos(2.1*t)
    joint=elbow[row]
    leg=knee[row]
    rod=cross[row]
    cord=st["hand"] & ((y-joint)*(y-rod)<0)
    cord|=st["foot"] & ((y-leg)*(y-rod)<0)
    if not rebel:
        # The free wrist dangles while the other is drawn up. The fingers
        # gather the loose cord in loops. Both sides pull taut in the build.
        free=(row%2==int(flip>0))
        if s.togo>8:
            bow=y-.21*np.sin(2.6*t)+.27*row
            loose=abs(bow*.96-np.rint(bow*.96))<.29
            cord &= (~free | loose)
            if duet:
                cord &= (~st["foot"] | free)
        else:
            knee+=.12*(1-max(0.,s.togo/8))
            leg=knee[row]
    if slack:
        curl=np.sin(19*y+row*2+6*t)
        cord &= curl>slack*1.55-1
    cord &= (abs(y-joint)>.21) & (abs(y-leg)>.17)
    add(rgb,i,c["wire"],cord*power*(.47+.26*tug+.25*drop))
    # Two ivory bones on each side of a black joint. Their lengths
    # change as the limbs foreshorten, then a red pin takes the weight.
    arm=block(abs(y-joint)-.142,.056+.030*crack)
    shin=block(abs(y-leg)-.113,.05+.034*kick)
    strength=(.48+.43*go+.19*drop)*power
    add(rgb,i,c["bone"],np.maximum(arm,shin)*strength)
    pin=np.maximum(block(y-joint,.033+.015*tug),block(y-leg,.030+.019*bass))
    add(rgb,i,c["knot"],pin*power*(.32+.62*go))
    # The control bar can be seen edge-on during the fall.
    add(rgb,i,c["wood"],block(y-rod,.099+.082*drop)*power*(.78+.44*go))
    add(rgb,i,c["wire"],block(y-rod-.057,.034)*power)
    # A fifth string runs from the temple to the head. Every note
    # turns the skull and wrenches the string taut, leaving two dark eyes.
    i,u=st["rails"],st["u"]
    roof=st["top"] ^ inverted
    front,side=st["at_front"],st["side"]
    head=.78*st["hook"]*(.29+.71*st["key"])*(.43+.57*tug)
    d=u-head
    face=front & roof
    eyes=abs(abs(d)-.067)<.029
    add(rgb,i,c["bone"],face*block(d,.176+.105*tug)*(~eyes)*(.52+.65*tug))
    line=(u*st["hook"]>head*st["hook"]+.24)
    add(rgb,i,c["wire"],line*face*(1-slack)*(.34+.54*tug))
    controls=roof ^ (release>.78)
    bar=block(u,.57+.15*drop)*(abs(u)>.24+.12*bass)
    add(rgb,i,c["wood"],bar*controls*front*(~face | (abs(d)>.29))*(.56+.52*go))
    # Kick lands two shoes. Snare snaps the loose ends of the strings
    # through the wings. Bass reels the velvet ropes into the proscenium.
    stride=(.28+.37*kick)*f.knob["Stride"]
    shoes=block(abs(u)-stride,.113+.075*kick)
    add(rgb,i,c["bone"],shoes*(~roof)*front*((st["pair"]==bool(st["step"]))|bool(drop))*(.43+.63*kick)*(.5+.5*go))
    swept=block(u-.83+1.85*min(1.,st["crack"]),.23+.16*drop)
    add(rgb,i,c["wire"],swept*side*(roof|bool(drop))*crack*go)
    rope=block(abs(u)-.74+.54*bass,.078+.084*bass+.045*drop)
    add(rgb,i,c["wood"],rope*side*((st["pair"]==bool(duet))^roof)*(.31+.66*go))
    if drop:
        fringe=abs(3*u-np.rint(3*u))<.25
        add(rgb,i,c["knot"],fringe*(~front)*roof*drop*.79)
    i=st["ends"]
    stone=st["high"] ^ inverted
    take=(st["right"]==bool(st["step"])) ^ stone
    hot=np.where(st["crowd"],1.,.08).astype('f')
    add(rgb,i,c["velvet"],hot*(take|bool(drop))*st["diag"]*(.48+.52*go))
    add(rgb,i,c["knot"],hot*st["diag"]*(stone==bool(release<.78))*(.38+.74*bass))
    add(rgb,i,c["wire"],hot*(~st["diag"])*take*max(drop,crack)*go)
    rgb*=s.light*(.19+.81*max(0.,min(1.,s.togo/8)))*min(1.,.14+3*f.energy)
