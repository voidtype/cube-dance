"""Here We Go. Five vermilion cars winch up the right post a tooth at a
time. A brass pawl skips from car to car on the stabs. The nose hangs over
the left precipice until the drop releases the chain. The train dives,
bottoms out on the kick buffers and rolls over the roof. Another time the
switch points split the ride into two opposing loops down the sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Here We Go", "artist": "Hard Rock Sofa, Swanky Tunes", "bpm": 128.0, "seconds": 361}
SWATCHES = {"car": "#ff2603", "brake": "#af0b05", "brass": "#ffac23", "chain": "#fff1be"}
KNOBS = {"gravity": Knob(1,.55,1.45), "coupling": Knob(1,.77,1.23)}
PADS = {"plunge": Pad("fire","car"), "switch": Pad("toggle","brass")}


def track(cube, corners):
    # The chain is one outside stringer. At the bends it is caught by
    # the diagonal braces, with one continuous distance through each joint.
    d = np.full(cube.n,-1.,np.float32)
    for j,a in enumerate(corners):
        i,u = cube.route(a,corners[(j+1)%4])
        d[i] = j+u
    for j,a in enumerate(corners):
        d[cube.corner[a]] = j
    i = np.flatnonzero(d>=0)
    p = np.sort(np.abs(cube.xyz[i]),axis=1)
    thin = np.where(cube.corners[i],cube.diagonals[i],p[:,1]>1.26)
    return i,d[i],thin


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    return dict(score=Score(), hook=Hero("stab",300,1120),
                face=track(cube,(3,1,5,7)), left=track(cube,(3,1,0,2)),
                right=track(cube,(7,5,4,6)), side=np.flatnonzero(cube.rails & (np.abs(x)>.8)),
                z=z, x=x, y=y, feet=np.flatnonzero(cube.posts),
                cross=np.flatnonzero(cube.rails & (z>.8)), turn=0., chain=2.,
                start=0, fall=99., ride=0., hook_age=9., car=0, kick=9., snap=9., bass=0.)


def paint(rgb,i,col,w):
    j = np.flatnonzero(w>.01)
    rgb[i[j]] += w[j,None].astype(np.float32)*col


def train(v,rgb,c,path,pos,pitch,way,power,voice,fall,go):
    i,u,rail = path
    lag = (way*(pos-u))%4
    seat = np.floor(lag/pitch).astype(int)
    length = lag-seat.astype(np.float32)*np.float32(pitch)
    # Small gaps between rigid cars, and a bright narrow bumper at the nose.
    cars = (seat<5) & (length<.64*pitch)
    lit = cars*(.71+.29*(seat%2==0))*power
    paint(rgb,i,c["car"],lit)
    paint(rgb,i,c["brass"],(length<.14*pitch)*lit*.85)
    # Sparks dragged out of the wheels, longer at the bottom of a dive.
    skid = (lag>4.73*pitch) & (lag<4.73*pitch+.13+.17*v["bass"])
    paint(rgb,i,c["brake"],skid*go*(.44+.5*rail))
    ahead = (4-lag)%4
    chain = (ahead<.50+.30*go) & rail
    paint(rgb,i,c["brass"],chain*(.38+.46*go))
    teeth = (ahead<.57) & (abs(ahead*5-np.rint(ahead*5))<.13)
    paint(rgb,i,c["chain"],teeth*(.28+.6*voice))
    # The pawl picks out exactly one car. The nose stays pale on the dive.
    held = cars & (seat==v["car"])
    paint(rgb,i,c["chain"],held*(.31+.96*voice))
    paint(rgb,i,c["chain"],(seat==0)*(length<.64*pitch)*(.51+.4*fall)*power)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hook=Hero("stab",300,1120),turn=0.,chain=2.,start=0,fall=99.,
                 ride=0.,hook_age=9.,car=0,kick=9.,snap=9.,bass=0.)
    h=v["hook"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop or f.pad["plunge"].pressed:
        v.update(fall=0.,ride=0.,start=e.beats,car=0)
    else:
        v["fall"]+=b
    n=e.beats-v["start"]
    act=(s.scene+max(0,s.drops-1))%4
    mirror=n//8%2
    fall=v["fall"]
    rush=np.clip((12-fall)/4,0,1)
    running=rush>.01 or (s.drops and s.storm>.55 and s.calm<4)
    go=max(rush,s.drive)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.13))
    bass=v["bass"]
    v["hook_age"]+=b
    if h.note:
        v["car"]=(v["car"]+(2 if mirror else 1))%5
        v["hook_age"]=0.
    voice=max(h.level*.56,np.exp(-v["hook_age"]/.43))
    v["turn"]+=b
    if running:
        # Rapid descent and slow roll over the crown. The following
        # carriage stretches away from its neighbour on each descent.
        speed=(1.,1.18,1.42,.92)[act]
        if fall<2:
            speed=.3+1.25*min(1.,fall*1.4)
        v["ride"]+=b*speed*f.knob["gravity"]*(1+.25*bass)
        r=v["ride"]
        pos=.19+r-.32*np.sin(r*np.pi/2)
        pitch=(.34+.062*np.sin(r*np.pi/2))*f.knob["coupling"]
        v["chain"]=pos%4
    else:
        # Lift one tooth on each beat, slowing to a dead stop with the
        # first car hanging in space for the last two beats.
        if s.togo<32:
            p=1-min(1.,max(0.,(s.togo-2)/30))
            goal=2.02+2.17*(1-(1-p)**1.45)
            goal=np.rint(goal*16)/16
        else:
            goal=1.12+1.8*(.5-.5*np.cos(np.pi*(n%32)/16))
            if s.calm>4:
                goal=2.18+.42*np.sin(v["turn"]*.28)
        v["chain"]+=(goal-v["chain"])*(1-np.exp(-b/.092))
        pos=v["chain"]
        pitch=.31*f.knob["coupling"]
    # Kick compresses the springs at the foot of the towers. The bass
    # sets the length of the red brake shoes along both return tracks.
    i=v["feet"]
    k=v["kick"]
    spring=.74*min(1.,k*1.65)**2
    d=v["y"][i]+.72-spring
    paint(rgb,i,c["car"],(abs(d)<.196)*max(0.,1-k)*go*(v["z"][i]>0))
    paint(rgb,i,c["brass"],(abs(d)<.066)*max(0.,1-k)*go)
    i=v["side"]
    z,y=v["z"][i],v["y"][i]
    pad=abs(z-.32*np.sign(v["x"][i])*(1-2*mirror))
    shoe=(pad<.115+.38*bass) & (y<0)
    paint(rgb,i,c["car"],shoe*go*(.36+.6*bass))
    # The clap snaps the overhead safety bars shut, hats click the links.
    snap=v["snap"]
    clamp=abs(z-(.76-1.62*min(snap*1.5,1)))
    paint(rgb,i,c["brass"],(y>0)*(clamp<.32)*max(0.,1-snap)*go)
    paint(rgb,i,c["chain"],(y>0)*(np.cos(18*z)>.67)*e.air*max(0.,1-5*abs(f.audio.beat-.5)))
    i=v["cross"]
    x=v["x"][i]
    paint(rgb,i,c["brass"],(v["y"][i]>0)*(abs(abs(x)-max(0.,.8-snap*1.95))<.18)*max(0.,1-snap)*go)
    paint(rgb,i,c["brake"],(v["y"][i]<0)*(abs(x)<.10+.43*bass)*go*.84)
    # Switch points open on alternate drops, then every sixteen beats.
    switch=bool((act+n//16)%2) ^ f.pad["switch"].active
    power=.57+.28*go+.33*rush
    if running and switch:
        for side,offset in (("left",0.),("right",1.65+.35*mirror)):
            train(v,rgb,c,v[side],pos+offset,pitch,1,power,voice,rush,go)
    else:
        train(v,rgb,c,v["face"],pos,pitch,1,power,voice,rush,go)
        if running:
            # The return is visible in the depths through the front loop.
            j,u,rail=v["right" if pos%4<2 else "left"]
            gap=(u+pos)%4
            paint(rgb,j,c["car"],(u>1)*(gap<1.2)*(np.cos(16*gap)>-.18)*(.39+.31*bass))
            paint(rgb,j,c["brass"],(u>1)*(gap<.13)*power)
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*min(1.,.17+3.4*f.energy)
