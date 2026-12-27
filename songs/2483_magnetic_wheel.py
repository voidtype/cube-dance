"""Sputnik is a magnetic wheel on a silver U. A red rim rolls down the
outside wire, flicks around the last millimetre and climbs back inside.
The lead lights the spokes one at a time. Bass bends a blue coil in its wake.
At the chorus the wheel jumps the gap and lands on a second U. For eight
beats both wheels track each other, then the new one steals the old one's spin."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Sputnik", "artist": "Sidney Owens & North South Connections, Sputnik", "bpm": 128.8, "seconds": 231}
SWATCHES = {"rim":"#ff0610", "magnet":"#0047ff", "wire":"#85cbff", "axle":"#edffff"}
KNOBS = {"diameter":Knob(1.,.67,1.38), "torque":Knob(1.,.38,1.72)}
PADS = {"launch":Pad("fire","rim"), "invert":Pad("toggle","magnet")}
TAU = 2*np.pi


def setup(cube):
    x,y,z=(cube.xyz.astype(np.float32)/1.3).T
    # Unroll four possible orientations of the bent wire. Keep both
    # parallel truss chords so the returning wheel can change tracks.
    frames=[]
    for X,Y in ((x,y),(y,-x),(-x,-y),(-y,x)):
        flat=np.abs(X)<np.abs(Y)
        along=np.where(flat,3+X,np.where(X<0,1-Y,5+Y))
        across=np.maximum(abs(X),abs(Y))
        frames.append((X,Y,along,across,flat & (Y>0)))
    return dict(score=Score(), hero=Hero("lead",465,1190),frames=frames,z=z,
                front=np.flatnonzero(z>.755),rear=np.flatnonzero(z<-.755),
                sides=np.flatnonzero(abs(z)<=.755), diagonal=cube.diagonals,
                time=0.,travel=.35,spin=0.,boost=0.,jump=99.,note=9.,pitch=.42,
                kick=9.,clap=9.,count=0,orient=0,low=0.,tooth=0, hand=1)


def paint(rgb,i,amount,tone):
    j=np.flatnonzero(amount>.01)
    if j.size:
        rgb[i[j]]+=amount[j,None]*tone


def wheel(rgb,i,x,y,c,cx,cy,size,angle,energy,strike,teeth):
    # The part of the disc intersecting the truss. One missing tooth
    # makes the rotation legible even when the rim catches a corner.
    near=np.flatnonzero((abs(x[i]-cx)<size)&(abs(y[i]-cy)<size))
    j=i[near]
    dx,dy=x[j]-cx,y[j]-cy
    r=np.hypot(dx,dy)/size
    turn=np.arctan2(dy,dx)-angle
    tyre=np.clip((1-r)*15,0,1)
    ring=tyre*(r>.43)*(.52+.48*(np.cos(turn)<.86))
    blades=(np.cos(teeth*turn)>.38)*(r<.49)
    hub=r<.205
    rgb[j]*=(1-tyre*.92)[:,None]
    paint(rgb,j,energy*(ring*1.12+tyre*.24),c["rim"])
    paint(rgb,j,energy*(blades*(.33+.57*strike)+hub*.96),c["axle"])


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",465,1190),travel=.35,spin=0.,boost=0.,jump=99.,
                 note=9.,kick=9.,clap=9.,count=0,orient=0,low=0.,tooth=0,hand=1)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    v["note"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.15 and v["note"]>.27):
        v.update(note=0.,pitch=h.pitch,tooth=v["tooth"]+1)
        v["spin"]+=.65
    if s.drop or f.pad["launch"].pressed:
        v.update(jump=0.,count=0,travel=0.,hand=-v["hand"],orient=2 if s.drops%2==0 else 0)
    else:
        v["jump"]+=b
        if e.beat:
            v["count"]+=1
            if v["count"]%32==0:
                v["orient"]=(v["orient"]+v["hand"])%4
    d,n,t=v["jump"],v["count"],v["time"]
    burst=min(1.,max(0.,(11-d)/3))
    drive=max(s.drive,burst)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    v["low"]+=(max(e.rumble,f.audio.bass)-v["low"])*(1-np.exp(-b/.11))
    v["boost"]=1. if e.beat or e.kick else v["boost"]*np.exp(-b/.3)
    kick,clap,low=v["kick"],v["clap"],v["low"]
    strike=max(np.exp(-v["note"]/.42),h.level*.64)
    way=(-1 if f.reverse else 1)*v["hand"]
    speed=f.knob["torque"]*way*(.24+drive*(.61+.29*(n//8%2)+.8*v["boost"])+.23*h.level)
    if not f.freeze:
        v["travel"]=(v["travel"]+b*speed)%12
        v["spin"]+=b*(speed*2.48+way*(.5+low))
    phase=v["travel"]
    position=6-abs(phase-6)
    outer=phase<6
    z=v["z"]
    x,y,u,r,bridge=v["frames"][(v["orient"]+2*f.pad["invert"].active)%4]
    # The wheel rolls round the bend, moving from chord to chord around the tip.
    chord=.88+.115*np.clip(min(position,6-position)*4,0,1)*(1 if outer else -1)
    cx=chord*np.clip(position-3,-1,1)
    cy=chord*(abs(position-3)-2 if abs(position-3)>1 else -1)
    if d<1.6:
        # Leave the rim and its spinning reflection on opposite ends of the gap.
        fly=min(1.,d/.94)
        cx=-.9*np.cos(np.pi*fly)
        cy=.91+.17*np.sin(np.pi*fly)-.92*max(0.,d-.94)**2
        v["travel"]=6-max(0.,d-.94)**2 if way<0 else 6+max(0.,d-.94)**2
    i=v["front"]
    # The silver wire always has a black break at the open end.
    edge=(r[i]>.955) if outer else (r[i]<.81)
    wire=(~bridge[i])&edge&(z[i]>.96)
    along=abs(u[i]-position)
    rail=(.21+.17*drive+.18*burst)*(.60+.40*np.cos(1.9*along)**2)
    paint(rgb,i,wire*rail,c["wire"])
    # Bass pushes the coils apart. Each kick pulls the two poles in.
    scale=1.16+.8*(1-low)
    teeth=abs((u[i]-position)*scale)
    magnet=abs(teeth-np.rint(teeth))<.11+.105*low
    field=(~bridge[i]) & (~edge) & magnet & (z[i]>.956)
    paint(rgb,i,field*(.25+.65*drive+.28*burst),c["magnet"])
    poles=np.minimum(u[i],6-u[i])
    squeeze=abs(poles-2.7*min(1.,kick*1.5))
    paint(rgb,i,(squeeze<.32)*(~bridge[i])*max(0.,1-kick)*(.23+.69*drive),c["rim"])
    # The snare springs the two free tips outwards down the empty side.
    slash=abs(abs(x[i])-.92+1.14*min(1.,clap*1.8))
    paint(rgb,i,bridge[i]*(slash<.24)*max(0.,1-clap)*(.32+.64*drive),c["wire"])
    # A pitched lead strikes a particular turn on the open span, held
    # until the next hit. Two notches on either side show its polarity.
    off=abs(x[i]-(v["pitch"]-.5)*1.38*(-1 if v["tooth"]%2 else 1))
    paint(rgb,i,(off<.107)*bridge[i]*(.22+.87*strike),c["axle"])
    paint(rgb,i,(abs(off-.22)<.029)*bridge[i]*(.35+.58*strike),c["rim"])
    # The depth rails are return springs. One pair answers the kick,
    # the other catches the snap. Hats sparkle off the lacing.
    j=v["sides"]
    age=np.where(y[j]<0,kick,clap)
    dist=abs(z[j]-.74+np.minimum(age*2.1,1.5))
    paint(rgb,j,(dist<.24)*np.clip(1.17-age,0,1)*(.18+.74*drive),c["magnet"])
    paint(rgb,j,(abs(dist-.30)<.036)*np.clip(.9-age,0,1)*drive,c["wire"])
    paint(rgb,i,v["diagonal"][i]*(x[i]*y[i]*(-1 if n//8%2 else 1)>0)*min(.68,1.9*e.air)*(.28+.72*e.crack),c["wire"])
    j=v["rear"]
    ghost=(~bridge[j]) & (abs(u[j]-(6-position))<.72+.46*low)
    paint(rgb,j,ghost*(r[j]>.955)*(.09+.21*drive+.39*burst),c["magnet"])
    if burst:
        paint(rgb,j,ghost*(r[j]<.8)*(.10+.19*drive+.40*burst),c["rim"])
        paint(rgb,i,bridge[i]*(abs(x[i])>.26)*burst*.80,c["magnet"])
        paint(rgb,i,(~bridge[i])*(poles<1.34)*burst*.46,c["wire"])
    if d<1.55:
        # Leave one dark span to cross, then let the receiving wire snap tight.
        rgb[i[bridge[i]]]*=min(1.,max(0.,(d-.9)*2))
    rgb*=s.light*(.17+.83*min(1.,s.togo/8))
    radius=(.41+.10*strike+.12*low+.16*burst)*f.knob["diameter"]
    spin=v["spin"]+v["tooth"]*.45
    if burst:
        wheel(rgb,j,x,y,c,-cx,cy,radius*1.2,-spin,burst*.84,strike,4)
    wheel(rgb,i,x,y,c,cx,cy,radius,spin,(.86+.25*strike)*s.hero_light,strike,3+n//16%2)
    rgb*=min(1.,.23+3*f.energy)
