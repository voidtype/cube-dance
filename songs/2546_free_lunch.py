"""A nickel Automat. A coin rolls across the roof, falls through the menu and
bounces into the tray. Each distorted stab empties a compartment. Bass rotates
the stock, and the clap snaps the chrome shut on the wrong dessert. On the
drop the lock breaks and the drums spin all the way around the front. The
second jam spits the coins back up and runs the two halves against one another."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title":"Distomatique","artist":"Wolfgang Gartner","bpm":126.0,"seconds":215}
SWATCHES = {"cherry":"#ff0067","jelly":"#30ffbf","custard":"#ffca50",
            "nickel":"#e2edff","glass":"#5153ba"}
KNOBS = {"gravity":Knob(1,.55,1.65),"gears":Knob(1,.4,1.7)}
PADS = {"coin":Pad("fire","nickel"),"jam":Pad("hold","cherry")}


def setup(cube):
    a=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    # Measure from the middle of the coin slot over either shoulder to the tray.
    front=(z>.74) & (cube.posts|a.corner|(abs(x)<abs(z)))
    i=np.flatnonzero(front)
    dx,dy=abs(x[i]),y[i]
    u=np.where(dy>dx,dx,np.where(dy < -dx,4-dx,2-dy))
    # Separate the chrome lip and the food on the two chords of the beam.
    outside=np.maximum(dx,abs(dy))>.90
    side=(x[i]>0).astype(int)
    shelf=np.floor(u*2).astype(int).clip(0,7)
    slot=shelf+8*side
    depth=np.flatnonzero(cube.rails & (abs(x)>abs(z)) & (z>-.50))
    return dict(hero=Hero("stab",340,1130),score=Score(),front=i,u=u,side=side,slot=slot,
                outer=outside,trim=a.corner[i],wire=cube.diagonals[i],
                depth=depth,feed=(.78-z[depth]),lane=np.sign(x[depth]*y[depth]),
                shelf=shelf,stock=np.array([0,1,0,2,0,1,2,0,2,0,1,0,2,1,0,1]),
                t=0.,start=0,roll=0.,target=0.,kick=9.,clap=9.,jam=0.,bass=0.,note=9.,
                coins=[],vacant=np.full(16,9.),hit=0,turn=1,stops=0.,pulse=0.)


def enamel(rgb,i,c,a):
    j=np.flatnonzero(a>.009)
    level=a[j].astype(np.float32)
    k=i[j]
    for ch in range(3):
        rgb[k,ch]+=c[ch]*level


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",340,1130),coins=[],kick=9.,clap=9.,jam=0.,note=9.,pulse=0.,
                 start=0,target=0.,roll=0.,stops=0.,turn=1,bass=0.)
        v["vacant"][:]=9.
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["t"]+=b
    v["note"]+=b
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["clap"]=0. if e.snap else v["clap"]+b
    if s.drop:
        drops=s.drops
        if f.track and getattr(f.track,"phrases",None):
            drops=max(drops,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.3*s.span))
        v.update(start=e.beats,turn=-1 if drops%2==0 else 1,roll=0.,target=0.,stops=0.)
        v["coins"].clear()
        v["vacant"][:]=9.
    n=e.beats-v["start"]
    fan=max(0.,min(1.,(11-s.since)/3))
    go=max(s.drive,fan)
    free=max(fan,float(f.pad["jam"].held),s.storm if s.drops and s.calm<4 else 0.)
    v["jam"]+=(free-v["jam"])*(1-np.exp(-b/.6))
    jam=max(v["jam"],fan)
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.12))
    low=v["bass"]
    # Ratchet one or two shelves forward on bass attacks. The motor coasts
    # between them when its governor fails, with a hard stop every fourth beat.
    if e.kick:
        v["target"]+=.5 if n//8%2 else 1.
    v["roll"]+=(v["target"]-v["roll"])*(1-np.exp(-b/.16))
    brake=.12 if n%4==3 and n//16%2 else 1.
    v["stops"]+=b*jam*brake*(1.15+2.28*low)*f.knob["gears"]
    v["pulse"]*=np.exp(-b/.38)
    empty=v["vacant"]
    refill=(empty<.78)&(empty+b>=.78)
    v["stock"][refill]=(v["stock"][refill]+1+n%2)%3
    empty+=b
    if h.note:
        v["hit"]+=1
        door=(2+int(4*h.pitch)%4)+8*(v["hit"]%2)
        empty[door]=0.
        if jam>.7:
            empty[15-door]=0.
        v.update(note=0.,pulse=1.)
    # The nickel is subject to gravity only in the vertical section.
    if f.pad["coin"].pressed or (e.beat and n%4==0) or s.drop:
        v["coins"].append([0.,(n//4+v["hit"])%2])
        if s.drop or f.pad["coin"].pressed:
            v["coins"].append([0.,1-v["coins"][-1][1]])
    v["coins"]=v["coins"][-4:]
    i,u,r,slot=v["front"],v["u"],v["side"],v["slot"]
    outer,trim=v["outer"],v["trim"]
    right=(r==1)
    # Counter-rotating strips reveal the next course through fixed glass.
    direction=np.where(right,-1.,1.).astype(np.float32)
    if (v["turn"]==1) != (n//16%2==1):
        direction[:]=1
    turn=(v["roll"]*.64+v["stops"])*direction*v["turn"]
    roll=u*2-turn
    cell=np.floor(roll).astype(int)
    local=roll-cell
    index=(cell+8*r)%16
    dish=v["stock"][index]
    age=empty[slot]
    lift=np.clip(1-age/.78,0,1)
    flip=max(0.,1-v["clap"]*1.65)
    # The polished edges meet at the front of each opening. On a clap they
    # slide across the glass. The black band is the emptied compartment.
    g=u*2-v["shelf"]
    edge=abs(g-(.11+.70*flip))
    panel=(~trim)&(age>.54)
    border=(edge<.055+.05*flip)&(~trim)
    size=.21+.08*low+.067*jam
    food=(abs(local-.5)<size)&panel&(~outer | (local<.44+.38*jam))
    light=(.52+.21*go+.26*jam)*(.73+.27*low)
    for j,label in enumerate(("cherry","jelly","custard")):
        enamel(rgb,i,c[label],food*(dish==j)*light)
    enamel(rgb,i,c["glass"],border*(.66+.26*go))
    enamel(rgb,i,c["nickel"],border*outer*(.38+.61*flip)*go)
    # Kick slams the tray in from each end and leaves the pie on the counter.
    push=min(1.,v["kick"]*1.68)
    tray=abs(u-(3.11+.78*push))
    enamel(rgb,i,c["cherry"],(tray<.24)*go*(.4+.6*e.thump))
    enamel(rgb,i,c["custard"],(tray<.12)*go*(1-push))
    # The corner drums have three sectors, a cam, and a separate clutch.
    wheel=(u*4+turn*1.45+low)%1.
    cut=(wheel<.42+.16*jam)
    enamel(rgb,i,c["cherry"],trim*cut*(~v["wire"])*(.43+.47*go+.28*fan))
    enamel(rgb,i,c["jelly"],trim*(~cut)*v["wire"]*jam*.84)
    # Incoming stock is visible end-on through the two side slots.
    k=v["depth"]
    belt=(v["feed"]*1.65+v["lane"]*v["roll"]+v["stops"])%1
    pack=(belt<.28+.20*jam)
    enamel(rgb,k,c["glass"],pack*(.42+.42*go))
    enamel(rgb,k,c["jelly"],(belt<.11)*jam*.83)
    rgb*=s.light*(.18+.82*min(1.,max(0.,s.togo/8)))
    # A blade of silver whips up at the leading edge of the empty box.
    nickel=(abs(g-lift)<.24)*np.sqrt(lift)
    enamel(rgb,i,c["nickel"],nickel*s.hero_light*1.22)
    enamel(rgb,i,c["jelly"],(age<.42)*outer*(1-nickel)*s.hero_light)
    # The second jam exposes the two long pink drive shafts in turn.
    if v["turn"]<0 and jam>.6:
        shaft=(u>1.18)&(u<2.82)&outer&(right==(n%2==0))
        rgb[i[shaft]]=c["cherry"]*jam*s.light*(.62+.36*low)
    for coin in v["coins"]:
        coin[0]+=b*f.knob["gravity"]
        a=coin[0]
        if a<.82:
            place=a/.82
        elif a<2.1:
            place=1+2*((a-.82)/1.28)**2
        elif a<2.68:
            place=3-.42*np.sin((a-2.1)*np.pi/.58)
        else:
            place=3+(a-2.68)*1.38
        if v["turn"]<0:
            place=4-place
        gap=(place-u)*v["turn"]
        same=(r==coin[1])
        rgb[i[same & (abs(gap)<.31)]]*=.06
        enamel(rgb,i,c["custard"],same*(gap>.15)*np.maximum(0.,1-gap/.62)*s.hero_light)
        enamel(rgb,i,c["nickel"],same*(abs(gap)<.157)*s.hero_light*1.15)
    v["coins"]=[coin for coin in v["coins"] if coin[0]<3.75]
    rgb*=min(1.,.21+f.energy*3.3)
