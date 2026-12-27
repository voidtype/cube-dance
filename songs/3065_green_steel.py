"""A spork factory with a bent die. Kicks feed emerald blanks across the
waist of the press, the snare stamps the bowl and cuts two slots. Every
bass attack bends the neck back the other way. At the drop a giant spork
bites the roof, scrapes three trails of filings off it and upends its
bowl on the floor. In the last batch the tools attack from both sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Green Steel Spork","artist":"Kursa","bpm":174.0,"seconds":165}
SWATCHES = {"steel":"#00ff92","scale":"#007c56","acid":"#caff02","edge":"#baffee"}
KNOBS = {"bend":Knob(1.,.1,1.7),"filings":Knob(1.,.2,2.)}
PADS = {"bite":Pad("fire","acid"),"double":Pad("toggle","steel")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    # Unfold the front trusses at the middle of the floor, increasing
    # from left to right on the lintel. The spork can bend round a corner.
    w=np.maximum(abs(x),abs(y))+.0001
    u=np.where(abs(x)>abs(y),np.sign(x)*(1-.5*y/w),
               np.where(y>0,.5*x/w,np.sign(x)*2-.5*x/w))
    face=np.flatnonzero((z>.78)&(cube.posts|cube.corners|(abs(x)<.81)))
    post=np.flatnonzero(cube.posts)
    die=np.flatnonzero(cube.rails&(abs(x)>.81)&(abs(z)<.82))
    shelf=np.flatnonzero(cube.rails & (abs(x)<.81))
    return dict(score=Score(),h=Hero("bass",50,250),face=face,u=u[face],
                outer=(abs(x[face])+abs(y[face])>1.875),grain=cube.rng.random(cube.n).astype("f"),
                post=post,left=x[post]<0,rear=z[post]<0,y=y[post],
                die=die,depth=(1-z[die])*.5,top=y[die]>0,right=x[die]>0,
                shelf=shelf,x=x[shelf],high=y[shelf]>0,front=z[shelf]>0,
                stamp=9.,feed=9.,wob=9.,bite=99.,bend=0.,goal=.0,phase=.0,
                start=0,hit=0,flip=1,press=0,lot=0,load=.0)


def add(rgb,i,col,amount):
    j=np.flatnonzero(amount>.008)
    rgb[i[j]]+=amount[j,None]*col


def tool(v,rgb,c,tip,way,stage,power,hit,load):
    i=v["face"]
    d=(tip-v["u"])*way
    d-=4*np.floor(d*.25)
    # The cutting edge occupies three broad islands with deep black
    # slots, then a hollowed bowl with two polished rims and a thin tang.
    slot=(abs(d-.15)<.039)|(abs(d-.327)<.039)
    face=d<.46
    teeth=face&(~slot if stage>=2 else True)
    bowl=(d>=.46)&(d<.82)
    hollow=bowl&(~v["outer"])&(stage>0)&(d>.51)&(d<.77)
    handle=(d>.85)&(d<1.33+.39*load)
    neck=handle&v["outer"]
    rivet=(abs(d-1.28-.39*load)<.065)
    rgb[i[face|bowl|neck]]*=.05
    rgb[i[handle]]+=c["scale"]*(power*.7)
    rgb[i[(bowl&~hollow)|neck]]+=c["steel"]*(power*.93)
    rgb[i[teeth]]+=(c["steel"]*max(.15,1-hit)+c["acid"]*min(.87,hit)) * power
    rgb[i[rivet|(abs(d-.48)<.03)]]+=c["edge"]*(power*.63)
    rgb[i[d<.052]]+=c["edge"]*(power*.72)


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(h=Hero("bass",50,250), stamp=9.,feed=9.,wob=9.,bite=99.,
                 bend=0.,goal=0.,phase=0.,start=0,hit=0,flip=1,press=0,lot=0,load=0.)
    h=v["h"]
    s=v["score"].follow(f,h)
    b,e=f.dt/s.span,s.ear
    for key in ("stamp","feed","wob","bite"):
        v[key]+=b
    if e.kick: v["feed"]=0.
    if e.snap:
        v["stamp"]=0.
        v["press"]+=1
    if s.drop or f.pad["bite"].pressed:
        v.update(bite=0.,start=e.beats,stamp=0.,feed=0.,phase=0.,press=2)
        if s.drop:
            v["lot"]=s.drops
    if h.note or (h.on and abs(h.pitch-v["load"])>.18 and v["wob"]>.32):
        v["flip"]*=-1
        v.update(wob=0.,goal=v["flip"]*(.115+.20*h.pitch),load=h.pitch)
    v["bend"]+=(v["goal"]-v["bend"])*(1-np.exp(-b/.145))
    bend=v["bend"]*f.knob["bend"]
    age=v["bite"]
    blast=max(0.,min(1.,(10-age)/2))
    go=max(blast,s.drive)
    n=e.beats-v["start"]
    hot=blast>.01 or (bool(v["lot"]) and (go>.42 or s.storm>.62))
    reverse=n//8%2
    way=1-2*reverse
    k,a=v["feed"],v["stamp"]
    kick=max(0.,1-k/1.16)
    slam=max(0.,1-a/1.24)
    wob=max(np.exp(-v["wob"]/.5),.73*h.level)
    load=min(1.,.5*e.rumble+.68*h.level)
    v["phase"]+=b*(.22+.36*load)
    t=v["phase"]
    thin=.22+.78*min(1.,max(0.,s.togo/8))
    power=(.25+.36*go+.41*blast)
    # Feed rollers on the depth beams close round stock on the kick.
    i,d=v["die"],v["depth"]
    gap=abs(d-.5)
    roller=abs(gap-.08-.28*(1-kick))
    active=(v["top"]==bool(hot)) & ((v["right"]==bool(reverse)) | hot)
    add(rgb,i,c["scale"],active*(roller<.09)*power)
    add(rgb,i,c["steel"],active*(roller<.047)*power*(.4+.6*kick))
    add(rgb,i,c["acid"],(abs(d-.9+.96*k)<.115)*kick*go*.76)
    # A black hammer with a hard green lower lip. Its negative shape
    # cuts a mouth out of the column, squeezing a blank between the jaws.
    i,y,side=v["post"],v["y"],np.where(v["left"],-1.,1.)
    front=~v["rear"]
    offset=side*bend+.13*np.sin(t)
    stock=abs(y-offset)
    piston=.69-.56*slam
    bite=abs(stock-piston)
    if not hot:
        add(rgb,i,c["scale"],(stock<piston+.07)*(stock>.14)*power*(.22+.21*load)*front)
        add(rgb,i,c["steel"],(stock<.09+.085*load)*front*(.40+.19*wob))
        add(rgb,i,c["edge"],(bite<.053)*power*(.51+.49*slam)*front)
        add(rgb,i,c["steel"],(bite<.16)*(bite>.11)*go*.58)
    else:
        add(rgb,i,c["scale"],(bite<.145)*power*1.04)
        add(rgb,i,c["steel"],(abs(y-.78+1.7*a)<.21)*slam*power*.73)
    # Kick ejector shoots up, a snare sends fragments tumbling down.
    add(rgb,i,c["steel"],(abs(y+1-k*2.1)<.17)*kick*go*(front|hot)*.68)
    seed=v["grain"][i]
    rain=abs(y-1+2.3*a*a+seed*.39)
    add(rgb,i,c["acid"],(rain<.31)*(seed<.44*f.knob["filings"])*slam*go*.71)
    i,x=v["shelf"],v["x"]
    near=v["front"]
    # A progressively longer blank on the floor. During the scrape
    # the bowl pours onto it from one side, then the other.
    spread=.16+.26*load+.18*kick
    centre=.46*way*np.sin(t*1.43)
    spill=abs(x-centre)
    tipover=(age%8)/8
    wet=max(0.,1-abs(tipover-.79)*6) if hot else 0.
    base=(~v["high"])&(spill<spread)
    add(rgb,i,c["scale"],base*power*(.33+.54*near))
    add(rgb,i,c["steel"],base*(spill>spread-.18)*(.24+.43*kick)*near)
    add(rgb,i,c["acid"],base*wet*(v["grain"][i]<.75)*.75)
    add(rgb,i,c["steel"],(abs(x-way*(1-2*a))<.24)*v["high"]*slam*go*(near|hot))
    rgb*=s.light*thin
    # Stamp a blank at the foot, then show it standing on one side.
    # At the drop the same three teeth rake the top, pivot at the
    # corner and swing down. Each bass attack kinks the handle.
    if hot:
        travel=min(1.,max(0.,(tipover-.47)*3.6))
        tip=way*(.225+.41*min(1.,tipover*2.45)+1.52*travel)
        if n//16%2: tip+=.29*np.sin(2*t)
        if s.scene%3==2: tip=-tip
        stage=2
    else:
        tip=way*(2.27+.36*np.sin(t) if not go>.4 else 1.32+.54*np.sin(t))
        stage=min(2,v["press"]%4)
    tool_power=(.38+.21*go+.18*hot+.21*blast)*s.hero_light*(.45+.55*thin)
    tool(v,rgb,c,tip+bend*(1-.86*blast),way,stage,tool_power,(.66+.56*wob) if hot else .24*wob,load)
    if f.pad["double"].active or blast or (hot and (v["lot"]>1 or s.scene%3==1)):
        tool(v,rgb,c,tip+bend+2,way,2,tool_power*.83,.72+.55*wob,load)
    rgb*=min(1.,.14+3.2*f.energy)
