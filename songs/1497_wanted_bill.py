"""A wanted poster, loose in the midnight wind. A hammer pins each corner
in turn. The singer tugs the pale sheet between its black eye holes. A fist
comes through it at the drop and the nails shoot out. The scraps still carry
strips of raspberry ink. The second punch twists the bill into two torn halves."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title":"WANTED", "artist":"JEV", "bpm":170.0, "seconds":118}
SWATCHES = {"paper":"#ffe5dc","print":"#ff0955","carbon":"#98003e","night":"#502094"}
KNOBS = {"Gust":Knob(1.,.25,1.75), "Scraps":Knob(1.,.55,1.36)}
PADS = {"Punch":Pad("fire","print"), "Paste up":Pad("hold","paper")}


def setup(cube):
    g=Place(cube)
    x,y,z=g.x,g.y,g.z
    rim=np.flatnonzero((z>.76)&(cube.posts | cube.corners | (abs(x)<.78)))
    ribs=np.flatnonzero(cube.rails & (abs(x)>.78))
    far=np.flatnonzero((z<-.76)&(cube.posts | cube.corners | (abs(x)<.78)))
    # Four folded edges measured from the middle of the headline.
    def paper(i):
        u=x[i]/np.maximum(.1,np.maximum(abs(x[i]),abs(y[i])))
        v=y[i]/np.maximum(.1,np.maximum(abs(x[i]),abs(y[i])))
        return np.where(abs(u)>abs(v),np.sign(u)*(2-v),np.where(v>0,u,4*np.sign(u)-u))
    p=paper(rim)
    # The nearest nail, in hammer order, and distance along its two folds.
    nail=np.where(y[rim]>0,(x[rim]>0).astype(int),2+(x[rim]<0))
    return dict(hero=Hero("voice",280,730),score=Score(),rim=rim,rib=ribs,back=far,p=p,
                rear=paper(far),r=np.abs(p),nail=nail,offset=np.abs(abs(p)-np.where(y[rim]>0,1,3)),
                face=cube.diagonals[rim],lane=(g.lane[rim]-.5).astype(np.float32),
                z=z[ribs],side=np.sign(x[ribs]),high=y[ribs]>0,grain=g.grain[rim],
                crease=np.sin(p*27+g.lane[rim]*3).astype(np.float32),t=0.,k=9.,j=9.,v=9.,
                stamp=99.,nails=0,n=0,hit=0,wind=0.,ink=0.,burst=99.,order=0,
                start=0,call=0,pitch=.5,slam=0.,travel=0.,peel=0.)


def cut(x,w):
    return np.clip(.5+(w-abs(x))*34,0,1)


def dab(rgb,i,c,v):
    j=np.flatnonzero(v>.01)
    rgb[i[j]]+=v[j,None]*c


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(t=0.,k=9.,j=9.,v=9.,stamp=99.,nails=0,n=0,hit=0,wind=0.,ink=0.,
                 burst=99.,order=0,start=0,call=0,pitch=.5,slam=0.,travel=0.,peel=0.,
                 hero=Hero("voice",280,730))
    h=a["hero"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    if s.drop:
        num=s.drops
        if f.track and f.track.phrase:
            num=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                    for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.13) or num
        a.update(order=num,start=e.beats,nails=0,travel=0.,peel=0.,n=0,stamp=99.)
    a["burst"]=0. if s.drop or f.pad["Punch"].pressed else a["burst"]+b
    a["stamp"]+=b
    a["t"]+=b
    a["k"]=0. if e.kick or s.drop else a["k"]+b
    a["j"]=0. if e.snap else a["j"]+b
    a["v"]+=b
    if h.note or (h.on and abs(h.pitch-a["pitch"])>.21 and a["v"]>.32):
        a.update(call=a["call"]+1,v=0.,pitch=h.pitch)
    age=a["burst"]
    blast=min(1.,max(0.,(10-age)/2))
    go=max(s.drive,blast)
    second=a["order"]>=2
    count=e.beats-a["start"]
    half=count//8%2
    turn=count//16%2
    scene=(count//32+second)%3
    paste=f.pad["Paste up"].held
    scraps=(blast or (a["order"] and s.togo>32 and (s.drive>.32 or s.storm>.56))) and not paste
    if e.beat and not scraps:
        a["n"]+=1
    if not scraps and (e.kick or e.beat) and a["stamp"]>2.2:
        if a["nails"]<4 and (a["n"]>=1+6*a["nails"] or s.togo<6*(4-a["nails"])+4):
            a.update(hit=a["nails"],nails=a["nails"]+1,stamp=0.)
        elif a["nails"]==4 and e.kick:
            a.update(hit=(a["hit"]+1)%4,stamp=0.)
    if e.snap:
        a["peel"]+=.44
    a["peel"]*=np.exp(-b/.42)
    a["ink"]+=(e.rumble-a["ink"])*(1-np.exp(-b/.13))
    bass=min(1.,a["ink"])
    a["wind"]+=b*f.knob["Gust"]*(.27+.53*go+.3*e.air)
    a["travel"]+=b*(.42+.31*bass+.24*e.thump)*f.knob["Gust"]
    w,t=a["wind"],a["travel"]
    k,j=a["k"],a["j"]
    voice=max(h.level,np.exp(-a["v"]/.42))
    i,p,r,lane=a["rim"],a["p"],a["r"],a["lane"]
    # Light leaks from the alley through the two eye holes. The bass
    # rolls the printing press on the rear frame in broken slabs.
    rear=a["rear"]
    letters=rear*(1.22+.51*turn)+w*.24
    ink=cut(letters-np.rint(letters),.09+.095*bass)
    dab(rgb,a["back"],c["night"],ink*(.18+.4*go))
    # Kick drives a wedge of ink towards us. On a clap little tails
    # of paper are pulled back down the high rails into the dark.
    z=a["z"]
    foot=~a["high"]
    kick=cut(z+.89-2.34*k,.31+.21*bass)*foot*max(0.,1.-k*.76)
    pull=cut(z-.92+2.16*j,.36)*a["high"]*max(0.,1-j)
    dab(rgb,a["rib"],c["print"],kick*(.37+.78*go))
    dab(rgb,a["rib"],c["paper"],pull*(.21+.64*go))
    if blast:
        punch=z+.88-2.4*age
        dab(rgb,a["rib"],c["paper"],cut(punch,.59)*.82)
        curls=1.48*z+.62*a["side"]-w
        dab(rgb,a["rib"],c["print"],cut(curls-np.rint(curls),.16)*blast*.84)
    if not scraps:
        # The flapping free corners show the purple back of the paper.
        fixed=a["nail"]<a["nails"]
        lift=np.sin(2.8*w+2.2*p+1.4*lane)
        fold=np.abs(a["offset"]-.32-.32*lift)
        seen=(fixed | (lift>.08)) & (lane<.19)
        eyes=abs(r-.43)<.13
        border=seen & ~eyes & (a["offset"]>.165)
        dab(rgb,i,c["paper"],border*(.37+.19*h.level+.09*lift))
        dab(rgb,i,c["night"],(~fixed)*(lift<-.15)*(fold<.33)*.8)
        dab(rgb,i,c["print"],(fold<.15)*~eyes*(.55+.4*bass))
        # Four black nail heads, a rim lit by the hammer on contact.
        rgb[i[fixed & (a["offset"]<.145)]]=0
        ring=a["offset"]-min(.95,.19+1.18*a["stamp"])
        dab(rgb,i,c["paper"],cut(ring,.18)*(a["nail"]==a["hit"])*max(0.,1.18-a["stamp"]))
    else:
        # Two rips run outward from the eyes. The second time they
        # wind up the opposite posts like the ends of a wrung cloth.
        rag=.065*a["crease"]+.14*lane
        shift=t if scene==0 else (.76*t+.51*np.sin(t)) if scene==1 else .52*t
        u=r if not second else p
        if turn:
            u=abs(r-2)*1.55
        stitch=u+rag+(.34*half-.65*a["peel"])*np.sign(p)
        phase=stitch*(.74+.22*scene)-shift
        roll=phase-np.rint(phase)
        wide=(.146+.055*bass+.047*blast)*f.knob["Scraps"]
        paper=cut(roll,wide)
        red=cut(roll+wide*.67,.054+.055*bass)
        dab(rgb,i,c["print"],paper*(.71+.22*go))
        dab(rgb,i,c["paper"],red*(.68+.28*blast))
        if age<2.4:
            tear=r-.43-age*2.25 if not second else abs(r-2)-1.56*age
            rim=cut(tear+rag,.32)
            gap=cut(tear+rag+.45,.26)
            rgb[i]*=(1-.97*gap)[:,None]
            dab(rgb,i,c["paper"],rim*.94)
            dab(rgb,i,c["print"],a["face"]*max(0.,1-age/1.75))
        # Snare flicks up a corner of every second scrap in unison.
        flutter=cut(roll-wide,.11)*(lane>-.24)*max(0.,1.-j*1.8)
        dab(rgb,i,c["paper"],flutter*.94)
    # The kick buckles the lower margin. A snare tears along the byline.
    dab(rgb,i,c["print"],cut(4-r-2.55*k,.45+.23*bass)*(.28+.67*go)*max(0.,1.14-k))
    dab(rgb,i,c["carbon"],cut(r-2.63*j,.47)*(.37+.67*go)*max(0.,1.22-j))
    if scraps:
        # Each drum hit parts the scraps again, exposing a hole through
        # both printed layers. Leave the new edge curling out of the black.
        shard = r if not second else abs(r-2)
        split = shard-.55-.56*half-.51*bass-.29*e.thump+.09*a["crease"]
        hole=cut(split,.16+.09*blast)
        rgb[i]*=(1-.96*hole)[:,None]
        dab(rgb,i,c["print"],cut(split-.29,.051)*(.64+.33*voice))
    rgb*=s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Every syllable replaces a line of block type. The two aligned
    # black holes stay punched out of the heading until the paper tears.
    if not scraps:
        rgb[i[abs(r-.43)<.13]]=0
    place=(.96+1.91*a["pitch"]) if scraps else (3.61-.91*a["pitch"])
    stamp=cut(r-place,.29+.21*voice)*((p>0)==bool(a["call"]%2))
    rgb[i]*=(1-.86*stamp)[:,None]
    dab(rgb,i,c["paper"],stamp*(.39+.78*voice)*s.hero_light)
    dab(rgb,i,c["print"],cut(r-place,.15+.17*voice)*(1-stamp)*voice*s.hero_light)
    rgb*=min(1.,.19+3*f.energy)
