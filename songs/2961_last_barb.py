"""Extraction. An ice-blue clamp at the sill pulls a luminous segmented
parasite out of a slit in the cube. Each bass growl hooks a barb and yanks
it back. In the break the jaws feel along the wound. The drop frees the
last barb and the body lashes over the roof. The next one splits in two."""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Extraction - Rido Remix", "artist": "Black Sun Empire, Rido", "bpm": 174.0, "seconds": 300}
SWATCHES = {"organ":"#00b059", "venom":"#a1ff00", "tip":"#eeffb5", "clamp":"#08b1ff", "ice":"#c7faff"}
KNOBS = {"stretch":Knob(1,.6,1.55), "barbs":Knob(1,.55,1.6)}
PADS = {"yank":Pad("fire","ice"), "split":Pad("toggle","venom")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).T
    face=np.flatnonzero(z>.72)
    # Sill to lintel via either post. The separate rods on the truss
    # carry the plates and the spine of the animal respectively.
    a,b=abs(x[face]),y[face]
    reach=np.where(a>=abs(b),2+b,2+np.sign(b)*(2-a))
    root=np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    joints=np.flatnonzero(cube.corners & (z>.72))
    return dict(joints=joints,glow=np.zeros((len(joints),3),"f"),score=Score(),hero=Hero("bass",52,246),tooth=Hero("lead",323,823),
                face=face,d=reach.astype("f"),side=x[face]>0,
                spine=(z[face]>.93)&~cube.diagonals[face], cross=cube.diagonals[face],
                ridge=(.09*np.sin(reach*6)+.17*(z[face]-.8)).astype("f"),
                root=root,back=z[root],above=y[root]>0,
                start=0, age=99., kick=8., crack=8., jerk=8., sting=8.,
                teeth=0, pull=0., twitch=0., turn=0., tension=0., split=False)


def add(rgb,i,tone,p):
    j=np.flatnonzero(p>.014)
    rgb[i[j]]+=tone*p[j,None]


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v["glow"].fill(0)
        v.update(hero=Hero("bass",52,246),tooth=Hero("lead",323,823),start=0,age=99.,
                 kick=8.,crack=8.,jerk=8.,sting=8.,teeth=0,pull=0.,twitch=0.,
                 turn=0.,tension=0.,split=False)
    h,lead=v["hero"],v["tooth"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    lead.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats,age=0.,split=s.drops>1,turn=0.,teeth=0)
        if f.track and f.track.phrase:
            v["split"]=sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                           for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))>=2
    else:
        v["age"]+=b
    if f.pad["yank"].pressed:
        v["age"]=v["turn"]=0.
    n=e.beats-v["start"]
    flip=n//8%2
    echo=n//16%2
    act=n//32%4
    age=v["age"]
    burst=min(1.,max(0.,(11-age)/3))
    drive=max(burst,s.drive)
    free=burst>.05 or (s.drops and drive>.48 and s.storm>.45)
    split=v["split"] != f.pad["split"].active
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["crack"]=0. if e.snap or s.drop else v["crack"]+b
    v["jerk"]+=b
    v["sting"]+=b
    if h.note:
        v["jerk"]=0.
        v["teeth"]+=1
    if lead.note:
        v["sting"]=0.
    v["tension"]+=(h.level-v["tension"])*(1-np.exp(-b/.18))
    yank=np.exp(-v["jerk"]/.40)
    low=v["tension"]
    k,sl=v["kick"],v["crack"]
    v["turn"]+=b*(.34+.74*drive+.37*low)
    t=v["turn"]
    v["twitch"]+=b*(.53+1.2*h.pitch+1.36*low)
    # One-way ratchet while attached. Each fourth tug loses some ground.
    want=.93+.095*(v["teeth"]%16)+.64*e.lift+.42*drive
    v["pull"]+=(want-v["pull"])*(1-np.exp(-b/.56))
    i,d,right=v["face"],v["d"],v["side"]
    same=right==bool(flip)
    if free:
        # It breaks away from below, recoils across the crown and
        # thrashes from one jamb to the other, folding at the corners.
        if age<3:
            head=2.02+3.99*(1-np.exp(-age/1.12))
        elif act==1:
            head=3.92+1.86*np.sin(t*.86)
        elif act==2:
            head=5.62-.93*np.cos(t*1.84)-.66*e.thump
        else:
            head=4.23+1.19*np.sin(.76*t)+.77*np.sin(t*1.51)
        if split:
            head=2.52+1.12*np.sin(t*1.12)+.46*np.sin(t*.45)
            way=d+.39*same*np.sin(t)*(1-burst)
        else:
            way=np.where(same,d,8-d)
        length=(3.89+1.03*low+.78*burst) if not split else (2.12+.61*low)
    else:
        head=v["pull"]+.12*np.sin(t)+.26*e.thump
        length=head+.24
        way=np.where(same | (split and s.since<64),d,8-d)
    head-=.38*yank*f.knob["stretch"]
    behind=head-way
    body=(behind>=0)&(behind<length)
    # A travelling muscle contraction squeezes the spacing between
    # neighbouring scales. Stout green plates, a thin luminous spine.
    ripple=np.sin(3.9*behind-2.1*v["twitch"])
    rings=behind*(2.44+.36*echo)/f.knob["stretch"]+.17*ripple+v["ridge"]
    barb=abs(rings-np.rint(rings))
    thick=.165+.05*low+.02*burst
    shine=.47+.28*drive+.24*burst
    add(rgb,i,c["organ"],body*(barb<thick)*shine)
    add(rgb,i,c["organ"],body*v["spine"]*(barb>=thick)*.095)
    add(rgb,i,c["venom"],body*(barb<thick)*shine*(.66+.28*ripple+.19*yank))
    add(rgb,i,c["tip"],body*(barb<.063)*v["spine"]*(.24+.33*drive))
    # Clamp approaches from the other side during the build. On a
    # snare its two teeth shear past each other. A second pair closes
    # on the tail when it gets loose.
    jaw=abs(behind+.22+.41*max(0.,1-sl*1.64))
    width=.145+.07*e.crack
    add(rgb,i,c["clamp"],(jaw<width)*(.6+.51*drive))
    add(rgb,i,c["ice"],(jaw<.054)*(.5+.25*e.crack))
    gap=abs(d-(.86+.97*drive+.45*e.lift+.38*np.sin(t*.72)))
    add(rgb,i,c["clamp"],(~same)*(gap<.21)*(.47+.48*drive)*(~body))
    add(rgb,i,c["ice"],(~same)*(gap<.059)*(.35+.64*e.crack)*(~body))
    # Kick opens the incision and drives blue fluid out on the depth
    # rails. Snare draws it back across the roof to the clamp.
    slit=abs(d-(.19+.61*e.thump))
    add(rgb,i,c["clamp"],(slit<.13+.10*low)*(.38+.40*drive))
    add(rgb,i,c["ice"],(slit<.067)*e.thump*.68)
    slash=abs(4-d-1.91*min(1.,sl))
    add(rgb,i,c["ice"],(slash<.22)*max(0.,1-sl)*(.26+.47*drive))
    j,z,top=v["root"],v["back"],v["above"]
    arc=np.where(top,1.92*sl,1.94*k)
    wave=abs(z-.78+arc)
    add(rgb,j,c["clamp"],(wave<.36)*(.34+.62*drive))
    add(rgb,j,c["ice"],(wave<.09)*(.18+.68*drive))
    add(rgb,j,c["organ"],(abs(z-.39*np.cos(v["twitch"]))<.28)*(~top)*(.20+.56*low))
    if burst:
        add(rgb,i,c["venom"],v["cross"]*burst*.65)
        add(rgb,j,c["venom"],(abs(z-.55*np.sin(t*2))<.33)*burst*.8)
    dim=.17+.83*np.clip(s.togo/8,0,1)
    rgb*=s.light*dim
    # The hook lights up at the attack, holding luminous jaws apart
    # while the growl sustains. The high lead ignites the next barb.
    hook=abs(behind)
    power=s.hero_light*(.51+.49*dim)
    rgb[i[hook<.23]]*=.19
    add(rgb,i,c["venom"],(hook<.19)*power*(.72+.34*low))
    add(rgb,i,c["tip"],(hook<.094)*power*(.39+.69*yank))
    tooth=abs(behind-.44-.73*lead.pitch)
    add(rgb,i,c["tip"],(tooth<.12)*body*power*max(lead.level,np.exp(-v["sting"]/.38)))
    # Moving plates cross many rods at once at the joints. Diffuse
    # those short glints without delaying the strokes on the beams.
    joints,glow=v["joints"],v["glow"]
    glow+=(np.minimum(rgb[joints],.78)-glow)*(1-np.exp(-b/.29))
    rgb[joints]=glow
    rgb*=min(.89,.18+3*f.energy)
