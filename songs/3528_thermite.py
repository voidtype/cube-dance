"""Set It Off. A sparkler keeps missing the plum lip of a thermite pot.
The kick drives two steel rails together, but the gap keeps opening again.
At ignition a white jet hits the roof. Hot metal falls down the stand,
turns the corner and fills the gap. Each new pour tests a different joint,
then two pots fire together and the last weld runs right around the base."""
import numpy as np
from cube_dance.songkit import Hero, Score, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title":"Set It Off - Butch Remix", "artist":"Butch, Amir", "bpm":127.0, "seconds":519}
SWATCHES = {"steel":"#8d82cb","clay":"#a01663","melt":"#ff4704","slag":"#ffad16","arc":"#ffefd2"}
KNOBS = {"gap":Knob(1,.3,1.8),"spatter":Knob(1,.15,2)}
PADS = {"ignite":Pad("fire","arc"),"twin":Pad("toggle","melt")}


def setup(cube):
    g=Place(cube)
    x,y,z=(cube.xyz/1.3).T
    floor=np.flatnonzero((cube.rails|cube.corners)&(y<0))
    crown=np.flatnonzero((cube.rails|cube.corners)&(y>0))
    posts=np.flatnonzero(cube.posts)
    along=np.where(abs(x)<abs(z),x,z)
    face=np.where(z>.73,1.,np.where(z<-.73,.038,.245)).astype("f")
    return dict(score=Score(),spark=Hero("lead",288,560),low=Hero("bass",40,210),
                floor=floor,top=crown,post=posts,y=y[posts],leg=abs(x[posts])>.91,
                across=along,face=face,side=np.sign(x),front=z>.72,
                lane=g.lane.astype("f"),grain=g.grain,corner=cube.corners,
                start=0,age=999.,strike=99.,kick=99.,snap=99.,pitch=.3,bass=.0,
                work=0,hand=-1,hit=0,slot=-1,peg=0,shift=0.)


def line(d,w):
    return np.clip((w-abs(d))*38+.5,0,1)


def add(rgb,i,c,a):
    for k in range(3):
        rgb[i,k]+=c[k]*a


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(spark=Hero("lead",288,560),low=Hero("bass",40,210),start=0,age=999.,
                 strike=99.,kick=99.,snap=99.,bass=0.,work=0,hand=-1,hit=0,slot=-1,peg=0,shift=0.)
    h=v["spark"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    bass=v["low"].hear(f.audio,e,f.dt,s.span)
    v["age"]+=b
    if s.drop:
        v.update(work=s.drops,start=e.beats,peg=0,shift=0.)
        if f.track and f.track.phrase:
            v["work"]=sum(p.kind=="chorus" and (not i or f.track.phrases[i-1].kind!="chorus")
                          for i,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed)
    n=e.beats-v["start"]
    batch=v["work"]
    step=n//8%4
    act=(n//32+max(0,batch-1))%4
    on=s.storm>.64 and batch>0
    if s.drop or f.pad["ignite"].pressed or (on and e.beat and n%32==0 and v["age"]>26):
        v.update(age=0.,hand=1 if (batch+n//32)%2==0 else -1)
    age=v["age"]
    fire=min(1.,max(0.,(11-age)/3))
    go=max(s.drive,fire)
    pair=f.pad["twin"].active or (batch>=3 and fire) or (on and act==2 and step>0)
    hand=v["hand"] if fire else (-1 if (n//16+batch)%2 else 1)
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    v["strike"]+=b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.155 and v["strike"]>.27):
        v.update(strike=0.,pitch=h.pitch,hit=v["hit"]+1)
    v["bass"]+=(bass.level-v["bass"])*(1-np.exp(-b/.12))
    low=float(v["bass"])
    # Index the stand on the low notes between kicks. The same steps move
    # the sheared rail through the jig after the first joint is sound.
    phase=f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else v["kick"]%1
    slot=int(phase*4)
    if bass.note or (slot!=v["slot"] and slot in (1,3) and low>.55):
        v["peg"]=(v["peg"]+1)%6
    v["slot"]=slot
    v["shift"]+=(abs(v["peg"]-3)/3-v["shift"])*(1-np.exp(-b/.11))
    rise=min(1.,max(0.,1-s.togo/12))
    power=s.light*(1-.78*rise)*min(1.,.18+3.6*f.energy)
    knock=max(0.,1-v["kick"]*1.42)
    crack=max(0.,1-v["snap"]*1.24)
    note=float(max(h.level*.62,np.exp(-v["strike"]/.36)))
    # The hammer drives the rails. A moving hot seam takes over in the
    # chorus, first centre, then offset, two joints, finally a running bead.
    i=v["floor"]
    x=v["across"][i]
    q=x*hand
    joint=(0.,.38*hand,.0,.24)[act] if on else 0.
    if on and act==3 and age>10:
        joint=.96*v["shift"]-.48
    dist=abs(x-joint)
    if on and act==2:
        dist=abs(abs(x)-.42)
    solid=on and age>3.6
    gap=0. if solid else (.075+.16*(1-knock))*f.knob["gap"]
    depth=v["face"][i]*(1+.6*fire*(~v['front'][i]))
    rail=depth*power*(dist>gap)*np.where(v["corner"][i], .22,1.)
    # As the pool cools the displaced steel comes back into view.
    liquid=line(dist,.13+.22*low)*max(0.,min(1.,age-3.,(14-age)/6)) if on else 0.
    rail*=1-.91*liquid
    add(rgb,i,c["steel"],rail*(.37+.24*go+.2*knock))
    hammer=line(dist-.72*(1-knock)-gap,.15)*(.18+.82*knock)
    add(rgb,i,c["arc"],hammer*rail*go)
    if on or fire:
        # The stream rounds the foot, meets its reflection and sets.
        front=1.06-max(0.,age-2.25)*.75
        bank=abs(q) if pair else q
        puddle=(bank>max(front,0.))*(bank<front+1.16)
        heat=fire*puddle+1.18*liquid
        if act==3 and age>4:
            heat=np.maximum(heat,line(abs(x)-v["shift"],.21))
        add(rgb,i,c["melt"],heat*depth*power)
        add(rgb,i,c["slag"],line(bank-front,.15)*depth*power*(age>2.25))
    # Stand, crucible and vent. Bright metal falls only after the bottom
    # has melted through. The idle pot answers the snare in a lower key.
    i,y=v["post"],v["y"]
    side=v["side"][i]
    near=v["front"][i]
    lane=v["lane"][i]
    choose=(side==hand)|bool(pair)
    weight=np.where(near,1.,.065*go)*power
    height=.02+.26*float(v["shift"])-.19*low+.21*rise
    center=np.where(choose,height,-height+.34*crack)
    lip=center+.17
    pot=line(y-center,.17+.085*low+.045*go)
    feet=(y<center-.22)&(v["leg"] | (abs(y+.55)<.055))
    add(rgb,i,c["clay"],pot*weight*np.where(choose,.97,.19*go))
    add(rgb,i,c["steel"],feet*weight*np.where(choose,.37,.09*go))
    add(rgb,i,c["melt"],line(y-lip,.069+.055*low)*weight*(.3+.85*low))
    # Cold sparks advance towards the powder on every note. A high note
    # holds the tip higher. Each strike spits isolated grains on other rods.
    approach=.16+.34*v["pitch"]
    tip=lip+approach*(1-rise)*(1-.8*note)
    spark=line(y-tip,.072+.072*note)*choose
    fleck=v["grain"][i]
    spray=(abs(y-tip-.55*v["strike"]-.21*lane)<.25)*(fleck>.89-.18*note*f.knob["spatter"])
    add(rgb,i,c["slag"],spray*weight*note)
    add(rgb,i,c["arc"],spark*near*s.hero_light*(.34+.84*note))
    if fire:
        jet=(y>center-.13)&(y<.46+age*2.55)
        pour=(y<center)&(y>center-1.38*max(0.,age-1.45))
        core=choose*weight*fire
        add(rgb,i,c["arc"],jet*core*max(0.,1-age/4.7))
        add(rgb,i,c["melt"],pour*core*(.70+.29*low))
        add(rgb,i,c["slag"],line(y-center+((age+lane*.15)%1)*1.4,.16)*pour*core)
    # Spatter falls in staggered arcs. Alternate bars let it fall right
    # through the unused side, kicked up again by a hammer blow.
    fall=v["snap"]+.38*lane
    path=.94+.57*fall-1.67*fall**2
    grit=(fleck<.39*f.knob["spatter"])*line(y-path,.155+.1*fire)
    add(rgb,i,c["slag"],grit*weight*(.28+.71*go)*np.where(choose,.47,1.))
    # The snare fractures the crust along the roof. The hats pick out
    # a comb of gold chips in the spaces between the two fracture fronts.
    i=v["top"]
    z=v["across"][i]*hand
    d=abs(z) if step%2 or pair else z
    roof=v["face"][i]*power
    sweep=1-min(1.,v["snap"]*1.45)*(1 if step%2 or pair else 2)
    edge=line(d-sweep,.18+.095*go)
    add(rgb,i,c["clay"],edge*roof*(.11+.95*crack))
    wave=4*z+.42*(n%2)
    hat=max(0.,1-abs(phase-.5)*5)*min(1.,3*e.air)
    add(rgb,i,c["slag"],line(wave-np.rint(wave),.155)*roof*hat)
    if fire:
        spur=(d>1-2.1*age)&(d>.36+.27*np.sin(age*2.1))
        add(rgb,i,c["melt"],spur*roof*fire*.82)
        add(rgb,i,c["slag"],spur*(v["grain"][i]<.34*f.knob["spatter"])*roof*fire)
    if on and age>6:
        # Knock the scale off, one patch at a time.
        patch=(v["hit"]*3%7-3)*.21
        add(rgb,i,c["arc"],line(z-patch,.15)*note*roof)
