"""Over And Out. One moss radio and one orange radio share a channel. The
narrow lead keys a new word on one front post, clicks off and gets an answer.
A strip of grey static eats holes in the words as the range stretches.
At the drop both transmit. Their carriers collide and make bright stationary
nodes, then the nodes split apart. The second clash turns the words inside out.
Only one operator calls in the outro, leaving the receiver hissing.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Over And Out", "artist": "Logistics", "bpm": 174.0, "seconds": 379}
SWATCHES = {"moss": "#64e50a", "amber": "#ff4a00", "hiss": "#99a3ac",
            "tone": "#fff6c3", "standby": "#27621d"}
KNOBS = {"range": Knob(1.,0.,2.), "aerial": Knob(1.,.5,1.45)}
PADS = {"talk": Pad("hold","amber"), "jam": Pad("fire","moss")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    posts = np.flatnonzero(cube.posts & (z>0))
    floor = np.flatnonzero((y<0)&~cube.posts & (z>-.53))
    air = np.flatnonzero((y>0)&~cube.posts & (z>-.62))
    # Each handset has eight segments and a separate pilot at each end.
    u = np.clip(.5+.6*y[posts],0,.999)
    slot = (u*8).astype(int)
    return dict(hero=Hero("lead",390,675), score=Score(),x=x,y=y,z=z,
                posts=posts,slot=slot,led=(u*8-slot)<.82,
                air=air,floor=floor,rail=np.where(abs(x)<abs(z),x,z),
                grain=cube.rng.random(cube.n).astype('f'),diag=cube.diagonals,
                rear=np.flatnonzero(cube.posts & (z<0)),front=(z>.74),
                t=0.,key=-1,last=9.,pitch=.5,k=9.,cl=9.,low=0.,age=9.,
                turn=0,click=9.,howl=99.,start=0,clash=0,words=0,phase=0.,memory=np.zeros(8,'f'))


def paint(rgb,i,colour,signal):
    j = np.flatnonzero(signal>.012)
    rgb[i[j]] += signal[j,None]*colour


def render(f,rgb):
    v,c=f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",390,675),t=0.,last=9.,k=9.,cl=9.,low=0.,age=9.,
                 turn=0,click=9.,howl=99.,start=0,clash=0,words=0,phase=0.)
        v["memory"].fill(0)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for name in ("t","age","last","click","howl"):
        v[name]+=b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    v["k"]=0. if e.kick else v["k"]+b
    v["cl"]=0. if e.snap else v["cl"]+b
    if s.drop or f.pad["jam"].pressed:
        v.update(howl=0.,start=e.beats,k=0.,cl=0.,click=0.)
        v["clash"]=s.drops
        if s.drop and f.track and f.track.phrase:
            seq=f.track.phrases
            v["clash"]=sum(p.kind=="chorus" and (j==0 or seq[j-1].kind!="chorus")
                           for j,p in enumerate(seq) if p.time<=(f.track.elapsed or 0))
    t,a,k,cl,low=v["t"],v["howl"],v["k"],v["cl"],v["low"]
    n=e.beats-v["start"]
    part=(n//32+v["clash"])%4
    swap=n//8%2
    folded=n//16%2
    full=min(1.,max(0.,(12-a)/4))
    go=max(full,s.drive)
    jam=a<10 or (s.storm>.72 and (n%16>=12 or part==3 and swap))
    phrase=f.track.phrase if f.track else None
    intro=bool(phrase and phrase.kind=="intro")
    if intro:
        go*=.18
    out=bool(phrase and phrase.kind=="outro")
    alive=min(1.,.48+3.2*f.energy)
    # End a transmission on the gap between words, or after four beats.
    # Detect jumps between sustained pitches too, including the high answer.
    note=h.note or (h.on and abs(h.pitch-v["pitch"])>.21 and v["age"]>.28)
    if (v["last"]>1.1 and note and v["age"]>.61) or v["last"]>4 or f.pad["talk"].pressed:
        v.update(key=-v["key"],click=0.,last=0.,turn=v["turn"]+1)
    if note:
        v.update(age=0.,pitch=h.pitch,words=v["words"]+1)
        v["memory"][int(7*h.pitch+.5)%8]=1.
    key=-1 if out else 1 if f.pad["talk"].held else v["key"]
    accent=max(np.exp(-v["age"]/.4),h.level*.82)
    v["memory"]*=np.exp(-b/2.1)
    v["phase"]+=b*(.19+.34*go+.17*e.air)
    # A split battery meter. Kicks drive the two terminals into the
    # centre gap and the bass drains the remaining cells from one end.
    i=v["floor"]
    u=v["rail"][i]
    d=abs(u)
    if folded:
        d=1-d
    cell=(u*4.5)%1
    charge=(d<.23+.63*low)&(cell<.65)
    kick=(abs(d-1+min(1.3,k*1.76))<.26)*max(0.,1-k)
    near=np.where(v["front"][i],1.,.49).astype('f')
    for side,hue in ((-1,"moss"),(1,"amber")):
        half=(u*side>0)*near
        paint(rgb,i,c[hue],half*(charge*(.34+.39*go)+kick*go))
    if intro:
        rgb[i]*=.15
    # Snare squelch across the aerial, with grey holes between packets.
    i=v["air"]
    u=v["rail"][i]
    d=.5*(1+u*key)
    if swap:
        d=1-d
    q=abs(d-1.36*cl)
    level=np.where(v["front"][i],1.,.39).astype('f')
    hiss=(v["grain"][i]+.061*int(t*4))%1
    static=(hiss<.075+.16*e.air+.07*out)*(.35+.44*e.air)
    paint(rgb,i,c["hiss"],level*(static+(q<.19)*max(0.,1-cl)*go*.75))
    click=(v["click"]<.44)&(d<.23)&v["front"][i]
    paint(rgb,i,c["tone"],click*max(0.,1-v["click"]*2))
    # Interference fronts start at both microphones. At the collision
    # only their common crests are white. Later calls leave one broken trace.
    fwd=abs(u*1.65-v["phase"]-np.rint(u*1.65-v["phase"]))<.145
    rev=abs(u*1.65+v["phase"]-np.rint(u*1.65+v["phase"]))<.145
    tx=(fwd if key<0 else rev)
    paint(rgb,i,c["moss" if key<0 else "amber"],tx*level*(.43+.46*go)*(.64+.36*accent))
    if jam:
        paint(rgb,i,c["amber" if key<0 else "moss"],(rev if key<0 else fwd)*level)
        paint(rgb,i,c["tone"],fwd*rev*level)
    if intro:
        rgb[i]*=.48
    if s.storm>.56:
        i=v["rear"]
        trace=abs(v["y"][i]*1.26-.8*low+.3*np.sin(t))
        paint(rgb,i,c["standby"],(trace<.19+.16*full)*.87)
    build=min(1.,.17+.104*max(0.,s.togo))
    rgb *= build*s.light*(.76+.22*go)
    # Half duplex. A pitched word sets the white cursor on one segmented
    # bar. A delayed image of the last eight pitches sits in the earpiece.
    i=v["posts"]
    slot=v["slot"]
    who=v["x"][i]*key>0
    both=jam and not out
    if (part==2 or v["clash"]==2) and both:
        slot=np.where(who,slot,7-slot)
    elif part==3 and folded:
        slot=7-slot
    cursor=int(np.clip(round(6*v["pitch"])+1,1,7))
    height=min(8,max(2,int((2+2*low+4*accent)*f.knob["aerial"])))
    if intro:
        height=min(height,3)
    span=slot<height
    if both and v["clash"]>=3:
        # A feedback whistle travelling from the middle to both ends.
        distance=abs(slot-3.5)
        centre=1.5-1.5*np.cos(np.pi*a/2)
        span=abs(distance-centre)<1.26
        cursor=round(3.5+centre)
        slot=np.where(who,slot,7-slot)

    if part==1 and swap and not intro:
        span=abs(slot-cursor)<max(2,height//2)
    dead=(slot+v["words"]+v["turn"]*2)%7
    loss=min(3,int((.4+.6*np.sin(t*.17)+.9*e.lift)*f.knob["range"]*1.8))
    bars=v["led"] & span & ((dead>=loss)|both)
    active=who|both
    glow=(.51+.37*accent+.16*full)*bars*active
    listen=v["memory"][slot]*v["led"]*(~active)*.48
    light=s.hero_light*alive*(.57+.43*build)
    for side,hue in ((-1,"moss"),(1,"amber")):
        mask=v["x"][i]*side>0
        paint(rgb,i,c[hue],mask*(glow+listen)*light)
    paint(rgb,i,c["tone"],(slot==cursor)*active*accent*light)
    paint(rgb,i,c["hiss"],(~active)*(slot==0)*light*.35)
    # A live transmit lamp, and a striped receive lamp waiting at the foot.
    i=np.flatnonzero(f.cube.corners & v["front"])
    lamp=((v["x"][i]*key>0)|both)
    gate=np.where(v["y"][i]>0,lamp,~lamp|both)
    if intro:
        gate &= lamp
    gate=gate & (v["diag"][i] | (a<8) | (v["click"]<.34))
    paint(rgb,i,c["moss"],gate*(v["x"][i]<0)*light*.82)
    paint(rgb,i,c["amber"],gate*(v["x"][i]>0)*light*.82)
