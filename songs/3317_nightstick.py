"""NYC Beat. A polished walnut stick rolls over a wrist under a sodium lamp.
The clap catches it flat. The riff flicks the tip up and the leather loop
snaps tight. Two heavy shoes walk a broken white line below. In the break
the cop waits on the corner. At the drop the stick hits a row of iron bars
and each one rings white in turn. Then two runs collide, then the whole
fence answers back from above."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"NYC Beat","artist":"Armand Van Helden","bpm":130.0,"seconds":388}
SWATCHES = {"lamp":"#ff8a04","wood":"#cb3e09","iron":"#667f9a","nickel":"#ccdeef","hit":"#fff5d8"}
KNOBS = {"wrist":Knob(1,.45,1.4), "rattle":Knob(1,.4,1.55)}
PADS = {"slap":Pad("fire","lamp"), "rail":Pad("hold","iron")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T
    p = np.flatnonzero(cube.posts & (z>0))
    j = np.flatnonzero(cube.corners & (z>0))
    r = np.flatnonzero(cube.rails & (z>-.99))
    along = np.where(z[r]>.99,x[r],np.sign(x[r])*(2.04-z[r]))
    tooth = np.rint(along*3).astype(int)
    return dict(hero=Hero("lead",320,1140),score=Score(),post=p,y=y[p],
                hand=np.sign(x[p]),lane=np.where(z[p]>1.19,1.,-1.).astype(np.float32),
                joint=j,lace=cube.diagonals[j],x=np.sign(x[j]),up=y[j]>0,
                rail=r,u=along,top=y[r]>0,near=z[r]>.99,out=abs(y[r])>1.19,
                tooth=tooth,cut=abs(along*3-tooth).astype(np.float32),
                age=9.,clap=9.,step=9.,kick=0,side=1,low=0.,flick=0.,pitch=.4,
                angle=0.,base=0,number=0,time=0.,tip=0.,speed=0.,clang=0.,
                ring=np.zeros((2,19),np.float32),previous=0.,walk=0.)


def add(buf,tone,light):
    for i in range(3):
        buf[:,i] += light*tone[i]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",320,1140),age=9.,clap=9.,step=9.,kick=0,side=1,
                 low=0.,flick=0.,angle=0.,base=0,number=0,time=0.,tip=0.,speed=0.,
                 clang=0.,previous=0.,walk=0.)
        v["ring"].fill(0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    if s.drop:
        no = s.drops
        if f.track and f.track.phrase and f.track.elapsed is not None:
            ph = f.track.phrases
            no = max(no,sum(p.kind=="chorus" and (i==0 or ph[i-1].kind!="chorus")
                            for i,p in enumerate(ph) if p.time<=f.track.elapsed+.2*s.span))
        v.update(number=no,base=e.beats,time=0.,tip=0.,previous=0.,clang=1.)
        v["ring"].fill(0.)
    n = e.beats-v["base"]
    scene = (n//32+v["number"])%4
    boom = min(1.,max(0.,(10-s.since)/2))
    go = max(boom,s.drive)
    v["time"] += b
    t = v["time"]
    v["age"] += b
    note = h.note or (h.on and v["age"]>.24 and abs(h.pitch-v["pitch"])>.14)
    if note:
        v.update(age=0.,pitch=h.pitch,flick=v["flick"]+.63+.97*h.pitch)
    if e.kick or s.drop:
        v.update(step=0.,kick=v["kick"]+1)
    else:
        v["step"] += b
    if e.snap or f.pad["slap"].pressed:
        v.update(clap=0.,angle=0.)
        if n//8%2 or v["kick"]%4<2:
            v["side"] *= -1
    else:
        v["clap"] += b
    k,r = v["step"],v["clap"]
    slap,thud = np.exp(-r/.39),np.exp(-k/.43)
    low = v["low"] = v["low"]+(min(1.,e.rumble)-v["low"])*(1-np.exp(-b/.12))
    voice = max(.75*h.level,np.exp(-v["age"]/.38))
    rail = max(boom,1. if f.pad["rail"].held else s.storm*go if s.drops else 0.)
    v["clang"] += (rail-v["clang"])*(1-np.exp(-b/.68))
    fence = v["clang"]
    # The shaft is foreshortened on the way past the viewer. The end
    # changes chords at the turn. On a clap the knuckles close on the grip.
    push = v["flick"]*(1-np.exp(-b/.18))
    v["flick"] -= push
    v["angle"] += (b*(1.38+go*2.17)+push)*(1-slap)*f.knob["wrist"]
    angle = v["angle"]
    hand = v["hand"]
    active = hand==v["side"]
    y = v["y"]
    wrist = .33*np.sin(t*.67)+(.33*v["pitch"]-.2)*hand
    shaft = (.77+.28*voice)*np.cos(angle)
    offset = (y-wrist)*hand
    point = abs(offset-shaft)
    wood = (abs(offset-shaft*.5)<abs(shaft)*.5+.07)
    leather = abs(abs(offset+.22*np.cos(angle))-.17)
    stick = np.zeros((len(y),3),np.float32)
    # Cast iron gateposts with a collar that rattles in sympathy on the bass.
    collar = abs(abs(y+.12*hand)-(.24+.55*low))
    add(stick,c["iron"],(collar<.115+.08*go)*(.34+.31*go))
    add(stick,c["lamp"],(collar<.052)*(.45+.5*low))
    blow = abs(abs(y)-min(1.45,r*2.38))
    add(stick,c["nickel"],(blow<.19)*max(0.,1-r)*(.32+.37*go))
    stick *= 1-.7*(active&wood)[:,None]
    add(stick,c["wood"],active*wood*(1.+.25*voice))
    glint = np.maximum(0.,v["lane"]*np.sin(angle))**3
    add(stick,c["lamp"],active*wood*(.14+.78*glint))
    add(stick,c["lamp"],active*(leather<.06)*.67)
    add(stick,c["hit"],active*(abs(offset)<.17)*slap)
    rgb[v["post"]] = stick
    # Shuttered street lamps exchange diagonals on the catch.
    lamp = (v["x"]==v["side"])==v["up"]
    line = v["lace"]
    j = v["joint"]
    rgb[j] = (lamp*(~line)*(.38+.48*low+.18*boom))[:,None]*c["lamp"]
    rgb[j] += ((~lamp)*line*(.42+.5*go))[:,None]*c["iron"]
    rgb[j] += ((v["up"]==bool(n//8%2))*line*(.83*slap+.47*boom))[:,None]*c["nickel"]
    # Boots hit heel then toe, alternating between two pools of street light.
    u,top,near = v["u"],v["top"],v["near"]
    strip = np.zeros((len(u),3),np.float32)
    side = 1-2*(v["kick"]%2)
    step = abs(u*side-(.26+min(.74,k*1.48)))
    sole = (step<.38)&(step>.063)&~top
    add(strip,c["lamp"],sole*(.29+.73*thud))
    v["walk"] += b*(.23+.82*low)*(1-2*(n//16%2))
    paint = np.cos(9.6*(u-v["walk"]))>.05
    add(strip,c["iron"],paint*(~top)*(.33+.68*low)*(1-.68*fence))
    add(strip,c["wood"],(~top)*(abs(abs(u)-.37-1.26*low)<.29)*(.54+.45*go))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1.
    hat = max(0.,1-abs(phase-.5)*5)*min(1.,e.air*3.5)
    add(strip,c["nickel"],top*(v["cut"]<.11)*hat*(.37+.49*go))
    light = abs(u-v["side"]*(.64+.38*np.sin(t*.82)))
    add(strip,c["lamp"],top*(light<.34+.27*low)*(.42+.42*slap)*(1-fence))
    # Count every bar crossed between frames, even in a double-time roll.
    # Later rolls answer from the opposite side or sound both rows in octaves.
    if fence>.02:
        v["ring"] *= np.exp(-b/(.38*f.knob["rattle"]))
        v["tip"] += (b*(2.12+1.48*go+1.5*boom)+push*.53)*(1.34 if scene==0 else 1.)
        # Linger at the front of the fence and race around the corners.
        phase = (v["tip"]+9)%36
        sweep = (9-abs(phase-18))/9
        now = 9*sweep*(.54+.46*sweep*sweep)
        lo,hi = sorted((round(v["previous"]),round(now)))
        row = (1 if v["number"]%2 else 0) ^ (n//8%2)
        v["ring"][row,lo+9:hi+10] = 1.
        twin = v["number"]==2 or n//16%2
        if twin:
            v["ring"][row,9-hi:10-lo] = 1.
        if v["number"]>=3 or scene==0:
            v["ring"][1-row,9-hi:10-lo] = .88
        v["previous"] = now
        clang = v["ring"][top.astype(int),v["tooth"]+9]
        bars = v["cut"]<.165+.065*low
        selected = (top==row)|(v["number"]>=3)|(scene==0)
        strip *= 1-.86*(fence*selected)[:,None]
        add(strip,c["iron"],selected*bars*(.49+.31*low)*fence)
        add(strip,c["lamp"],selected*(~bars)*v["out"]*(v["cut"]>.4)*fence*.32)
        add(strip,c["hit"],(v["cut"]<.13+.23*clang)*clang*fence)
        # The same ivory cap strikes each tooth. A short walnut handle follows.
        lead = u-now/3
        handle = (abs(lead+.22*(1 if phase<18 else -1))<.24)&(top==row)
        strip[handle] *= 1-.82*fence
        add(strip,c["wood"],handle*fence*1.2)
        add(strip,c["hit"],(abs(lead)<.115)*(top==row)*fence*1.26)
        add(strip,c["lamp"],(abs(lead)<.19)*(top==row)*fence*.63)
    rgb[v["rail"]] = strip*np.where(near,1.,.42+.31*fence)[:,None]
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))*(1+.24*boom)
    # The nickel cap jumps on each new pitch, even while the railing is ringing.
    cap = active*(point<.115+.13*voice)
    rgb[v["post"]] += (cap*(.55+.64*voice)*(1-.63*fence)*s.hero_light)[:,None]*c["hit"]
    rgb *= min(1.,.22+3*f.energy)
