"""The banquet in dub. The king touches a grape, a cup, a vine. Each
stops dancing exactly where he tapped it and turns to gold. His other hand
copies the gesture three quarters of a beat late. Bass polishes the metal.
When he scratches his nose the spell climbs his own arm. Next both hands
meet overhead. On the last drop the echo takes the gold back off him."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"[03] Midnight Star - Midas Touch (Starskee Remix - Andy Van & Rob Pix Re-Dub)",
        "artist":"","bpm":128.0,"seconds":381}
SWATCHES = {"grape":"#de126e","cup":"#973bff","vine":"#14c399",
            "gold":"#ffbf05","shade":"#de6000","glint":"#fff4ad"}
KNOBS = {"echo":Knob(.75,.25,1.5),"reach":Knob(1.,.55,1.42)}
PADS = {"touch":Pad("fire","gold"),"undo":Pad("hold","vine")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The arms run from the table up to the crown. Each thumb has
    # a corresponding route in depth, one at each of the four joints.
    a,b = x/np.maximum(abs(x),abs(y)),y/np.maximum(abs(x),abs(y))
    lap = .5*np.where(-b>=abs(a),1+a,np.where(a>=abs(b),3+b,np.where(b>=abs(a),5-a,7-b)))
    side = (abs(z)<.79)
    edge = np.where(side,8+np.rint(lap).astype(int)%4,np.floor(lap).astype(int)%4+4*(z<0))
    pos = np.where(side,(1-z)/2,lap%1.).astype('f')
    # Keep the banquet calculations on the table and its four returns.
    take = np.flatnonzero((edge<4)|side)
    grain = cube.rng.random(cube.n).astype('f')
    route = ((lap[take]-.5)%4).astype('f')
    turn = np.minimum(route,4-route)*2
    edge = edge[take]
    return dict(score=Score(),bass=Hero("bass",55,245),voice=Hero("voice",290,930),
                take=take,table=np.zeros((len(take),3),'f'),routes=(route,turn),
                edge=edge,pos=pos[take],lap=lap[take].astype("f"),near=edge<4,side=side[take],
                diagonal=((x[take]+y[take])*.5).astype("f"),grain=grain[take],
                twist=(27*pos[take]+3*cube.diagonals[take]).astype("f"),
                kind=np.array([0,2,1,2,1,0,2,0,2,1,0,1])[edge],
                slots=np.arange(12,dtype='f'),**initial())


def initial():
    return dict(clock=0.,base=0,run=0,word=0,flip=1,kick=9.,note=9.,
                taps=[],hit=np.full(12,99.,'f'),pin=np.full(12,.5,'f'),
                pitch=.5,polish=9.,curl=0.,next=0)


def add(rgb,c,p):
    w = p.astype('f',copy=False)
    for ch in range(3):
        rgb[:,ch] += c[ch]*w


def render(f,output):
    st,c = f.state,f.colour
    rgb = st["table"]
    rgb.fill(0.)
    if f.discontinuity:
        st.update(**initial(),bass=Hero("bass",55,245),voice=Hero("voice",290,930))
    bass,v = st["bass"],st["voice"]
    s = st["score"].follow(f,bass)
    e,b = s.ear,f.dt/s.span
    v.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        run = s.drops
        if f.track and f.track.phrase:
            run = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                      for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0.))
        st.update(run=max(1,run),base=e.beats,next=0,taps=[])
        st["hit"][:] = 99.
    st["clock"] += b
    st["hit"] += b
    st["note"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["polish"] = 0. if bass.note or s.drop else st["polish"]+b
    if e.kick:
        st["flip"] *= -1
    if v.note or (v.on and abs(v.pitch-st["pitch"])>.16 and st["note"]>.29):
        st.update(note=0.,pitch=v.pitch,word=st["word"]+1)
    n = e.beats-st["base"]
    mirror,answer,act = n//8%2,n//16%2,n//32%4
    t,k = st["clock"],st["kick"]
    opening = max(0.,min(1.,(12-s.since)/4))
    go = max(opening,s.drive)
    low = min(1.,max(bass.level,e.rumble))
    glint = max(np.exp(-st["polish"]/.4),.68*low)
    word = max(np.exp(-st["note"]/.42),v.level)
    st["curl"] += b*(.28+.68*go+low)*(-1 if f.reverse else 1)*(not f.freeze)
    # The living table. A bunch of three grapes, the two lips of the
    # goblet and the serpentine vine each hop a different distance.
    slot = st["slots"]
    bounce = st["flip"]*.23*go*e.thump
    centres = .5+.155*np.sin(t*(.63+.1*act)+1.75*slot)+bounce*np.cos(slot*2.3)
    centres += .048*np.sin(2.6*st["curl"]+slot)
    delay = f.knob["echo"]
    if (e.snap and s.togo>5 and st["hit"].min()>.14) or f.pad["touch"].pressed:
        j = ((0,3,2,1) if not mirror else (2,1,0,3))[st["next"]%4]
        st["next"] += 1
        if (st["next"]%3==0 and go>.5) or f.pad["touch"].pressed:
            st["hit"][j] = 99.
        st["taps"].extend([(0.,j),(delay,(j+2)%4),(2*delay,8+j)])
    pending = []
    for left,j in st["taps"]:
        if left<=0:
            if st["hit"][j]>1.03+answer*.37:
                st["pin"][j] = centres[j]
            st["hit"][j] = 0.
        else:
            pending.append((left-b,j))
    st["taps"] = pending
    if f.pad["undo"].held:
        st["hit"][:] = 99.
    edge,u,near = st["edge"],st["pos"],st["near"]
    kind,side = st["kind"],st["side"]
    age = st["hit"][edge]
    life = 1.03+answer*.37
    frozen = age<life
    at = np.where(frozen,st["pin"][edge],centres[edge])
    dist = abs(u-at)
    size = (.18+.052*word+.046*low)*f.knob["reach"]
    light = np.where(near,.96,go*(.41+.12*(edge%2==mirror))).astype("f")
    live = light*(~frozen)*(.65+.34*go)
    grapes = (dist<size)&(np.cos((u-at)*34)>.02)
    cup = (dist<size)&(dist>.43*size)
    vine = (dist<size)&(np.cos(st["twist"]-3*st["curl"])>-.3)
    add(rgb,c["grape"],live*(kind==0)*grapes)
    add(rgb,c["cup"],live*(kind==1)*cup)
    add(rgb,c["vine"],live*(kind==2)*vine)
    # Gold sets outwards from the point of contact. The two ringing
    # fronts race each other to opposite ends. Bass sweeps a reflection.
    width = np.minimum(.215+.075*low,.06+age*.86)
    solid = frozen&(dist<width)&(age<life-.75*dist)
    ring = (abs(dist-age*1.55)<.087)&(age<.63)
    polish = abs(st["diagonal"]*st["flip"]+1.08-2.04*st["polish"])
    add(rgb,c["gold"],solid*light*(.59+.24*e.thump))
    add(rgb,c["glint"],(polish<.19)*solid*light*glint*.73)
    add(rgb,c["glint"],ring*light*.81)
    # Kick knocks the foot of each goblet. The glass rings on the hats.
    kick = abs(abs(u-.5)-min(.48,k*.64))
    add(rgb,c["shade"],(kick<.125)*((edge==0)|(edge==8+mirror))*go*max(0.,1-k))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = max(0.,1-abs(phase-.51)*5)*min(1.,e.air*2.5)
    add(rgb,c["glint"],(st["grain"]>.82)*(edge==2)*hat*.78)
    # Gold crawls up the arm, the delayed copy first following, then
    # meeting it at the crown, finally peeling the gold off in reverse.
    run = st["run"]
    active = opening or (run and go>.45 and s.storm>.56 and s.togo>8)
    if active:
        cycle = s.since%8
        lap = st["lap"]
        scene = (run-1+act)%3
        route = st["routes"][int(scene==1)]
        if mirror:
            route = 4-route
        head = cycle*1.74+.4
        gold = (route<head)&(route>head-8)
        echo = (4-route if scene==2 else route)-head+1.74*delay
        if scene==2 and cycle>2.4:
            gold &= (route<4-(cycle-2.4)*1.18)
        muscle = np.cos(9.42*lap-2.1*st["curl"]+.87*e.thump)
        band = gold & (muscle>-.32)
        rgb *= .36 if opening else .49
        add(rgb,c["gold"],band*near*(.71+.22*glint))
        add(rgb,c["glint"],(abs(route-head)<.17)*near)
        add(rgb,c["shade"],(abs(echo)<.24)*near)
        add(rgb,c["glint"],near*band*(polish<.27)*glint*.82)
        rivulet = abs(u-(.5+.34*np.sin(st["curl"]+slot))[edge])
        add(rgb,c["gold"],side*(rivulet<.16)*opening*.81)
        add(rgb,c["shade"],near*(muscle<-.64)*opening*.82)
    rgb *= s.light*min(1.,max(.11,s.togo/9))*(1-.18*word)
    # The singing fingertip is always out in front. Its reflection
    # stretches from the other end of the same edge on the syllable.
    target = (3,2,1,0)[st["word"]%4]
    tip = .2+.59*st["pitch"]+.09*np.sin(2.4*t)
    aim = abs(u-tip)
    show = (edge==target)&(aim<.115+.064*word)
    rgb[show] *= .08
    add(rgb,c["glint"],show*(.60+.4*word)*s.hero_light)
    add(rgb,c["gold"],(edge==(target+2)%4)*(abs(u+tip-1)<.135)*word*s.hero_light)
    np.minimum(rgb,1.,out=rgb)
    rgb *= min(.93,.22+f.energy*3.8)
    output[st["take"]] += rgb
