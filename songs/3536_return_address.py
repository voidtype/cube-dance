"""A club transmission of Sent to the Stars. Two little callers send the same
number in opposite directions. A kick stamps a pair of feet, a snare flings
the top row into space. The strings flip the coloured pixels into their gaps.
First reply runs in from all four aerials. Second time the callers bounce
towards each other. On the last reply their hands click together overhead
and a double helix of alternating pixels winds up the posts."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Call Me Maybe - Almighty Club Mix","artist":"Carly Rae Jepsen","bpm":128.0,"seconds":420}
SWATCHES = {"send":"#922bff","answer":"#00ffb4","star":"#e5fff6","orbit":"#4614df"}
KNOBS = {"pixel":Knob(.73,.38,.98),"bounce":Knob(1,.2,1.7)}
PADS = {"reply":Pad("fire","answer"),"duet":Pad("toggle","send")}
N = 8


def setup(cube):
    # One cell per corner and seven between. Only the side of a pixel along
    # its own strip has a gutter. The little displays share the corner cells.
    pixel = np.zeros(cube.n,np.int32)
    gap = np.zeros(cube.n,np.float32)
    for rear in (0,1):
        for j,(a,b) in enumerate(((1,3),(3,7),(7,5),(5,1))):
            i,u = cube.route(a-rear,b-rear)
            q = ~cube.corners[i]
            t = u[q]
            pos = 7*(t-t.min())/np.ptp(t)
            pixel[i[q]] = 32*rear+8*j+1+np.minimum(6,pos.astype(int))
            gap[i[q]] = abs(pos%1-.5)*2
            pixel[cube.corner[a-rear]] = 32*rear+8*j
            pixel[cube.corner[b-rear]] = 32*rear+(8*j+8)%32
    for j,a in enumerate((1,3,7,5)):
        i,u = cube.route(a,a-1)
        q = ~cube.corners[i]
        t = u[q]
        pos = 7*(t-t.min())/np.ptp(t)
        pixel[i[q]] = 64+7*j+np.minimum(6,pos.astype(int))
        gap[i[q]] = abs(pos%1-.5)*2
    return dict(score=Score(),hero=Hero("stab",330,1500),pixel=pixel,gap=gap,
                screen=np.zeros((92,3),np.float32), row=np.arange(9), leg=np.arange(7),
                index=np.arange(32), post=np.array([np.arange(9),24-np.arange(9)]),
                swing=0.,phase=0.,low=0.,stab=9.,heel=9.,clap=9.,flip=0,side=0,
                page=0,start=0,notes=0,reply=99.,memory=np.zeros((4,7),np.float32),slot=-1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",330,1500),heel=9.,clap=9.,stab=9.,reply=99.,phase=0.,
                 page=0,start=0,side=0,notes=0,slot=-1,low=0.)
        v["memory"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["phase"] += b
    if s.drop:
        v.update(page=s.drops,start=e.beats,phase=0.,flip=0)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["page"] = max(1,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                   for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
    if e.kick or s.drop:
        v["side"] ^= 1
        v["heel"] = 0.
    else:
        v["heel"] += b
    v["clap"] = 0. if e.snap else v["clap"]+b
    answer = s.drop or f.pad["reply"].pressed
    v["reply"] = 0. if answer else v["reply"]+b
    v["stab"] += b
    if h.note or answer:
        v["flip"] ^= 1
        v["notes"] += 1
        v["stab"] = 0.
    t = v["reply"]
    launch = min(1.,max(0.,9-t))
    go = max(s.drive,.55*e.drive,launch)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.12))
    v["swing"] += b*(.32+.8*v["low"])
    loud = max(launch,s.storm if v["page"] else 0.)
    n = e.beats-v["start"]
    part = n//8%4
    act = (max(1,v["page"])-1+s.scene)%3
    duet = f.pad["duet"].active or (loud>.58 and (act==1 or (act==2 and part in (0,3))))
    flip,side = v["flip"],v["side"]
    phase = v["phase"]
    row,index = v["row"],v["index"]
    screen = v["screen"]
    screen.fill(0)
    punch = np.exp(-v["stab"]/.40)
    hop = np.sin(np.pi*min(1.,v["heel"]*1.28))
    hit = np.exp(-v["heel"]/.4)
    clap = np.exp(-v["clap"]/.36)
    a,z = c["send"],c["answer"]
    if part>=2:
        a,z = z,a
    # Four shift registers keep the real rhythm of each quarter beat. A call
    # travels into the distance in the verses and out towards us in the reply.
    memory = v["memory"]
    beat = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else phase%1
    slot = int(beat*4)
    if slot!=v["slot"]:
        memory[:,1:] = memory[:,:-1].copy()
        memory[:,0] = (hit,clap,max(h.level,punch),v["low"] if slot%2 else e.air)
        v["slot"] = slot
    if answer:
        memory[:] = (.85,.08,.76,.18,.85,.08,.78)
    for j,channel in enumerate(memory):
        leg = v["leg"] if loud<.58 else 6-v["leg"]
        gate = (leg+j+flip)%2==0
        if part%2 and j in (0,3):
            gate = channel>.54
        beam = channel*(.22+.63*go)*gate
        if launch:
            incoming = (leg-int(t*6)-j*(act==1))%7
            beam = np.maximum(beam,(incoming<3)*launch*.86)
        screen[64+7*j:71+7*j] = (z if j in (1,2) else a)*beam[:,None]
    # The remote display is a small delayed echo of the last call.
    echo = ((index+v["notes"]//2)%8<1)&((index//8+side)%2==0)
    screen[32:64][echo] = c["orbit"]*(.36*go+.21*loud)
    if launch and not duet:
        screen[32:64][(index+flip)%4==0] = a*(.64*launch)

    # A black square between messages. Each new chord swaps which bits are
    # holes, preserving the caller's position while changing the address.
    power = .46+.29*go+.16*launch
    waiting = s.calm>4 and not launch and not duet
    for j,post in enumerate(v["post"]):
        mine,other = (a,z) if j==0 else (z,a)
        if duet:
            jump = int(round((1+f.knob["bounce"])*hop*(1 if j==side else .4)))
            y = row-jump
            body = (y>=0)&(y<=3)&(y!=1+flip)
            head = y==6
            screen[post[body]] = mine*power
            screen[post[head]] = other*(.75+.25*punch)
            screen[post[head]] += c["star"]*(.48+.47*punch)
            screen[post[y==3]] += other*(.52*clap)
            # The free hand lifts into a corner when the feet come down.
            if jump==0 and (act==2 or j==flip):
                screen[post[8]] = mine*(.6+.35*hit)
        else:
            level = int(3.8*v["low"]+2*go)
            code = (row+flip+j*(part%2))%2==0
            if act==2:
                code = ((row+int(v["swing"]*3)*(1-2*j)+2*flip)%5<2)
            if waiting:
                code = (row==1+int(phase*2+j*3)%6)
            if loud<.52:
                code &= (row<=level+2)
            screen[post[code]] = mine*power
            # Carrier pinned to the last stab, then pulled by the bass.
            pin = 1+(v["notes"]*(1+part%2)+j*3+level)%7
            screen[post[pin]] = other*(.46+.54*h.level)+c["star"]*punch*.66
            if launch:
                screen[post[~code & (abs(row-4)<2)]] = other*.55*launch
        # A white shoe taps in the listening gap. Both leap on the reply.
        if j==side or launch:
            foot = post[:1+int(hit*2.5)]
            screen[foot] = mine*(.5+.41*hit)+c["star"]*hit*.56

    # Claps reach along the top from both callers. On the last chorus
    # they keep their hands together for a bar and skip underneath.
    x = row[1:8]
    reach = min(4,1+int(min(1.,v["clap"]*2)*4))
    if duet and (act==2 or n%8>=4):
        reach = 4
    top = np.minimum(x,8-x)
    hands = (top<=reach)&((top+flip)%2==0)
    if duet:
        hands = top<=reach
    screen[8+x[hands]] = z*(.33+.37*go+.27*launch)
    screen[8+x[top==reach]] += c["star"]*(.26+.74*clap)
    if duet and reach==4:
        screen[9:12] = a*(.69+.22*hit)
        screen[13:16] = z*(.69+.22*hit)
        screen[12] = c["star"]*(.65+.33*max(punch,clap))
    if waiting:
        screen[9:16] *= .16
    if launch:
        screen[8+x[~hands]] = a*.71*launch
    # Each bass syllable pushes the bottom message across by whole pixels.
    foot = (x+int(phase*2)+int(3*v["low"])*(1-2*side))%7
    screen[24+x[foot<3]] = a*(.31+.54*v["low"])
    screen[24+x[foot==0]] += c["star"]*hit*.68
    hat = max(0.,1-abs(beat-.51)*5)*e.air
    screen[24+x[foot==5]] = z*(.3+.69*hat)
    if waiting:
        screen[25:32] *= .19
    screen[:32] *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))
    screen[32:] *= s.light*min(1.,max(0.,s.togo/8))
    # Hold one tapping foot through the last dark beat.
    screen[24] += z*(.24+.46*hit)*(1-loud)*s.hero_light
    rgb[:] = screen[v["pixel"]]
    rgb *= ((v["gap"]<f.knob["pixel"])*min(1.,.14+3*f.energy))[:,None]
