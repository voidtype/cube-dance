"""I Love My Life. Every syllable WINS a life. Twin pink pips vault up
purple steps, collecting above the crew in a row of spare lives. A clap
banks the full row. The chorus tips the whole machine upside down and
the lives pour out in bouncing showers with a gold bonus in each one.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API=1
SONG={"title":"I Love My Life","artist":"Justice Crew","bpm":128.0,"seconds":216}
SWATCHES={"grape":"#6610ff","life":"#ff0069","bonus":"#ffcd00","shine":"#fff4cf"}
KNOBS={"bounce":Knob(1,.55,1.45),"tokens":Knob(1,.68,1.35)}
PADS={"one up":Pad("fire","bonus"),"cash out":Pad("fire","life")}


def setup(cube):
    x,y,z=(cube.xyz/1.3).astype(np.float32).T
    # Two paths running from the coin return to the score at the top.
    lanes=[]
    for sign in (-1,1):
        i=np.flatnonzero((z>.8)&(x*sign>=0))
        u,v=abs(x[i]),y[i]
        d=np.where(v>u,3.72-u,np.where(-v>u,u,1.86+v))
        lanes.append((i,d))
    side=np.flatnonzero((abs(x)>.8)&(z<=.80)&(abs(y)>.8))
    post=np.flatnonzero((z<0)&cube.posts)
    return dict(lanes=lanes,side=side,z=z[side],high=y[side]>0,post=post,y=y[post],x=x[post],
                h=Hero("voice",378,793),score=Score(),scoreboard=np.zeros(8),bank=0,
                tokens=[],payout=99.,punch=9.,clap=9.,voice=9.,pitch=.5,t=0.,run=0.,
                turn=0,drum=0,base=0,low=0.,prize=9.,ready=False)


def paint(rgb,i,c,m):
    j=np.flatnonzero(m>.012)
    rgb[i[j]]+=c*m[j,None]


def render(f,rgb):
    a,c=f.state,f.colour
    if f.discontinuity:
        a.update(h=Hero("voice",378,793),bank=0,tokens=[],payout=99.,punch=9.,clap=9.,
                 voice=9.,turn=0,prize=9.,ready=False,base=0)
        a["scoreboard"][:]=0
    h=a["h"]
    s=a["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    for key in ("t","voice","prize","payout","punch","clap"):
        a[key]+=b
    # The band comes back hard on the recurring second verse. These
    # rounds pay double and have two banks moving towards one another.
    track=f.track
    bonus=bool(track and track.phrase and track.phrase.name=="Verse 2")
    rising=bool(track and track.next_phrase and track.next_phrase.name=="Verse 2")
    left=track.next_phrase_in if rising else None
    windup=min(1.,max(.34,left/s.span/6)) if left is not None else 1.
    if s.drop or f.pad["cash out"].pressed:
        a.update(payout=0.,base=e.beats,bank=0,ready=False,prize=0.)
        a["scoreboard"][:]=1
    pay=a["payout"]
    rain=max(0.,min(1.,(16-pay)/4))
    go=max(s.drive,rain,.85 if bonus else 0.)
    n=e.beats-a["base"]
    swap=n//8%2
    pair=n//16%2
    act=n//32%4
    if e.kick or s.drop:
        a["punch"]=0.
        a["drum"]=1-a["drum"]
    if e.snap:
        a["clap"]=0.
        if a["ready"]:
            a["prize"]=0.
            a["scoreboard"][:]=.12
            a.update(bank=0,ready=False)
    a["low"]+=(e.rumble-a["low"])*(1-np.exp(-b/.11))
    bass=a["low"]
    a["run"]+=b*(.11+.25*bass+.15*go)
    if h.note or f.pad["one up"].pressed or (h.on and abs(a["pitch"]-h.pitch)>.22 and a["voice"]>.33):
        a.update(turn=1-a["turn"],voice=0.,pitch=h.pitch)
        # Lock the target and speed at takeoff. High notes skip a step.
        player=a["turn"]^swap
        slot=(a["bank"]//2)%4
        both=pair and go>.55 or rain or bonus or f.pad["one up"].pressed
        for lane in ([0,1] if both else [player]):
            a["tokens"].append([lane,0.,.47+.29*h.pitch+.16*go,slot,False])
        a["bank"]+=1
        if a["bank"]>=8:
            a["ready"]=True
    a["scoreboard"]*=np.exp(-b/10)
    a["tokens"]=a["tokens"][-8:]
    for token in a["tokens"]:
        token[1]+=b*token[2]*f.knob["bounce"]
        if token[1]>.94 and not token[4]:
            a["scoreboard"][token[0]*4+token[3]]=1.
            token[4]=True
    a["tokens"]=[q for q in a["tokens"] if q[1]<1.08]
    k,snap,t=a["punch"],a["clap"],a["t"]
    # The sides of the cabinet. Coin slots on offbeat hats, purple
    # escalators on the bass, gold tickets punched out by the snare.
    i,z,top=a["side"],a["z"],a["high"]
    hat=min(1.,e.air*3)*max(0.,1-4*abs(f.audio.beat-.5))
    phase=(1.55*z+a["run"]*(1-2*swap))%1
    paint(rgb,i,c["grape"],(phase<.29+.33*bass)*(~top)*(.27+.66*go))
    paint(rgb,i,c["life"],(phase<.28)*top*(.22+.72*hat+.36*rain))
    paint(rgb,i,c["bonus"],top*(abs(z-.83+2.2*snap)<.25)*(.24+.62*go))
    i,x,y=a["post"],a["x"],a["y"]
    stairs=(y*2.23+.4*np.sign(x)+a["run"])%1
    paint(rgb,i,c["grape"],(stairs<.19+.24*bass)*(.20+.47*go))
    if rain:
        paint(rgb,i,c["bonus"],((y*1.5+pay*1.4)%1<.25)*rain)
    for lane,(i,d) in enumerate(a["lanes"]):
        # Pulsing steps rise on each side, one staircase sometimes
        # descending. Each kick depresses the button at its foot.
        rev=lane==swap and act in (1,3)
        q=(d*(2.24 if act<2 else 2.93)+a["run"]*(1 if rev else -1))%1
        step=(q<.25+.32*bass)*(d>.69)*(d<2.89)
        paint(rgb,i,c["grape"],step*(.46+.53*go))
        btn=.46+.24*np.sin(t*.91+lane*3.14)
        piston=abs(d-btn+.26*e.thump)
        paint(rgb,i,c["life"],(piston<.22+.19*e.thump)*(.52+.48*go))
        if lane==a["drum"] or pair:
            strike=abs(d-.39-2.72*k)
            paint(rgb,i,c["bonus"],(strike<.34)*(.35+.69*go))
        # Spare lives above the players, filled from the centre out.
        roof=3.72-d
        cell=np.clip((roof/.231).astype(int),0,3)
        level=a["scoreboard"][cell+4*lane]
        pip=(roof<.924)&(roof>.0)&((roof/.231)%1>.23)
        paint(rgb,i,c["life"],pip*(.13+.87*level))
        paint(rgb,i,c["bonus"],pip*(level>.95)*.81)
        sweep=abs(roof-1.91*snap)
        paint(rgb,i,c["shine"],(sweep<.24)*max(0.,1.13-snap)*(.35+.62*go))
        if bonus:
            centre=1.84+.55*np.cos(.7854*t+lane*np.pi)
            gap=abs(d-centre)
            paint(rgb,i,c["bonus"],(gap<.42)*(gap>.12)*(.7+.3*e.thump))
            paint(rgb,i,c["life"],(gap<.12)*.77)
        if a["prize"]<1.7:
            ring=abs(roof-2.42*a["prize"])
            paint(rgb,i,c["bonus"],(ring<.38)*.95)
        # Payout. The later volleys bounce off the floor, with the
        # hang time shortening on each rebound.
        if rain:
            bounce=(pay+.22*lane)%2
            pos=3.72*(1-bounce)**2
            fall=(d+.19*lane+1.64*pay)%1.17
            paint(rgb,i,c["life"],(fall<.68)*rain)
            paint(rgb,i,c["bonus"],(fall<.22)*rain)
            paint(rgb,i,c["shine"],(abs(d-pos)<.31)*rain)
    rgb*=windup*s.light*(.17+.83*min(1.,max(0.,s.togo/8)))
    for lane,p,speed,slot,_ in a["tokens"]:
        i,d=a["lanes"][lane]
        dest=3.61-.231*slot
        hop=min(1.,p)
        at=.28+(dest-.28)*(hop+.12*np.sin(2*np.pi*hop))
        if rain or (bonus and lane==swap):
            at=3.72-at
        off=(d-at)/f.knob["tokens"]
        face=(abs(off)<.26)&(abs(off-.08)>.031)
        rgb[i[abs(off)<.33]]*=.11
        paint(rgb,i,c["life"],face*s.hero_light)
        paint(rgb,i,c["shine"],face*(off>.09)*s.hero_light)
    rgb*=min(1.,.17+3.4*f.energy)
