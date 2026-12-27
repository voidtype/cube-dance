"""Not Far To Go. A primrose jersey rocks on a dashed road, pursued by a growing
slate peloton. Piano notes pass in pairs of roadside stones. In the lull a red
pennant rises at the far end. The arch rushes overhead, the leader climbs out of
the saddle and the pack is left behind. Next summit there's a chequered tape
and the yellow streak sprints over the crown of the hill in the other direction."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Not Far To Go", "artist": "Technimatic", "bpm": 175.0, "seconds": 385}
SWATCHES = {"jersey":"#ffdc17", "sun":"#fff8ab", "road":"#93a4be", "bunch":"#406ace",
            "stone":"#c2eeff", "flag":"#ff0920"}
KNOBS = {"cadence":Knob(1,.5,1.7), "chase":Knob(1,.4,1.6)}
PADS = {"attack":Pad("fire","jersey"), "photo":Pad("hold","stone")}


def setup(cube):
    x,y,z = (cube.xyz / 1.3).astype(np.float32).T
    r = np.maximum(np.abs(x),np.abs(y))
    # Distance along the race, from the middle of the front sill, in edge lengths
    u = np.where(abs(x)>abs(y),np.sign(x)*(1+.5*y/r),
                 np.where(y<0,.5*x/r,np.sign(x)*2-.5*x/r))
    side = (abs(z)<.76)
    front = (z>=.76)
    back = (z<=-.76)
    track = np.where(side,(1+z)*.5,np.where(front,1.5-.5*abs(x),-.5+.5*abs(x)))
    return dict(track=track,face=np.flatnonzero(front),score=Score(), hero=Hero("stab",400,1050), u=u, front=front, back=back,
                side=side, roof=y>0, y=y, x=x, z=z, diagonal=cube.diagonals,
                outside=(abs(x)+abs(y)+abs(z)-np.minimum(abs(x),abs(y))>1.84),
                road=(y<-.77), tick=0., travel=0., surge=0., attack=99., kick=9.,
                snap=9., flip=1, stones=[], leg=0, bunch=.12, rider=0., start=0, lap=0)


def band(d,w):
    return np.clip((w-abs(d))*42+.5,0,1)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(stones=[], tick=0., travel=0., surge=0., attack=99., kick=9., snap=9.,
                 leg=0, bunch=.12, rider=0., start=0, lap=0, hero=Hero("stab",400,1050))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, lap=s.drops, attack=0., bunch=.18, leg=0)
        if f.track and f.track.phrase:
            v["lap"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or f.track.phrases[i-1].kind!="chorus")
                                       for i,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)))
    elif f.pad["attack"].pressed:
        v["attack"]=0.
    else:
        v["attack"]+=b
    n = e.beats-v["start"]
    later = v["lap"]>=2
    rush = min(1.,max(0.,(11-s.since)/3))
    go = max(s.drive,rush)
    race = s.drops and s.calm<5 and s.togo>24
    act = (s.scene+later)%4
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["snap"]=0. if e.snap else v["snap"]+b
    if e.snap:
        v["flip"]*=-1
    if e.kick:
        v["surge"]+=.32
    pull = v["surge"]*(1-np.exp(-b/.19))
    v["surge"]-=pull
    v["travel"]+=f.knob["cadence"]*(b*(.15+.37*go+.28*e.rumble+.33*rush)+pull)
    v["tick"]+=b
    t,d = v["tick"],v["travel"]
    u,x,y,z = v["u"],v["x"],v["y"],v["z"]
    front,back,side = v["front"],v["back"],v["side"]
    def add(key,light):
        power=light.astype(np.float32,copy=False)
        for j in range(3):
            rgb[:,j]+=power*c[key][j]

    # Road paint runs towards us and divides under the wheels on the kick.
    floor = v["road"]
    track = v["track"]
    lanes = track*(3 if n//16%2 else 2)-d
    dash = band(lanes-np.rint(lanes),.089+.038*e.rumble)
    add("road",floor*dash*(.17+.36*go+.17*e.thump)*np.where(back,.38,1))
    k=v["kick"]
    if k<1.1:
        tread=band(track-(1.52-1.66*k),.15+.055*go)
        add("bunch",floor*tread*(.38+.61*go)*(1-.48*k))
    # The pack rises into view on the far frame, then falls away in the sprint.
    v["bunch"]+=b*(.012 if not race else -.05)
    v["bunch"]=max(.17,min(.9,v["bunch"]))
    far = v["bunch"]*f.knob["chase"]
    wheel = u*(5 if act in (0,2) else 4)+.27*d*np.sign(u)+.13*np.sin(2*t+x)
    bunch = back*(abs(u)<far+.25*e.rumble)*band(wheel-np.rint(wheel),.15)
    add("bunch",bunch*(.28+.36*go))
    # The bass banks the two verges up the posts. The snare whips a red
    # spectator ribbon back from one shoulder, then both shoulders.
    verge = abs(u)-.50
    hilly = .14+.09*np.sin(t*.71+np.sign(u)*1.5)
    bank = hilly+(.18+.29*go)*e.rumble
    if act==2 and race:
        verge = 1-verge
    add("bunch",front*(verge>-.08)*(verge<bank)*(.38+.52*e.rumble)*(.36+.64*go))
    snap=v["snap"]
    if snap<1.15:
        shoulder = (x*v["flip"]>0)|(n//8%2==1)
        gap = np.where(side,.5*(1-z),abs(u)-1.50)
        ribbon = band(gap-.98*snap+.22,.19)*(y>.55)*shoulder*~back
        add("flag",ribbon*(.35+.65*min(1.,s.opened/28))*(.3+.7*go)*min(1.,(1.15-snap)*3))
    # Approaching the flamme rouge. Seen from the crowd the uprights grow
    # together and the point of the flag is a single outer rail.
    if s.togo<32:
        height=(32-s.togo)/10
        add("road",back*(abs(u)>.42)*(abs(u)<.42+height)*.32)
        add("flag",back*(abs(u)>1.68)*(abs(u)<1.68+height)*.8)
    if s.since<11 or f.pad["photo"].held:
        a = s.since if not f.pad["photo"].held else 3.
        sweep = side*band((1+z)*.5-a*.64,.32)
        add("flag",sweep*(.5+.5*v["roof"]))
        open_arch = front*(abs(u)>.72+.24*min(3.,a*.54))
        fly = band(abs(u)-1.49+.58*a,.23)*front
        add("flag",fly)
        checks = ((np.floor(u*10).astype(int)%2)==v["outside"])
        if later or f.pad["photo"].held:
            add("stone",open_arch*checks*.92)
            add("flag",open_arch*~checks*.76)
        else:
            add("flag",open_arch*(.64+.23*e.thump))
            add("stone",open_arch*v["diagonal"]*.72)
        add("bunch",side*v["roof"]*band(abs(z)-.62+.2*np.sin(a*3),.36)*.92)
    elif race:
        wind = np.where(side,(1-z)*.5,2-abs(u))
        flutter = wind*(2+act%2)+d*.42
        add("flag",v["roof"]*(y>.74)*~back*band(flutter-np.rint(flutter),.16+.08*e.air)
            *(.47+.42*e.air)*go)
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))*(1-.18*h.level)

    # Piano milestones. Store each strike's height and let it slip past the rider.
    if h.note:
        v["stones"]=v["stones"][-3:]+[[0.,.92+.55*h.pitch]]
    face=v["face"]
    road_u=abs(u[face])
    for stone in v["stones"]:
        stone[0]+=b
        age,pos=stone
        delta=road_u-(pos-(.27+.35*go)*age)
        lit=np.flatnonzero(abs(delta)<.157)
        rgb[face[lit]]+=np.where((abs(delta[lit])<.097)[:,None],c["stone"],c["flag"]*.51)*np.exp(-age/.89)*s.hero_light
    v["stones"]=[q for q in v["stones"] if q[0]<1.47]
    # A standing effort is one continuous excursion from road to summit and back.
    a=v["attack"]
    if a<8:
        pos=(1 if not later else -1)*.5*a
    else:
        if e.kick:
            v["leg"]+=1
        rock = (.18+.17*e.rumble)*(-1 if v["leg"]%2 else 1)
        goal=rock+.09*np.sin(1.6*t)
        if race:
            slope=(.71,1.21,1.68,.94)[act]
            goal=(1 if n//8%2 else -1)*(slope+.29*np.sin(.78*t)+.17*e.thump)
        v["rider"]+=(goal-v["rider"])*(1-np.exp(-b/(.51 if race else .31)))
        pos=v["rider"]
    gap=abs(u-pos)
    gap=np.minimum(gap,4-gap)
    size=(.13+.055*e.thump+.06*rush)*f.size
    jersey=front*band(gap,size)
    rgb *= (1-.95*front*band(gap,size+.087))[:,None]
    add("jersey",jersey*1.13*s.hero_light)
    add("sun",front*band(gap,.035+.02*h.level)*s.hero_light)
    rgb *= min(1.,.21+3.5*f.energy)
