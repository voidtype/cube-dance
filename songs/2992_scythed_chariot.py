"""Warrior Queen's scythed chariot. Hot enamel, three points of gold:
every syllable punches a different jewel out of the crown. Lime knives
on the side wheels skim the grass, kicking up pink grit on the snare.
At the drop the chariot skids broadside. One huge hooked wheel faces the
crowd and the crown rides its rim. On the second turn the knives split
and cut back against each other, leaving black between the two blades."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Ride Pon It - Edit", "artist": "Deekline/Specimen A/Warrior Queen",
        "bpm": 174.0, "seconds": 133}
SWATCHES = {"blade": "#91ff00", "edge": "#efffa4", "enamel": "#ff007a", "gold": "#ffb319"}
KNOBS = {"axle": Knob(1.,.45,1.65), "jewels": Knob(1.,.55,1.5)}
PADS = {"skid": Pad("fire","blade"), "salute": Pad("hold","gold")}
TAU = 2*np.pi


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    def wheel(mask, u, v, depth):
        i = np.flatnonzero(mask)
        angle = np.arctan2(v[i],u[i])
        hook = .89*(np.hypot(v[i],u[i])-.87) + .67*(1-abs(depth[i]))
        return i,angle,hook, cube.diagonals[i],cube.corners[i]
    # Each blade has a heel on the inside strip and a tip curling
    # back on the outside. The ring can tip onto either side wheel.
    front = wheel((z>.76) & (cube.posts|cube.corners|(abs(x)<.82)),x,y,z)
    sides = wheel((abs(x)>.76) & (cube.posts|cube.corners|(abs(z)<.82)),z,y,x)
    i = np.flatnonzero(cube.rails & (y<0))
    ground = np.where(abs(x[i])<abs(z[i]),x[i],np.sign(x[i])*(2-z[i]))
    lane = np.flatnonzero(cube.posts)
    return dict(front=front, sides=sides, depth=z, right=x>0, ground=ground, floor=i,
                lane=lane, y=y[lane], high=abs(y[front[0]])>.94,
                score=Score(), hero=Hero("voice",280,1060), time=0., kick=9., clap=9.,
                low=0., blade=0., tug=0., speed=0., base=0, act=0, skid=99.,
                bang=0, voice=0, lean=0., row=np.zeros(3), shift=0., roll=0.)


def add(rgb,i,col,amount):
    j = np.flatnonzero(amount>.012)
    if len(j):
        rgb[i[j]] += col*amount[j,None]


def blades(rgb,wheel,c,theta,count,direction,scale,heavy,cut):
    i,angle,bend,diag,corner = wheel
    pitch = TAU/count
    u = (direction*(theta-angle)-bend+.12)%pitch
    # Long hooked bevel, black slot and a short tooth at the heel.
    length = pitch*(.17+.10*heavy)
    mask = (u<length) & (~corner | diag | (u<.12))
    lip = np.clip((.095-abs(u-.12))*19,0,1)
    heel = (u>length+.12) & (u<length+.203) & ~corner
    add(rgb,i,c["blade"],(mask*(1-.61*u/length)+.54*heel)*scale)
    add(rgb,i,c["edge"],lip*scale*.55)
    if cut:
        back = (direction*(theta-angle)+bend-.08)%pitch
        add(rgb,i,c["enamel"],(back>pitch*.61)*(back<pitch*.77)*scale*.83)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",280,1060), time=0., kick=9., clap=9.,
                 low=0., blade=0., tug=0., speed=0., base=0, act=0, skid=99.,
                 bang=0, voice=0, lean=0., shift=0., roll=0.)
        v["row"][:] = 0
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["kick"] += b
    v["clap"] += b
    v["skid"] += b
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not q or f.track.phrases[q-1].kind!="chorus")
                           for q,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1)
    if s.drop or f.pad["skid"].pressed:
        v.update(skid=0., blade=.15, tug=0., base=e.beats, bang=0, lean=0.)
        v["row"][:] = 1.
    if e.kick or v["skid"]==0:
        v.update(kick=0., tug=v["tug"]+.62, bang=v["bang"]+1)
    if e.snap:
        v["clap"] = 0.
        v["shift"] = -1. if v["shift"]>0 else 1.
    t,k,a = v["time"],v["kick"],v["skid"]
    block = (e.beats-v["base"])//8
    two = v["act"]>=2
    wide = max(0.,min(1.,(11-a)/3))
    go = max(s.drive,wide)
    across = a<10 or (s.drops and s.calm<6 and s.togo>10)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.16))
    low = v["low"]
    # A wheel bites on the kick and coasts on the bass. Brake it
    # before the turn, then reverse the leading wheel every four bars.
    direction = -1 if (block//2+int(two))%2 else 1
    rate = (.13+.38*go+.24*low+.13*wide)*(1-.76*e.lift)
    v["speed"] += (direction*rate-v["speed"])*(1-np.exp(-b/.42))
    pull = v["tug"]*(1-np.exp(-b/.18))
    v["tug"] -= pull
    v["blade"] += (b*v["speed"]+direction*pull)*f.knob["axle"]
    theta = v["blade"]
    hit = np.exp(-k/.49)
    # The first phrase is a pair of blades. In the rolling bass section
    # a third pops out, followed by a second set cutting backwards.
    i = v["sides"][0]
    if not across or block%4 in (1,3) or wide:
        scale = np.where(v["depth"][i]>0,.78,.33)*(.41+.55*go)
        if across:
            scale *= np.where(v["depth"][i]>.72,.06,.68)
        blades(rgb,v["sides"],c,theta,2,direction,scale,low,False)
    if across:
        count = (2,3,2,4)[s.scene%4] if not two else (3,2,4,2)[s.scene%4]
        blades(rgb,v["front"],c,theta,count,direction,.85+.25*wide,low,two or block%4==2)
        if (two and block%2==0) or wide:
            blades(rgb,v["front"],c,-theta*.72+1.4,2,-direction,.45+.17*wide,hit,False)

    # Ground running towards us in short clumps. The kick leaves a
    # pair of deep tyre prints, the snare tears a pink arc up one post.
    i,g = v["floor"],v["ground"]
    v["roll"] += b*(.37+.82*low)+.27*pull
    grass = np.sin(6.4*(abs(g)+v["roll"]))>.65
    add(rgb,i,c["blade"],grass*(abs(g)<1.05+.92*go)*(.35+.36*low))
    track = abs(abs(g)-.3-1.52*k)
    add(rgb,i,c["enamel"],(track<.25+.19*low)*(.62+.41*go))
    add(rgb,i,c["gold"],(track<.075)*.75*go)
    i,y = v["lane"],v["y"]
    d = y+1-2.56*v["clap"]+.43*(v["right"][i]==(v["shift"]>0))
    force = np.where(v["depth"][i]>0,.50+.47*go,.16*go+.22*wide)
    add(rgb,i,c["enamel"],(abs(d)<.36)*force)
    add(rgb,i,c["gold"],(abs(d+.12)<.091)*force*.75)
    if wide:
        skid = abs(y-np.sin(1.7*a)*.6)
        add(rgb,i,c["enamel"],(skid<.46)*wide*.9)
    if across:
        # The cutting edge clears a crescent of black road immediately
        # ahead of it, even when two blades pass on opposite wheels.
        i,angle,bend,_,_ = v["front"]
        gap = (direction*(angle-theta)+bend)%(TAU/count)
        rgb[i[(gap>.13) & (gap<.13+.18*TAU/count)]] *= .04
    rgb *= s.light*(.18+.82*min(1.,max(0.,s.togo/8)))

    # Three enamel points with the centre one taller. A syllable flicks
    # a gold jewel out along its point, holds it, then lets it sink back.
    v["row"] *= np.exp(-b/.76)
    if h.note:
        v["voice"] += 1
        v["row"][(1,0,2,1,2,0)[v["voice"]%6]] = 1.
        v["lean"] = .33*(h.pitch-.5)
    if f.pad["salute"].held:
        v["row"][:] = 1.
    target = v["lean"]+.17*np.sin(t*.59)
    if across:
        target += (.67 if block%2 else 1.1)*np.sin(theta*.67)
        if two:
            target += np.pi*min(1.,a/2)
    v["row"][1] = max(v["row"][1],.63*h.level)
    i,angle,_,diag,corner = v["front"]
    pos = (angle-np.pi/2-target+np.pi)%TAU-np.pi
    idx = np.clip(np.rint(pos/.47).astype(int)+1,0,2)
    pulse = v["row"][idx]
    gap = abs(pos-(idx-1)*.47)
    thick = (.109+.038*(idx==1)+.053*pulse)*f.knob["jewels"]
    jewel = gap<thick
    body = (abs(pos)<.69) & v["high"] & ~diag & (gap<thick+.03)
    rgb[i[abs(pos)<.755]] *= .04
    add(rgb,i,c["enamel"],(body | jewel)*(.57+.27*go)*s.hero_light)
    inset = (gap<thick*.62) & jewel
    rgb[i[inset]] = c["gold"]*((.52+.51*pulse[inset]+.21*(idx[inset]==1))*s.hero_light)[:,None]
    add(rgb,i,c["edge"],(gap<.056)*pulse*.34*s.hero_light)
    rgb *= min(1.,.21+3.4*f.energy)
