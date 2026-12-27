"""A diver inches out along the high bridge, a white helmet at the end of
a red elastic. Each sung note pulls another blue binding off the reel.
A long dive towards a black river in the build. The drop is the catch:
one red cord stretches tight and slings the diver right under the bridge.
The kick pays out rope, the snare whips its reflection back through it.
Next time two divers pass on the way up, then bounce against each other."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Score, Hero

API = 1
SONG = {"title": "Unbreakable", "artist": "Fourward", "bpm": 174.0, "seconds": 182}
SWATCHES = {"rope": "#ff1138", "wrap": "#00dfff", "river": "#0051cc", "helm": "#dfffff"}
KNOBS = {"stretch": Knob(1,.62,1.35), "bounce": Knob(1,.5,1.6)}
PADS = {"jump": Pad("fire","rope"), "tandem": Pad("hold","wrap")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Distance from the middle of the bridge, down either side to the water.
    side = np.abs(x)>np.abs(y)
    u = np.where(side,2-y,np.where(y>0,abs(x),4-abs(x)))
    edge = (abs(z)>.76) & (cube.posts | cube.corners | (abs(x)<.79))
    front = np.flatnonzero(edge & (z>0))
    back = np.flatnonzero(edge & (z<0))
    water = np.flatnonzero(cube.rails & (y<0))
    deck = np.flatnonzero(cube.rails & (y>0))
    return dict(score=Score(), hero=Hero("voice",360,1060), front=front, back=back,
                u=u, left=x<0, diag=cube.diagonals, outside=(abs(x)+abs(y)>1.91),
                river=np.where(abs(x[water])<abs(z[water]),abs(x[water]),2-z[water]),
                water=water, deck=deck, rail=np.where(abs(x[deck])<abs(z[deck]),x[deck],
                np.sign(x[deck])*(2-z[deck])), time=0., note=9., strike=9., snap=9.,
                pull=0., stretch=0., tick=0, kick=0, jump=99., cycle=0., base=0,
                act=0, low=0., level=.48, lean=-1, twist=0., position=.45)


def colour(rgb, i, c, mask):
    j = np.flatnonzero(mask>.01)
    if j.size:
        rgb[i[j]] += mask[j,None]*c


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",360,1060), time=0., note=9., strike=9., snap=9.,
                 pull=0., stretch=0., tick=0, kick=0, jump=99., cycle=0., base=0,
                 act=0, low=0., level=.48, lean=-1, twist=0., position=.45)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["time"] += b
    v["note"] += b
    v["jump"] += b
    v["strike"] += b
    v["snap"] += b
    if s.drop:
        v["act"] = s.drops
        if f.track and f.track.phrase:
            v["act"] = sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                           for k,p in enumerate(f.track.phrases) if p.time <= f.track.elapsed+.1)
    if s.drop or f.pad["jump"].pressed:
        v.update(jump=0., cycle=0., base=e.beats, kick=0, lean=1, pull=0., stretch=0.)
    if h.note or (h.on and abs(h.pitch-v["level"])>.17 and v["note"]>.32):
        v.update(note=0., level=h.pitch, tick=v["tick"]+1)
        v["twist"] += .47
    if e.kick or v["jump"]==0:
        v.update(strike=0., kick=v["kick"]+1, pull=1.)
    if e.snap:
        v.update(snap=0., lean=-v["lean"])
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    v["stretch"] += (v["pull"]-v["stretch"])*(1-np.exp(-b/.10))
    v["pull"] *= np.exp(-b/.57)
    t, a, low = v["time"],v["jump"],v["low"]
    block = (e.beats-v["base"])//8
    slam = max(0., min(1.,(10-a)/2))
    go = max(s.drive,slam)
    live = (a<10 or (s.drops and s.calm<5)) and s.togo>9
    two = (v["act"]>=2 and live) or f.pad["tandem"].held
    build = np.clip(1-s.togo/12,0,1)
    voice = max(h.level,np.exp(-v["note"]/.54))
    tight = v["stretch"]
    v["cycle"] += b*f.knob["bounce"]/(4 if block%4==2 else 8)
    turn = 2*np.pi*v["cycle"]
    # A long, fast first recoil, then shorter rebounds. The second diver
    # starts at the bridge while the first is still skimming the water.
    if live:
        point = 1.61+1.52*np.cos(turn)*(.58+.42*np.exp(-a/8))+.56*tight
        other = 1.62+(.88 if block%4==3 else -1.10)*np.cos(turn)+.28*low
        if block%4==1:
            point = 1.06+1.72*tight+.34*low
        if s.scene%3==1:
            other = 2.84-1.31*tight
        lead = (block//2)%2
    else:
        # Each call edges the helmet farther out before the plunge.
        point = .43+(v["tick"]%5)*.16+.38*h.pitch+.79*tight*go
        point = point*(1-build)+3.12*build**2+1.03*build*(1-build)
        other = .82+.33*np.sin(.66*t)+.72*low
        lead = (v["tick"]//5)%2
    point = min(3.33,max(.24,point*f.knob["stretch"]))
    v["position"] += (point-v["position"])*(1-np.exp(-b/.17))
    if a<.12:
        v["position"] = 3.21
    point = v["position"]
    other = min(3.35,max(.28,other*f.knob["stretch"]))
    # River. Kick crumples the reflection from the centre towards the sides.
    i,r = v["water"],v["river"]
    wave = r-2.43*v["strike"]
    chop = np.sin(11*r-.91*t+3*low)
    colour(rgb,i,c["river"],(chop>.37)*(.34+.53*low)*(r<1.08+.71*go))
    colour(rgb,i,c["wrap"],(abs(wave)<.24+.2*low)*(.37+.37*go))
    # A snap throws spray all the way up from both sides, one side ahead.
    i = v["front"]
    u, left = v["u"][i],v["left"][i]
    up = 3.26-u+.34*(left==(v["lean"]>0))-v["snap"]*2.18
    spray = (abs(up)<.27+.17*go) & (u>.75)
    colour(rgb,i,c["wrap"],spray*(.32+.42*go)*(~v["diag"][i]))
    colour(rgb,i,c["helm"],(abs(up)<.067)*spray*.41)
    # Suspension bridge planks bank towards the active jumper on the bass.
    i,d = v["deck"],v["rail"]
    plank = np.abs(np.sin(7.4*d+v["twist"]+1.2*low))>.76
    colour(rgb,i,c["rope"],plank*(abs(d)<.52+.89*low+.7*slam)*(.52+.38*go))
    colour(rgb,i,c["wrap"],(abs(d+v["lean"]*(.4+1.97*min(v["snap"],2)))<.22)*go)
    # Back pair carry a broken, inverted reflection of the moving cord.
    i = v["back"]
    dist = 4-v["u"][i]
    glint = (np.sin(13*dist+3*t+2.6*low)>.49) & ~v["diag"][i] & (v["left"][i]==lead)
    colour(rgb,i,c["river"],glint*(dist<point)*(.33+.45*go))
    colour(rgb,i,c["wrap"],(abs(dist-point)<.12)*go*.48*slam)

    # The rope passes over the bridge once a phrase. Around the anchor
    # the turns sit close together. Farther out they separate under load.
    i = v["front"]
    dark = .24+.76*min(1.,max(0.,s.togo/8))
    helmets = []
    for j, end in enumerate((point,other)):
        main = j==0 or two
        if not main:
            end = .48+.95*low+.55*tight+.13*np.sin(t)
        side = (left==(lead^j))
        # Across the top when the slack whips over to the other side.
        cross = two and (block%4==1 or a<3)
        if cross:
            side = np.where(u<.74,~side,side)
        cord = side & (u<=end) & (u>.065)
        length = u/max(.22,end)
        turns = length*(4 if main else 6)+.12*np.sin(2*t)+v["twist"]
        wraps = np.abs(turns-np.rint(turns))
        core = v["outside"][i] | (wraps<.31+.12*low) | (slam>.1)
        if not main:
            cord &= ((wraps<.148) & ~v["diag"][i]) | ((u<.72) & v["outside"][i])
        elif not slam:
            cord &= (~v["diag"][i] | (wraps<.11))
        load = (.53+.29*go+.22*slam) if main else (.33+.44*go)
        hot,cold = (c["rope"],c["wrap"]) if j==0 else (c["wrap"],c["rope"])
        colour(rgb,i,hot,cord*core*(wraps>.103)*load)
        colour(rgb,i,cold,cord*(wraps<=.103)*load)
        if main:
            helmets.append((side,abs(u-end),hot))
        else:
            colour(rgb,i,cold,side*(abs(u-end)<.19)*(.44+.54*go))
    # Shock at the catch. The wave leaps from the river past the
    # harness and splits over the crown of the bridge.
    if a<4:
        catch = abs(u-(3.12-a*.91))
        colour(rgb,i,c["rope"],(catch<.56)*.88)
        colour(rgb,i,c["helm"],(catch<.13)*.52)
    rgb *= s.light*dark
    # A sharply separated white head, red harness and black space below it.
    for side,gap,hot in helmets:
        face = side & (gap<.136+.086*voice)
        rgb[i[face]] = c["helm"]*((.57+.28*voice)*s.hero_light)
        ring = side & (gap>=.136+.086*voice) & (gap<.25+.1*voice)
        rgb[i[ring]] = hot*s.hero_light*.81
    rgb *= min(1.,.12+3.5*f.energy)
