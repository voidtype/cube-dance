"""Crossed fingers. The two colours switch sides at every sung attack.
A kick clenches the fists and a snare makes the fingertips flick apart.
The chorus uncurls them into a pinky promise that hooks across the roof.
Next time they tear loose, turning the hands upside down in the process."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Trust In You", "artist": "The Offspring", "bpm": 170.46, "seconds": 189}
SWATCHES = {"lemon": "#ffdf00", "bruise": "#7813ff", "nail": "#fffdd0", "ink": "#4700af"}
KNOBS = {"twist": Knob(1, .4, 1.7), "reach": Knob(1, .6, 1.25)}
PADS = {"promise": Pad("fire","lemon"), "lie": Pad("toggle","bruise")}


def setup(cube):
    x,y,z = cube.xyz01.T
    front = cube.posts & (z>.5)
    across = cube.rails & (abs(x-.5)<abs(z-.5))
    # Two paths from the wrists up and around the top to the handshake.
    # For the broken promise, fold the very same hands down from above.
    hands = []
    for up in (y,1-y):
        i = np.flatnonzero(front | ((across | cube.corners) & (z>.5) & (up>.5)))
        d = np.where(front, up, 1.5-abs(x-.5))
        d[cube.corners] = 1.
        lane = np.where(front, abs(cube.xyz[:,0])>1.15,abs(cube.xyz[:,1])>1.15)
        hands.append((i,d[i],lane[i],np.sign(x[i]-.5),
                      np.flatnonzero(across & (up<.5)),np.flatnonzero(cube.corners & (up<.5))))
    return dict(score=Score(), hero=Hero("voice", 375, 910), hands=hands,
                side=np.flatnonzero(cube.rails & ~across), echo=np.flatnonzero(cube.posts & (z<.5)),
                x=x,y=y,z=z, cross=cube.diagonals, t=0., start=0, flip=1, sung=0.,
                pitch=.4, kick=8., snap=8., open=99., turn=0., reverse=False, bass=0.)


def add(rgb,i,tone,power):
    k = np.flatnonzero(power>.01)
    rgb[i[k]] += tone*power[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",375,910),t=0.,start=0,flip=1,sung=0.,kick=8.,snap=8.,
                 open=99., turn=0., reverse=False,bass=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["open"] += b
    if s.drop or f.pad["promise"].pressed:
        v.update(open=0.,start=e.beats,reverse=bool(s.drops and not s.drops%2 and not f.pad["promise"].pressed))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if h.note:
        v.update(sung=1.,pitch=h.pitch,flip=-v["flip"])
    v["sung"] *= np.exp(-b/.48)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.09))
    t,n,age = v["t"],e.beats-v["start"],v["open"]
    vow = np.clip((10-age)/2,0,1)
    go = max(vow,s.drive,.54*min(1.,f.energy*2.5))
    kick = max(0.,1-v["kick"]/.85)
    snap = max(0.,1-v["snap"]/.74)
    sing = max(v["sung"],h.level*.66)
    alternate = n//8%2
    split = n//16%2
    upside = v["reverse"] ^ bool(s.scene%3==2) ^ f.pad["lie"].active
    i,d,lane,side,base,knuckles = v["hands"][int(upside)]
    left,right = (c["bruise"],c["lemon"]) if upside else (c["lemon"],c["bruise"])

    # A thumb punches inwards on the kick. The three short knuckles
    # tucked underneath move in the opposite direction to the thumb.
    x = v["x"][base]-.5
    front = v["z"][base]>.5
    extent = .16+.23*kick+.09*v["bass"]
    r = .5-abs(x)
    finger = (r<extent)*((r*8+.34*kick)%1<.65)
    back = np.where(front,1.,.18*vow)
    add(rgb,base,left,finger*(x<0)*(.37+.6*kick)*go*back)
    add(rgb,base,right,finger*(x>=0)*(.43+.6*kick)*go*back)
    add(rgb,base,c["nail"],(abs(r-extent)<.049)*kick*back*go)
    j = knuckles
    add(rgb,j,c["bruise"],(v["z"][j]>.5)*(v["cross"][j] | (kick>.44))*(.33+.66*kick)*go)

    # Each syllable forces one finger past the other. The crossing
    # travels through the two rod pairs, leaving a black joint between.
    v["turn"] += (v["flip"]*.23-v["turn"])*(1-np.exp(-b/.14))
    curl = .52+.16*np.sin(t*.76)+.25*v["pitch"]+.22*go+.22*snap
    if alternate:
        curl += .14*side*np.sin(np.pi*t/2)
    if split:
        curl += .1*side*v["flip"]
    reach = np.clip(curl*f.knob["reach"],.45,1.42)
    if age<10:
        reach = reach*(1-vow)+vow*(1.51-.11*snap-.08*(side*v["flip"]<0)*sing)
    elif s.storm>.65:
        reach = np.maximum(reach,1.12+.3*np.cos(.78*t+side))
    gap = reach-d
    weave = d*(1.64+.42*split)*f.knob["twist"] + v["turn"]*side + .13*np.sin(t*1.57)
    cross = np.sin(np.pi*weave)
    if vow:
        cross = (1-vow)*cross+vow*np.sin(6*d+side*.65)
    over = lane ^ (cross>0) ^ (side<0)
    joint = abs(cross)>.34-.17*vow
    curled = (gap>0)*(d>.1)*(joint | (gap<.17))
    light = (.34+.30*go+.16*vow)*np.where(lane==(side==v["flip"]),1.,.46+.34*vow)
    add(rgb,i,left,curled*over*light)
    add(rgb,i,right,curled*(~over)*light)
    # On the snare the loose ends whip over both shoulders.
    j = v["side"]
    z = 1-v["z"][j]
    upper = (v["y"][j]>.5) ^ upside
    lag = 1.45*v["snap"]-z
    cut = np.clip((.22-abs(lag))*19,0,1)
    add(rgb,j,right,cut*upper*go)
    add(rgb,j,left,(abs(lag)<.087)*upper*go)
    # Bass tattoo on the wrists. It doubles and then turns inwards.
    beat = f.audio.beat
    low = v["bass"]
    ink = abs((z*(2+split)-t*.43)%1-.5)
    add(rgb,j,c["bruise"],(ink<.056+.115*low)*(~upper)*(.33+.62*low)*go)
    add(rgb,j,c["nail"],(ink<.046)*upper*min(1.,e.air*2)*max(0.,1-abs(beat-.5)*5))
    # Behind the hands a pair of purple shadows uncurl with the bass.
    j = v["echo"]
    u = 1-v["y"][j] if upside else v["y"][j]
    if alternate:
        u = np.where(v["x"][j]<.5,1-u,u)
    echo = (u<.18+.53*low+.26*vow)*((u*4+.23*t)%1<.28)
    add(rgb,j,c["ink"],echo*(.5+.44*vow)*go)
    rgb *= s.light*(.19+.81*np.clip(s.togo/8,0,1))
    # Nails are the vocal. One turns pale and the other goes dark.
    nail = (gap>-.015)*(gap<.095+.092*sing)
    call = (side==v["flip"])
    add(rgb,i,c["nail"],nail*(.17+call*sing*.81+.36*vow)*s.hero_light)
    if vow:
        add(rgb,i,c["lemon"],(d>1.29)*(~lane)*vow*.63*s.hero_light)
    rgb *= min(1.,.13+f.energy*3.5)
    # Tame the combined glare when a nail and a knuckle coincide.
    np.minimum(rgb, .78, out=rgb)
    rgb *= .87
