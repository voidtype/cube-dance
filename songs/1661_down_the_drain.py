"""Lost & Found. A white thread tipped with bubblegum fishes for a brass key
through a street grate. The singer pays it out by the syllable, the kick rattles
the bars and the snare makes the loose end whip back. After several near misses
the gum catches. The key flies up, rings off four iron corners, then slips back
into the drain. Next catch both ends come up together, carrying a whole bunch.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Lost & Found (Ft. Rocky Nti)", "artist": "BCee", "bpm": 174.0, "seconds": 242}
SWATCHES = {"iron": "#027375", "patina": "#00d3b3", "gum": "#ff087d",
            "twine": "#fff3ed", "brass": "#ff8f04", "glint": "#fff090"}
KNOBS = {"slack": Knob(1.,.64,1.26), "teeth": Knob(1.,.5,1.55)}
PADS = {"haul": Pad("fire","brass"), "twin": Pad("hold","gum")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    floor = np.flatnonzero(~cube.posts & (y<0) & ((z>-.68) | (abs(x)<.74)))
    top = np.flatnonzero(~cube.posts & (y>0))
    front = np.flatnonzero((z>.78) & (cube.posts | cube.corners | (abs(x)<.82)))
    # A U, measured down either jamb then round the bottom. The return
    # along the lintel is a separate coil on a single outside strand.
    d = np.where(cube.posts, np.sign(x)*(2+y),x)
    d = np.where(cube.corners,np.sign(x)*np.where(y>0,3.,1.),d)
    d = np.where((y>0)&cube.rails, np.sign(x)*(4-abs(x)),d)
    outer = (z>.945)&((abs(x)>.945)|(abs(y)>.945))
    return dict(score=Score(), hero=Hero("voice",320,880), front=front, floor=floor, top=top,
                u=np.where(abs(x)<abs(z),x,z), z=z, x=x, y=y, d=d[front], thread=outer[front],
                posts=np.flatnonzero(cube.posts & (z>0)), corners=cube.corners, diag=cube.diagonals,
                near=np.where(z>.7,1.,.47).astype('f'), elapsed=0., haul=99., paid=.4, side=1.,
                tug=9., kick=9., slap=9., low=0., recoil=0., bob=0., turns=0, hand=1., target=.4)


def put(rgb,i,c,value):
    j = np.flatnonzero(value>.009)
    rgb[i[j]] += c*value[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(haul=99.,elapsed=0.,paid=.4,target=.4,tug=9.,kick=9.,slap=9.,
                 recoil=0.,bob=0.,low=0.,hero=Hero("voice",320,880))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["elapsed"] += b
    v["haul"] += b
    v["tug"] += b
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.17))
    if h.note and not v["recoil"]:
        v["tug"] = 0.
        v["target"] += .21+.23*(1-h.pitch)
    if e.snap:
        v["hand"] *= -1
    if s.drop or f.pad["haul"].pressed:
        v.update(haul=0., turns=v["turns"]+1, kick=0., slap=0.)
    t,a = v["elapsed"],v["haul"]
    pull = min(1.,max(0.,(10-a)/2))
    go = max(s.drive,pull)
    pulse = np.exp(-v["tug"]/.54)
    low,k,snap = v["low"],v["kick"],v["slap"]
    twin = f.pad["twin"].held or (v["turns"]%2==0 and a<15)
    alive = min(1.,.32+f.energy*3.6)
    # Each missed catch recoils to the spool and switches hands.
    v["target"] += b*(.055+.048*go)
    if v["target"]>3.25 and v["paid"]>3.04 and a>=12 and s.togo>8:
        v["recoil"] = 1.
        v["target"] = .18
    if v["recoil"] and v["paid"]<.55 and a>=12 and s.togo>8:
        v["side"] *= -1
        v["recoil"] = 0.
    v["paid"] += (min(v["target"],3.72)-v["paid"])*(1-np.exp(-b/(.29 if v["recoil"] else .48)))
    v["bob"] += b*(.8+.45*go)
    reach = min(3.72, max(.12,v["paid"]*f.knob["slack"]+.21*np.sin(v["bob"])-.23*e.crack))
    if s.togo<8:
        reach += (3.0-reach)*max(0.,1-s.togo/8)
    # Thick, uneven spaces cut right through the grate. The bass changes
    # the aperture, the double kick knocks the whole grate one bar sideways.
    i=v["floor"]
    u = v["u"][i]
    bars = (3,4,2)[s.scene%3]
    skew = (.36 if e.beats//8%2 else -.36)*np.exp(-k/.35)
    tooth = (u*bars+skew+.12*v["z"][i])%1
    iron = (tooth<.30+.18*low)*(.54+.42*go)*v["near"][i]
    put(rgb,i,c["iron"],iron + .17*(v["z"][i]<0)*(tooth<.34))
    rattle = (abs(abs(u)-1.68*k)<.23)*(tooth<.7)*go
    put(rgb,i,c["patina"],rattle)
    # A kick dents both sides of the drain, a snare flings a loop of gum
    # off the thread. The other post answers it half a beat later.
    i=v["posts"]
    x,y = v["x"][i],v["y"][i]
    depth = v["near"][i]
    pipe = y+.7-.55*low+.15*np.sin(t*.7+x)
    slots = (abs(pipe)<.12+.16*low) | (abs(pipe+.52)<.075)
    put(rgb,i,c["iron"],slots*depth*(.49+.54*go))
    knock = abs(y+.82-1.68*k)<.22
    put(rgb,i,c["patina"],knock*max(0.,1-k*.81)*go*depth)
    gap = y-.82+2.14*(snap-.32*(x*v["hand"]<0))
    put(rgb,i,c["gum"],(abs(gap)<.17)*go*.66*max(0.,1-.73*snap)*depth)
    # A corner strikes its neighbours through the metal. First a single
    # pair of peals, then the two pitches slipping past each other.
    i=v["top"]
    u=v["u"][i]
    near=v["near"][i]
    w = (abs(u)*2.2+.25*np.sin(.6*t))%1
    put(rgb,i,c["iron"],(w<.23)*(v["z"][i]>.54)*near*(.52+.42*go))
    if a<16:
        lag = a-1.22-(v["z"][i]<0)*.48-(v["x"][i]*v["side"]<0)*(.0 if twin else .31)
        bell = (1-abs(u)) - (lag%2)*.82
        strike = (lag>=0)*(abs(bell)<.31)*min(1.,(16-a)/5)
        put(rgb,i,c["brass"],strike*(.64+.35*near))
        put(rgb,i,c["glint"],(abs(bell)<.075)*strike)
        put(rgb,i,c["brass"],v["corners"][i]*(lag>0)*pull*(.5+.45*h.level))
    else:
        # Turns of spare thread gathering near the hand paying it out.
        coil = (u*v["side"]>.18) & (w<.44) & (v["z"][i]>.74)
        put(rgb,i,c["gum"],coil*(.3+.44*pulse))
    rgb *= s.light*min(1.,.14+.11*max(0.,s.togo))*(.81+.28*pull)
    # The glint has a bow, a long shaft, and two short teeth.
    i=v["front"]
    slack = .08*np.sin(.85*t)
    if a<1.55:
        reach = 3.0-2.86*(1-(1-a/1.55)**2)
    elif a<10:
        reach = .22+.6*(.5+.5*np.sin(a*np.pi/2))+.24*h.pitch
    elif a<12:
        reach = .52+(reach-.52)*(a-10)/2
    for sign in ([v["side"],-v["side"]] if twin else [v["side"]]):
        d = 3-sign*v["d"]
        key = 3+slack*sign if a>=12 else reach if a<10 else .64+(2.36+slack*sign)*((a-10)/2)**2
        cord = (d<reach)&(d>-.92)&v["thread"]
        gum = abs(d-reach)<.14+.128*pulse+.064*h.level
        rgb[i[gum | ((abs(d-key)<.73) & (a<10))]] *= .12
        put(rgb,i,c["twine"],(cord & ~gum)*s.hero_light*(.47+.36*h.level))
        put(rgb,i,c["gum"],gum*s.hero_light*(.82+.42*pulse))
        put(rgb,i,c["twine"],(abs(d-reach)<.052)*pulse*s.hero_light)
        q = (d-key)/f.knob["teeth"]
        bow = (abs(q)<.22)&(abs(q)>.072)
        shaft = (q>.17)&(q<.68)&v["thread"]
        bits = (abs(q-.46)<.047)|(abs(q-.64)<.048)
        if a>=12:
            q = q*sign
            bow = abs(q)<.115
            bits = ((abs(q-.31)<.055)|(abs(q-.47)<.048)) & h.on
            shaft = (q>.11)&(q<.51)&v["thread"]
        put(rgb,i,c["brass"],(bow|shaft|bits)*s.hero_light*(.69+.26*h.level+.24*pull))
        put(rgb,i,c["glint"],(abs(q+.1)<.05)*s.hero_light*(pulse+.24))
    rgb *= alive
