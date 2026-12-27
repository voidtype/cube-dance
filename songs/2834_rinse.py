"""A rinse jar. The singer taps a brush on the glass, leaving a pale ferrule and
a long, curling thread of pigment. Bass stirs the pool, kicks drive paint back
up the glass and the snare flicks it off the lip. The water turns plum.
At the chorus the jar tips out of one corner. Its stain becomes a coast in indigo,
a green hill and a wet yellow sun. The returning break throws their reflections
upside down, in broad strokes of the same brush."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "Watercolour - Full Version; Single", "artist": "Pendulum", "bpm": 174.0, "seconds": 304}
SWATCHES = {"indigo":"#3921ff", "sap":"#23df89", "rose":"#ff1955", "plum":"#9c226f",
            "glass":"#90ddff", "paper":"#fff7dd", "sun":"#ffbc08"}
KNOBS = {"bristles": Knob(1,.5,1.6), "swirl": Knob(1,.1,2.3)}
PADS = {"dip": Pad("fire","rose"), "spill": Pad("fire","sun")}
INK = ("indigo","sap","rose")


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Distance down either half of the paper from the centre of the rim.
    q = np.where(cube.posts | cube.corners, 2-y, np.where(y>0, abs(x), 4-abs(x)))
    face = np.flatnonzero((z>.74) & (cube.posts | cube.corners | (abs(x)<.81)))
    side = np.flatnonzero(cube.rails & (abs(z)<.81))
    return dict(hero=Hero("voice",320,890), score=Score(), x=x,y=y,z=z, face=face,
                side=side, q=q[face], lane=a.lane.astype(np.float32)-.5, grain=a.grain,
                floor=np.flatnonzero(cube.rails & (y<0)),
                posts=np.flatnonzero(cube.posts), kick=9., flick=9., time=0., strokes=[],
                taps=0, hand=1, spill=99., land=False, bass=0., heavy=False, bar=0)


def paint(rgb,i,c,w):
    j = np.flatnonzero(w>.008)
    if j.size:
        k, power = i[j], w[j].astype(np.float32,copy=False)
        for channel in range(3):
            rgb[k,channel] += c[channel]*power


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",320,890),strokes=[],kick=9.,flick=9.,spill=99.,
                 taps=0,land=False,bass=0.,heavy=False,bar=0,time=0.)
    h=v["hero"]
    s=v["score"].follow(f,h)
    e,b=s.ear,f.dt/s.span
    v["time"]+=b
    t=v["time"]
    phrase=f.track.phrase.name if f.track and f.track.phrase else ""
    loud=phrase=="Verse 5"
    if loud and not v["heavy"]:
        v["bar"]=e.beats
    v["heavy"]=loud
    if s.drop or f.pad["spill"].pressed:
        v.update(spill=0.,land=True,strokes=[],hand=-v["hand"])
    if loud and f.track and not v["land"]:
        # A cue straight to the final break lands on the stained page.
        v["land"]=any(p.kind=="chorus" and p.time<f.track.phrase.time for p in f.track.phrases)
    spill=v["spill"]
    v["spill"]+=b
    picture=v["land"] and spill>1.45
    open_ = min(1.,max(0.,(11-spill)/3))
    go=max(s.drive,open_,.95 if loud else 0.)
    if phrase in ("Intro","Outro"):
        go*=.10
    v["kick"]=0. if e.kick or s.drop else v["kick"]+b
    v["flick"]=0. if e.snap or s.drop else v["flick"]+b
    v["bass"]+=(e.rumble-v["bass"])*(1-np.exp(-b/.28))
    low=min(1.,v["bass"])
    n=e.beats-v["bar"]
    mode=(n//32+int(picture))%4
    swap=1 if n//8%2 else -1
    x,y,z=v["x"],v["y"],v["z"]
    lane=v["lane"]
    mix=max(0.,1-s.togo/22)
    w=f.knob["bristles"]
    i=v["floor"]
    # The pool breaks into long pigment islands. Bass pushes their shores apart.
    u=np.where(abs(x[i])<.8,x[i],z[i])
    flow=(u if mode!=1 else abs(u)*1.35)+.23*np.sin(.73*t+2*x[i])+.09*lane[i]
    coast=np.abs(np.sin((3.1 if mode<2 else 5.2)*flow+.9*z[i]))
    surf=np.clip((.21+.44*low+.18*open_-coast)*9,0,1)
    surf*=(z[i]>-.48)
    paint(rgb,i,c["indigo"]*(1-mix)+c["plum"]*mix,surf*(.34+.63*go))
    paint(rgb,i,c["glass"],(abs(coast-.21-.44*low)<.077)*go*(.28+.6*e.thump))
    # Backwash from each kick, with separate speeds on the four sides of a post.
    i=v["posts"]
    k=v["kick"]
    curl=(.08+.21*go)*np.sin(4*y[i]+5*lane[i]+t*f.knob["swirl"]*.53)
    d=y[i]+curl+.12*x[i]*swap
    if mode==2 or picture and loud:
        d*=np.sign(x[i])*swap
    if mode==3:
        d=2*abs(d)-.85
    wave=1.95*k-.65-d
    wake=np.clip(1.22-wave/.67,0,1)*(wave>0)*(k<1.55)*((z[i]>0) | (x[i]*swap>0))
    paint(rgb,i,c["rose"] if not picture else c["sap"],wake*go*np.where(z[i]>0,.95,.47))
    paint(rgb,i,c["paper"],(wave>0)*(wave<.11)*(z[i]>0)*go*.8)
    # A snap flicks a broken fan out behind the mouth of the jar.
    i=v["side"]
    a=v["flick"]
    r=z[i]-.74+1.9*a+lane[i]*.35
    spray=np.clip(1.2-abs(r)/.53,0,1)*(.18+.82*(v["grain"][i]>.38))
    paint(rgb,i,c["rose" if not picture else "sun"],spray*(y[i]>0)*(.18+.82*go))
    paint(rgb,i,c["glass"],spray*(y[i]<0)*go*.52)
    i=v["face"]
    q=v["q"]
    right=np.sign(x[i])
    # The brush hits at the pitch of the syllable. Each strand falls at its own rate.
    if (h.note and (phrase!="Intro" or not v["strokes"] or v["strokes"][-1][0]>1.2)) or f.pad["dip"].pressed:
        v["taps"]+=1
        v["strokes"]=v["strokes"][-3:]+[[0.,(-1)**v["taps"],.16+.65*h.pitch,
                         INK[(v["taps"]//2+mode)%3]]]
    if not picture:
        rim=1.04+.12*right*np.sin(t*.64)+.09*lane[i]
        if spill<2:
            rim+=v["hand"]*right*min(.94,spill*.85)
        paint(rgb,i,c["glass"],(abs(q-rim)<.085)*(.5+.35*h.level))
        paint(rgb,i,c["plum"] if mix>.3 else c[INK[mode%3]],
              (q<rim-.14)*(.22+.44*go)*(.58+.42*np.cos(6*q+t)))
    else:
        # Wet-on-wet landscape. The dry centre of the page stays dark.
        hill=.4+.33*np.cos(t*.51)+.28*low
        foot=q+.15*lane[i]+.13*np.sin(5*q-t*.56)
        paint(rgb,i,c["sap"],(foot>2.8-hill)*(foot<3.47)*(right==v["hand"])*(.75+.22*go))
        paint(rgb,i,c["indigo"],(foot>2.38)*(foot<3.22)*(right!=v["hand"])*(.52+.39*low))
        sun=abs(q*right+v["hand"]*(.61+.53*np.sin(t*.34)))
        paint(rgb,i,c["sun"],np.clip((.34+.14*h.level+.18*open_-sun)*12,0,1))
        reflection=abs((4-q)*right+v["hand"]*(.42+.33*np.sin(t*.34))+.11*lane[i])
        paint(rgb,i,c["sun"],(reflection<.21)*(np.sin(29*q+4*t)>.08)*(.51+.49*low))
        paint(rgb,i,c["paper"],(sun<.13)*(.42+.5*h.shine))
    if spill<5:
        # Elbow hits the rim. One solid ribbon pours down, pools and runs up the far side.
        run=np.where(right==v["hand"],q,8-q)
        tail=1.53+1.85*spill-run+.36*lane[i]
        paint(rgb,i,c["sap"],np.clip(1-tail/3.1,0,1)*(tail>0))
        paint(rgb,i,c["sun"],(tail>0)*(tail<.59))
        paint(rgb,i,c["paper"],(tail>0)*(tail<.19))
    rgb*=s.light*(.24+.76*min(1.,max(0.,s.togo/8)))
    for stroke in v["strokes"]:
        age,hand,at,ink=stroke
        stroke[0]+=b*(.62+.62*go)
        head=at+age*(.49+.09*lane[i])
        wobble=np.sin(5*q+lane[i]*6-age*f.knob["swirl"]*2.4)
        lag=head-q+.16*wobble*min(1.,age)
        if picture and loud and n//16%2:
            lag=head-(4-q)+.12*wobble
        dye=np.clip(1-lag/(w*(.65+.15*age)),0,1)*(lag>-.04)
        dye*=np.clip((6-age)/2,0,1)*(right==hand)
        paint(rgb,i,c[ink]*(1-mix)+c["plum"]*mix,dye*.84*s.hero_light)
        if stroke is v["strokes"][-1]:
            touch=(abs(lag)<.19*w)*(right==hand)
            paint(rgb,i,c["paper"],touch*(.47+.65*max(h.level,np.exp(-age*3)))*s.hero_light)
    v["strokes"]=[a for a in v["strokes"] if a[0]<6]
    if phrase=="Intro":
        rgb*=.56
    rgb*=min(1.,.13+3.4*f.energy)
