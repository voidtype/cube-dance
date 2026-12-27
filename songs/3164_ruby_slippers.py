"""Wicked. Two striped stockings strut above a green brick road, ruby toes
kicking out on Flowdan's syllables. A square shadow turns overhead and
swallows the road. The house drops down both legs and knocks the stripes
flat along the floor. They curl back at the toes. On the next impact the
shoes shoot up the walls and dance upside down above the wreckage.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Wicked", "artist": "Sudley/Anaïs/Flowdan", "bpm": 174.94, "seconds": 196}
SWATCHES = {"ruby": "#ff0013", "glint": "#ff9065", "sock": "#fff5df",
            "road": "#49f403", "roof": "#b3ff00"}
KNOBS = {"stride": Knob(1,.4,1.5), "stripes": Knob(5,3,8)}
PADS = {"stomp": Pad("fire","ruby"), "house": Pad("fire","roof")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).T
    rails = cube.rails
    p = np.flatnonzero(~rails)
    base = np.flatnonzero(rails & (y<0))
    top = np.flatnonzero(rails & (y>0))
    # Distance from either ankle, measured along floor or ceiling.
    def rail(i):
        side = abs(z[i])<abs(x[i])
        return (i, np.where(side,1-z[i],1-abs(x[i])), np.sign(x[i]),
                (z[i]>0)&~side, side, np.where(side,z[i],x[i]))
    return dict(hero=Hero("voice",265,720),score=Score(), p=p, up=y[p]+1,
                side=np.sign(x[p]), front=z[p]>0, lace=cube.diagonals[p],
                sole=rail(base), roof=rail(top), t=0., slam=99., foot=1,
                step=9., snap=9., word=9., pitch=.4, start=0,
                landing=0, low=0., swing=0., turn=0., shout=1)


def light(rgb,i,col,a):
    j = np.flatnonzero(a>.008)
    rgb[i[j]] += a[j,None]*col


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",265,720),t=0.,slam=99.,step=9.,snap=9.,
                 word=9.,start=0,landing=0,low=0.,swing=0.,turn=0.,foot=1,shout=1)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["t"] += b
    if s.drop or f.pad["house"].pressed:
        v.update(slam=0.,start=e.beats,landing=v["landing"]+1)
        tr = f.track
        if s.drop and tr and tr.phrase:
            v["landing"] = max(1,sum(p.kind=="chorus" and (not j or tr.phrases[j-1].kind!="chorus")
                                      for j,p in enumerate(tr.phrases) if p.time <= (tr.elapsed or 0)+.15*s.span))
    else:
        v["slam"] += b
    n = e.beats-v["start"]
    age = v["slam"]
    flip = v["landing"]>0 and v["landing"]%2==0
    act = (n//32+v["landing"])%4
    fan = max(0.,min(1.,(10-age)/2))
    go = max(s.drive,fan)
    if e.kick or f.pad["stomp"].pressed or s.drop:
        v.update(step=0.,foot=-v["foot"])
    else:
        v["step"] += b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if h.note:
        v.update(word=0.,pitch=h.pitch,shout=-v["shout"])
    else:
        v["word"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    v["swing"] += (v["foot"]-v["swing"])*(1-np.exp(-b/.16))
    v["turn"] += b*(.21+.28*go+.19*e.air)*(-1 if n//16%2 else 1)
    t,k,bass = v["t"],v["step"],v["low"]
    kick = np.exp(-k/.56)
    call = max(np.exp(-v["word"]/.46),h.level*.75)
    shrink = np.clip((16-s.togo)/15,0,1)
    # The house accelerates down the posts. One slightly crooked corner lands first.
    fall = min(1.,(age/.87)**2)
    crush = fall*fan
    rebound = np.sin(max(0.,age-.87)*4.5)*np.exp(-max(0.,age-.87)*2)
    floor = 2.06*(1-fall)+.35*abs(rebound)
    inverted = flip and (1.3<age<10 or act==3 and go>.55)
    i,u,side = v["p"],v["up"],v["side"]
    high = 2-u if inverted else u
    # Plant one shoe and hoist the other. The snare throws a knee up under the skirt.
    dancing = side*v["swing"]
    hop = np.maximum(0.,-dancing)*(.16+.67*kick)*go*f.knob["stride"]
    knee = (side!=v["foot"])*.45*e.crack*go
    if act==2:
        hop = (.32+.29*side*np.sin(t*np.pi/2))*go
    ankle = .09+hop+knee+.055*np.sin(t*1.6+side)
    if age < 10:
        ankle = ankle*(1-crush)+crush*(.09+.34*call*(side==v["shout"])+.28*kick)
    stretch = (.91+.11*bass+.12*dancing)
    height = (high-ankle)/stretch
    hem = 1.42+.32*go-.17*side*np.cos(t*.8)
    hem = hem*(1-crush)+crush*(.2+.52*bass)
    bars = height*(f.knob["stripes"]/1.8)+.12*side
    strip = (np.abs(bars-np.rint(bars))<.21)&(height>.13)&(height<hem)
    light(rgb,i,c["sock"],strip*v["front"]*(.47+.2*go+.09*e.crack))
    # The ruby heel and its moving specular point carry each syllable.
    shoe = abs(high-ankle)
    speak = (side==v["shout"])*call
    heel = (shoe<.16+.13*speak)*v["front"]
    light(rgb,i,c["ruby"],heel*(.78+.46*speak+.2*kick))
    light(rgb,i,c["glint"],(shoe<.06)*speak*v["front"]*(~v["lace"])*s.hero_light)
    if age<10:
        bottom = floor+.14*side*(1-fall)
        wall = (u>=bottom-.16)&(u<bottom+.68+.4*bass)
        if age<1.37:
            wall = u>=bottom-.14
        else:
            wall &= (abs(u-.64-.2*side-.23*np.cos(t*2))>.19)
        wall &= ~heel & ~strip
        light(rgb,i,c["road"],wall*fan*np.where(v["front"],.69,.2))
        light(rgb,i,c["roof"],(abs(u-bottom)<.14)*fan*(age<1.54)*.85)
    # A clap knocks loose green shingles down opposite walls.
    shingle = abs(u-(2.1-2.45*v["snap"])-side*.19)
    light(rgb,i,c["road"], (shingle<.21)*go*(~strip & ~heel)*np.where(v["front"],.68,.18))
    for roof,(j,d,sg,face,along,q) in enumerate((v["sole"],v["roof"])):
        near = np.where(face,1.,np.where(along,.52,.045))
        if not roof:
            # Each low hit sends a row of broken bricks out past the feet.
            tile = q*2.75+v["swing"]*.43+(.5 if n//8%2 else 0.)
            gap = np.abs(tile-np.rint(tile))
            shadow = abs(q-.36*np.sin(v["turn"])) < .12+.78*shrink
            road = (gap<.16+.2*bass)&~shadow
            light(rgb,j,c["road"], road*near*(.32+.44*bass+.22*kick)*(1-.84*crush))
            stomp = abs(d-2.25*k)
            light(rgb,j,c["roof"],(stomp<.24)*near*go*.66)
        else:
            # Only the rim of the turning black square catches light.
            rim = np.where(along,np.sin(v["turn"])*sg,np.cos(v["turn"])*np.sign(q+.001))
            seam = abs(q-rim*.73)
            edge = (seam < .12+.18*bass+.1*e.air)&(seam>.052)
            light(rgb,j,c["road"],edge*near*(.41+.34*go))
            split = abs(abs(q)-min(1.3,1.8*v["snap"]))
            light(rgb,j,c["roof"],(split<.22)*near*go*.68)
        if bool(roof)==inverted:
            # Flattened stockings extend in two directions. Their ends roll
            # up in a spiral, each toe leaving a short fan of ruby sparks.
            curl = np.sin(2.4*age+sg*1.3) if age<10 else 0.
            length = .16+.33*kick*(sg==v["foot"])+.18*bass
            length = length*(1-crush)+crush*(.74+.2*curl)
            length += .22*call*(sg==v["shout"])*(.5+v["pitch"])
            length = np.where(along,1.62*length,length)
            toe = abs(d-length)
            keep = face | (along & (crush>.12))
            band = (d<length-.13)&(np.cos((d+.21*curl)*f.knob["stripes"]*4)>0)
            if crush>.5:
                rgb[j[keep]] *= .14
            light(rgb,j,c["sock"],band*keep*crush*.68)
            red = (toe<.14+call*.12)*keep
            # Cut holes through the road for the shoes and their white stripes.
            rgb[j[red]] *= .04
            light(rgb,j,c["ruby"],red*(.84+.48*call)*s.hero_light)
            light(rgb,j,c["glint"],(toe<.062)*keep*(sg==v["shout"])*call*s.hero_light)
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*min(1.,.21+3*f.energy)
