"""I Don't Need. Riya shakes loose a sandbag at a time from a low wicker
gondola. The plum balloon takes the strain, then a white slash frees the
last weight. It hits the floor as the basket sails out through the roof.
Now we're looking out of the basket, climbing through long blue streamers,
with the bass feeding the burner and snare gusts lifting the silk. The
second flight opens two canopies that dip and rise against one another."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "I Don't Need", "artist": "Riya, Break", "bpm": 172.0, "seconds": 318}
SWATCHES = {"silk":"#a921a0", "fold":"#ff70b3", "sky":"#3580ff",
            "sand":"#968ca0", "reed":"#ec841e", "cord":"#fff3dd"}
KNOBS = {"sway":Knob(1,0,2), "flame":Knob(1,.25,1.65)}
PADS = {"release":Pad("fire","sand"), "soar":Pad("fire","sky")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    crown = np.flatnonzero(y>.04)
    legs = np.flatnonzero(cube.posts|cube.corners)
    floor = np.flatnonzero(y<-.72)
    u = np.where(abs(x)<abs(z),x,z)
    return dict(hero=Hero("voice",295,1260), score=Score(), x=x, y=y, z=z,
                near=np.where(z>.76,1.,np.where(z>-.53,.30,.083)).astype('f'), top=crown, legs=legs, floor=floor,
                lane=g.lane.astype('f'), wind=(.23*x+.19*z+.31*g.lane).astype('f'),
                weave=(np.sin(u*37+g.lane*11)>.1), grain=g.grain, across=u,
                t=0., note=9., side=1, up=0., bags=0, manual=False, fall=99., fly=99., turn=0,
                first=0., gust=9., kick=9., pitch=.45, heat=0., lift=0., twin=False)


def lay(rgb,i,col,a):
    j = np.flatnonzero(a>.009)
    p, level = i[j], a[j].astype('f')
    for k in range(3):
        rgb[p,k] += level*col[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0., note=9., up=0., bags=0, manual=False, fall=99., fly=99., turn=0,
                 gust=9., kick=9., heat=0., lift=0., twin=False, hero=Hero("voice",295,1260))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    for key in ("t","note","fall","fly","kick","gust"):
        v[key] += b
    if e.snap:
        v["gust"] = 0.
    if e.kick:
        v["kick"] = 0.
    if h.note:
        v["note"] = 0.
        v["pitch"] = h.pitch
    launch = s.drop or f.pad["soar"].pressed
    if launch:
        v.update(fly=0., kick=0., gust=0., turn=e.beats, twin=s.drops>=2)
        if f.track and f.track.phrase:
            v["twin"] |= any(p.kind=="chorus" and p.time < (f.track.elapsed or 0)-20*s.span
                             for p in f.track.phrases)
    a, t = v["fly"], v["t"]
    blast = max(0., min(1., (11-a)/3))
    if launch or f.pad["release"].pressed or (h.note and v["fall"]>5 and a>10):
        v.update(first=v["up"], manual=f.pad["release"].pressed, fall=0., side=-v["side"], bags=(v["bags"]+1)%9)
    n = e.beats-v["turn"]
    twin = v["twin"] and (a<32 or n//32%3!=1)
    go = max(blast, s.drive)
    flight = max(blast, float(a<900 and (s.storm>.56 and s.drive>.3)))
    v["lift"] += (flight-v["lift"])*(1-np.exp(-b/2.8))
    air = max(v["lift"],blast)
    hit = np.exp(-v["note"]/.54)
    v["heat"] += (e.rumble-v["heat"])*(1-np.exp(-b/.23))
    low = v["heat"]
    sway = np.sin(.4*t+.34*np.sin(.19*t))*f.knob["sway"]
    roll = .081*sway + .062*np.sin(t*1.42)*go
    # The load gets lighter with every bag. Lift off is a continuous
    # acceleration up the same two pillars from which the weight falls.
    height = -.79+.085*v["bags"]+.13*h.held+.045*sway
    if a<4:
        height = min(1.6,v["first"]+.34*a*a)
    v["up"] += (height-v["up"])*(1-np.exp(-b/(.16 if a<4 else 1.4)))
    i = v["legs"]
    y, x, z = v["y"][i], v["x"][i], v["z"][i]
    lane, near = v["lane"][i], v["near"][i]
    tilt = roll*x+.05*z
    rim = y-v["up"]-tilt
    basket = 1. if a<3.2 else 1-air
    clear = max(0.,min(1.,(a-1.3)/1.3))
    wicker = (abs(rim)<.116)*(.59+.36*(np.sin(55*rim+lane*9)>0))
    lay(rgb,i,c["reed"],wicker*near*basket)
    lay(rgb,i,c["cord"],(abs(rim-.12)<.028)*near*basket*.69)
    # Vocal tremor runs up the suspension ropes and brightens a seam.
    cord = (rim>.14)&(y<.74)&(lane<.23)
    lay(rgb,i,c["reed"],cord*basket*near*(.29+.37*h.shine))
    lag = y+.78-1.62*v["note"]-tilt
    lay(rgb,i,c["cord"],(abs(lag)<.128)*near*(z>0)*(.47+.22*h.level))
    # The two streamers trail down through cloud. The kick pulls them
    # straight and throws mist down past the rim, bass blows flame upward.
    cloud = y + v["wind"][i] + (.31*t if n//16%2 else .19*t)
    if n//32%3==2:
        cloud = cloud*np.sign(x) + .38*np.sin(.82*t+x)
    if twin:
        cloud += x*.5*np.sin(t*.75)
    mist = abs(cloud-1.43*np.rint(cloud/1.43))
    kick = y-1.04+v["kick"]*1.91+tilt
    tail = (lane>.78)&(y<.55)&(y>-.53-.19*sway)
    lay(rgb,i,c["sky"],near*air*clear*(tail*.4+(mist<.112)*.57))
    lay(rgb,i,c["sky"],(abs(kick)<.21)*near*(.29+.71*clear)*(.11+.59*go))
    lay(rgb,i,c["cord"],(abs(kick)<.067)*near*clear*go*.36)
    burn = .08+.31*low+.095*e.thump
    flame = np.clip((burn-abs(y-.69+.17*lane+.10*x*sway))*7,0,1)
    lay(rgb,i,c["reed"],flame*(lane<.53)*(y<.66)*near*go*f.knob["flame"]*.91)

    # Ribbed silk. A moving ellipsoid skims the roof and dips down the
    # posts. A snare gust turns a pleat inside out across its entire span.
    i = v["top"]
    x,y,z = v["x"][i],v["y"][i],v["z"][i]
    near = v["near"][i]
    drift = .28*sway+.11*np.sin(.67*t)
    centre = (abs(x)-.66 if twin else x) - drift
    dip = .18*np.sin(.73*t)*np.sign(x) if twin else .065*sway
    mid = 1.45+.09*np.sin(.29*t)+dip-.16*h.level-.17*low
    r = np.sqrt((centre/(.59 if twin else 1.29))**2+((z-.68)/1.32)**2+((y-mid)/.9)**2)
    panel = centre*(5 if twin else 3)+.6*z+.21*v["lane"][i]+.32*np.sin(t*.9)
    seam = abs(panel-np.rint(panel))
    cover = (r<.955)&(seam>.175)
    silk = (.46+.31*go+.23*h.shine)*near
    lay(rgb,i,c["silk"],cover*silk)
    lay(rgb,i,c["fold"],cover*(seam<.216)*near*(.26+.43*hit))
    gust = x*(1 if n//8%2 else -1)+1.1-2.04*v["gust"]
    lay(rgb,i,c["fold"],(abs(gust)<.23)*(y>.56)*near*(.19+.44*go))
    # The voice opens a bright curved welt at the edge of the envelope.
    welt = abs(r-.87+.13*v["pitch"])<.032+.037*h.level
    lay(rgb,i,c["cord"],welt*near*(.11+.45*max(hit,h.level)))

    # A basket bottom in the opening. Once aloft, separate, wind-torn
    # cloud banks pass below us and the rear stays in deep shadow.
    i = v["floor"]
    u, near = v["across"][i], v["near"][i]
    bank = np.sin(5*u+1.4*np.sin(.6*t)+.82*t+2*v["lane"][i])
    lay(rgb,i,c["reed"],v["weave"][i]*near*basket*.38*(a>1.1))
    lay(rgb,i,c["sky"],(bank>.62)*near*(.09+.51*air+.21*e.thump*go))
    if a<9:
        # Thud and a pair of ripples rolling out from the impact.
        spread = abs(u-v["side"])-max(0.,a-1)*.63
        sand = (abs(spread)<.46)|(abs(spread+.78)<.18)
        lay(rgb,i,c["sand"],sand*near*(.44+.35*v["grain"][i])*(a>.88))
        lay(rgb,i,c["sky"],(bank<-.65)*blast*near*.76)
    rgb *= s.light*(.19+.81*min(1.,max(0.,s.togo/8)))
    i = v["legs"]
    y, x = v["y"][i],v["x"][i]
    side = (x*v["side"]>0)&(v["z"][i]>0)
    age = v["fall"]
    if a<2.9:
        belt = (abs(y-v["up"])<.13)&(v["z"][i]>0)
        rgb[i[belt]] = c["reed"]
    if age<2.5 and (a<3 or air<.5 or v["manual"]):
        high = v["first"]-.11-(.73 if a<3 else .35)*age**2
        sack = side&(abs(y-high)<(.24 if a<3 else .15))
        rgb[i[sack]] = c["sand"]*s.hero_light*.72
        cut = side&(abs(y-v["first"]-.34*age)<.063)&(age<.75)
        rgb[i[cut]] = c["cord"]*s.hero_light
    if a<3.4:
        # Thin sky left by the escaping gondola.
        lay(rgb,i,c["sky"],(y<v["up"])*(v["lane"][i]>.65)*v["near"][i]*.58*(y<v["up"]-.16))
    rgb *= min(1.,.22+3*f.energy)
