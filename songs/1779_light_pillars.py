"""Crystal Skies. Diamond dust catches the light above a row of street lamps.
Two registers of the duet raise independent pillars of rose and jade. A kick
spreads the amber reflection in the snow and the snare turns the ice plates
edge-on in a bright horizontal ripple. At the first drop all four pillars
touch the sky. At the second, the sky grows a mirror town hanging down."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Crystal Skies feat. Nightshade and Sarah Callander",
        "artist":"Logistics", "bpm":174.0, "seconds":251}
SWATCHES = {"rose":"#ff176c", "jade":"#00e6bc", "amber":"#ff8522",
            "frost":"#858aff", "star":"#ebfaff"}
KNOBS = {"altitude":Knob(1.,.35,1.55), "tilt":Knob(1.,0.,2.2)}
PADS = {"parhelion":Pad("fire","star"), "mirror":Pad("toggle","jade")}


def setup(cube):
    x,y,z = cube.xyz.T
    p = np.flatnonzero(cube.posts)
    r = np.flatnonzero(cube.rails)
    j = np.flatnonzero(cube.corners)
    # Each ice plate has its own angle, drift rate and time to catch light.
    group = np.zeros(cube.n, np.float32)
    for lane in cube.runs:
        group[lane] = cube.rng.random()
    far = abs(x)<abs(z)
    dust = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(), low=Hero("voice",320,630), high=Hero("voice",645,1120),
                p=p,r=r,j=j,u=(1+y[p])*.5, row=group[p], x=x[p], z=z[p],
                centre=(abs(x[p])>1.2)&(abs(z[p])>1.2),
                side=(x[p]>0).astype(int), distance=np.where(far,x,z)[r],
                east=x[r]>0, top=y[r]>0, front=z[r]>.99, back=z[r]<-.99, row2=group[r],
                left=x[j]<0, upper=y[j]>0, close=z[j]>0, lace=cube.diagonals[j],
                surf=abs(z[j])>1.24, dust=dust, flakes=np.flatnonzero(dust>.964),
                time=0.,start=0,kick=9.,snap=9.,extra=9.,bass=0.,turn=1,drop=0,
                level=np.array([.2,.24]), fired=np.full(2,9.), star=np.array([.44,.63]))


def shine(rgb, idx, tone, power):
    k = np.flatnonzero(power>.012)
    if len(k):
        val = power[k].astype(np.float32)
        at = idx[k]
        for ch in range(3):
            rgb[at,ch] += tone[ch]*val


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(time=0.,start=0,kick=9.,snap=9.,extra=9.,drop=0,bass=0.,
                 low=Hero("voice",320,630),high=Hero("voice",645,1120))
        v["fired"][:],v["level"][:] = 9.,.2
    low,high = v["low"],v["high"]
    s = v["score"].follow(f,low)
    e,b = s.ear,f.dt/s.span
    high.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v.update(start=e.beats, drop=s.drops)
        if f.track and f.track.phrase and f.track.elapsed is not None:
            v["drop"] = sum(p.kind=="chorus" and (not a or f.track.phrases[a-1].kind!="chorus")
                            for a,p in enumerate(f.track.phrases) if p.time<=f.track.elapsed+.1) or s.drops
    v["time"] += b
    t,n = v["time"],e.beats-v["start"]
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["extra"] = 0. if f.pad["parhelion"].pressed else v["extra"]+b
    if e.snap:
        v["turn"] *= -1
    k,q = v["kick"],v["snap"]
    bloom = min(1.,max(0.,(12-s.since)/4))
    go = max(s.drive,bloom)
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.22))
    bass = v["bass"]
    second = (v["drop"]>0 and v["drop"]%2==0) ^ f.pad["mirror"].active
    act = s.scene%3
    drift = .42*t
    # The two singers. Their sustained lines lift the shafts, syllables
    # pin a brilliant star at the height and on the side of that note.
    v["fired"] += b
    for a,h in enumerate((low,high)):
        if h.note:
            v["fired"][a] = 0.
            v["star"][a] = .19+.49*h.pitch+.18*a
        goal = .13+.44*h.level+.15*h.shine+.25*bass
        v["level"][a] += (goal-v["level"][a])*(1-np.exp(-b/(.25 if goal>v["level"][a] else 1.6)))
    i,u,side = v["p"],v["u"],v["side"]
    front = v["z"]>0
    outer = v["centre"]
    w = np.where(front,1.,.055+(.27+.12*go)*outer+.18*bloom)
    ceiling = v["level"][side]*f.knob["altitude"]
    # Bass thickens the outer hairline into luminous curtains with broken
    # edges. On alternate phrases the reflected shafts climb in canon.
    ripple = np.sin(12*u+6*v["row"]+2*drift+1.9*side)*f.knob["tilt"]
    height = ceiling + .09*ripple+.09*np.cos(.66*t+side*3.14)
    if n//16%2:
        height -= .22*(side==n//8%2)
    height = np.maximum(height,1.05*bloom)
    above = second & ((side==n//8%2) | (bloom>.1))
    y = np.where(above,1-u,u)
    reach = np.clip((height-y)*14,0,1)
    streak = np.clip(.5+.58*ripple+.42*bass,0,1)
    veil = np.where(outer,.86,.085+.54*streak)*reach
    cut = np.cos(26*u+v["row"]*3+drift*2)>-.25
    veil *= np.where(outer | cut | ((bloom>.1) & (v["z"]>1.2)),1.,.03)
    # Leave one hairline intact. The other strands slide apart to
    # reveal a strip of black sky between the star and its reflection.
    gap = abs(y-.47-.28*np.sin(.9*t+side*3.14))
    veil *= np.where(outer | (gap>.11) | (bloom>.1),1.,0.)
    post = veil*w*(.51+.34*go+.23*bloom)
    shine(rgb,i,c["rose"],post*(side==0))
    shine(rgb,i,c["jade"],post*(side==1))
    if second:
        shine(rgb,i,c["frost"],np.clip((height*.55+y-1)*10,0,1)*w*(~outer)*.58)
    # Kick ripples out from the lamps. The bass determines how much
    # reflected amber pools between them on the ground.
    i = v["r"]
    x = v["distance"]
    top = v["top"]
    near = np.where(v["front"],1.,np.where(v["back"],.035,np.where(v['east']==bool(n//8%2),.49,.07)))
    floor = ~top if not second else top
    gap = 1-abs(x)
    width = .16+.51*bass+.1*e.thump
    snow = np.clip((width-gap)*5,0,1)*floor*near
    shine(rgb,i,c["amber"],snow*(.5+.42*go))
    wave = np.clip((.185-abs(gap-1.64*k))*12,0,1)
    shine(rgb,i,c["rose"] if not second else c["jade"],wave*floor*near*(.46+.55*go))
    # Drifting plates. The high end picks out intermittent points, the
    # crack turns a whole group in succession like a tilted mirror.
    wind = f.knob["tilt"]*(.28+.19*go)
    field = x+.16*v["row2"]+.11*np.sin(3*x+drift)
    facets = np.sin(field*17+wind*t*(1+v["row2"]))
    dim = (facets>.77)*(.29+.33*e.air)
    d = x*v["turn"] if act!=1 else 2*abs(x)-1
    tilt = np.clip((.41-abs(d+1.14-2.28*q))*6,0,1)
    highbeam = np.maximum(dim,tilt*(.36+.47*go))
    shine(rgb,i,c["frost"],highbeam*(~floor)*near)
    shine(rgb,i,c["star"],(facets>.92)*tilt*near*(~floor)*.88)
    if bloom:
        colour = np.where(x>0,1.,0.)
        band = (1-gap*.72)*(gap<.47+.26*np.cos(2.5*s.since))*near*(~floor)*bloom
        shine(rgb,i,c["rose"],band*(1-colour))
        shine(rgb,i,c["jade"],band*colour)
    i = v["j"]
    lamp = (v["upper"]==second)
    glow = np.where(v["close"],1.,.05+.08*go+.22*bloom)
    shine(rgb,i,c["amber"],lamp*(v["surf"]|v["lace"])*glow*(.37+.33*bass+.21*e.thump))
    ice = (~lamp)*v["lace"]*glow
    shine(rgb,i,c["frost"],ice*(.08+.72*e.crack+.4*bloom+.27*e.air))
    if bloom:
        crest = (~lamp)*glow*bloom
        shine(rgb,i,c["rose"],crest*v["left"])
        shine(rgb,i,c["jade"],crest*(~v["left"]))
    dust = v["dust"][v["flakes"]]
    spark = np.maximum(0,np.sin(233*dust+t*(.5+8*(1-dust))))**4
    shine(rgb,v["flakes"],c["star"],spark*(.35+.62*e.air))
    rgb *= s.light*(.22+.78*min(1,max(0,s.togo/8)))
    # Stars split on the second chorus. Light the thin lead edge, with
    # the reflected point retreating as the note dies.
    i = v["p"]
    age = v["fired"][side]
    loc = v["star"][side]+.17*(1-np.exp(-age/.5))
    d = abs(y-loc)
    if second or act==2:
        d = np.minimum(d,abs(y+loc-1))
    star = np.clip((.082-d)*32,0,1)*np.exp(-age/.62)
    flash = np.clip((.116-abs(u-.5-.44*np.sin(v["extra"]*4)))*21,0,1)*max(0.,1-v["extra"]/3)
    shine(rgb,i,c["star"],np.maximum(star,flash)*front*s.hero_light*1.15)
    rgb *= min(1.,.23+3.4*f.energy)
