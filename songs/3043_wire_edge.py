"""The Edge. A knife drawn over a carmine grindstone. Each syllable shifts
the bite and the snare spits filings from it. The kick clamps the knife
between two jaws as the low end turns the grit. At the drop the fine burr
comes away in a spring, coiling over the face. Next time two curls scissor
through each other. In the quiet the steel cools to one polished bevel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "The Edge", "artist": "Icicle, Metropolis", "bpm": 170.0, "seconds": 269}
SWATCHES = {"oxide": "#9f0019", "hot": "#ff0924", "steel": "#ffdfda", "spark": "#ff541b"}
KNOBS = {"honing": Knob(1., .25, 1.8), "curl": Knob(1., .55, 1.6)}
PADS = {"strip": Pad("fire","hot"), "grit": Pad("hold","spark")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Two units from the centre of the crown to the centre of the sill.
    # Distance is continuous through each mitre, even on the cross lacing.
    u = np.arctan2(x,y).astype(np.float32)*(2/np.pi)
    a = np.flatnonzero(z>.75)
    i = np.flatnonzero((z<.75)&(z>-.76))
    j = np.flatnonzero((z<=-.76)&(~cube.corners))
    rod = (np.maximum(abs(x),abs(y))-.915)*.9
    grit = cube.rng.random(cube.n).astype(np.float32)
    return dict(score=Score(),mc=Hero("voice",315,850),
                face=a,u=u[a],side=np.sign(u[a]),d=abs(u[a]),rod=rod[a],
                grit=grit[a], outer=(z[a]>.93),
                depth=i, back=(1-z[i])*.5, top=y[i]>0, bank=x[i]>0, filings=grit[i],
                far=j, rim=u[j], kick=8., snap=8., pitch=.35, word=8., note=0,
                turn=0., feed=0., stage=0, peel=99., start=0, slide=0., low=0.,
                contact=.5, origin=.5, tooth=0, strike=0, hit=0.)


def band(u,w):
    return np.clip((w-np.abs(u))*44+.5,0.,1.)


def paint(buf,mask,colour):
    for ch in range(3):
        buf[:,ch] += mask*colour[ch]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(kick=8.,snap=8.,word=8.,peel=99.,contact=.5,origin=.5,turn=0.,feed=0.,
                 slide=0.,low=0.,mc=Hero("voice",315,850),stage=0,start=0,hit=0.)
    h = v["mc"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["strike"] ^= 1
        v["origin"] = v["contact"]
    if e.kick:
        v["tooth"] ^= 1
    if s.drop:
        v.update(start=e.beats,stage=s.drops,turn=0.,slide=0.)
        if f.track and f.track.phrase:
            v["stage"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                             for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.08)
    v["peel"] = 0. if s.drop or f.pad["strip"].pressed else v["peel"]+b
    n = e.beats-v["start"]
    act = (s.scene+max(0,v["stage"]-1))%4
    k,slap,age = v["kick"],v["snap"],v["peel"]
    open_ = min(1.,max(0.,(10.-age)/2.))
    go = max(s.drive,open_)
    running = open_>0 or (s.drops and s.drive>.5 and s.togo>12)
    v["word"] += b
    if h.note or (h.on and v["word"]>.32 and abs(h.pitch-v["pitch"])>.21):
        v.update(word=0.,pitch=h.pitch,note=v["note"]+1)
    call = max(np.exp(-v["word"]/.46),.78*h.level)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.19))
    low = float(v["low"])
    if e.kick:
        v["hit"] += .18
    v["hit"] *= np.exp(-b/.32)
    v["feed"] += b*(.035+.24*go+.41*low)*f.knob["honing"]
    v["slide"] += b*(.21+.35*go+v["hit"]*3)
    v["turn"] += b*(.315+.16*low+.09*(n//8%2))*f.knob["curl"]
    # The throat of the grinder. Beat pushes the jaws towards one
    # another, the break makes the handle seesaw end to end.
    d,sgn,u,rod = v["d"],v["side"],v["u"],v["rod"]
    jaw = 1.74-.71*np.exp(-k/.37)
    rake = .23*np.sin(v["slide"])*sgn
    front = np.zeros((len(u),3),np.float32)
    g = d-jaw-rake*.6
    gap = band(g,.103+.049*low)
    paint(front,gap*(.28+.64*go),c["hot"])
    paint(front,band(g+.125,.03)*go,c["spark"])
    # The bass drives coarse red teeth in the hollow of the lower jaw.
    # A different tooth locks solid on alternating hits.
    grit = d*5.4+sgn*v["feed"]*2.7+rod
    teeth = (grit-np.floor(grit)<.32)*(d>1.47-.16*low)
    paint(front,teeth*(.34+.65*low)*(.35+.65*go),c["oxide"])
    paint(front,teeth*(sgn==(1 if v["tooth"] else -1))*e.thump*go,c["spark"])
    if running:
        # Cut away the burr. Its leading lip is silver, the two sides
        # of the ribbon blacken successively as it curls back on itself.
        turns = 2 if act in (1,3) else 1
        for q in range(turns):
            direction = -1 if q else 1
            if act==2:
                coord = 2*abs(d-1)
            else:
                coord = u*direction if turns==2 else d
            period = 4. if turns==2 else 2.
            coil = (v["turn"]+.57-coord+rod*.7+.5*q)%period
            width = (.32+.22*low+.18*open_)*f.knob["curl"]
            power = np.clip(1-coil/width,0,1)
            paint(front,(coil<width)*(.55+.48*power),c["hot"])
            paint(front,(coil<.083)*(.74+.21*open_),c["steel"])
            paint(front,band(coil-width-.074,.036)*go,c["spark"])
        target = .32+1.38*v["pitch"]
    else:
        # A long tapered knife. A pitch jump moves the little white nick
        # on its cutting edge, a sustained syllable drags it along.
        centre = .53+.42*np.cos(v["slide"])+.26*(v["pitch"]-.5)
        blade = d-centre-rake+rod
        paint(front,band(blade,.24)*(.52+.42*go),c["oxide"])
        paint(front,band(blade-.22,.071)*(.48+.44*go),c["hot"])
        paint(front,band(blade-.30,.031)*(.48+.38*call),c["steel"])
        target = centre+.28
    v["contact"] += (target-v["contact"])*(1-np.exp(-b/.10))
    # Each snap throws metal from the LAST point of contact. Its
    # sharp end travels further than the body of the shower.
    if slap<1 or f.pad["grit"].held:
        dt = slap if not f.pad["grit"].held else v["feed"]%1
        distance = abs(d-v["origin"])
        spray = band(distance-dt*(.67+v["grit"]),.14)*(v["grit"]>.49)*(1-dt)
        paint(front,spray*(.55+.4*go),c["spark"])
        paint(front,spray*(v["grit"]>.79),c["steel"])
    if age<1.65:
        # The first length shears free, then the curl takes up the slack.
        edge = d-.51*age if act%2==0 else 2-d-.51*age
        peel = (edge<.58)*(edge>-.32)*min(1.,(1.65-age)*1.4)
        front *= (1-.92*peel[:,None])
        paint(front,peel,c["hot"])
        paint(front,peel*v["outer"]*(edge>.31),c["steel"])
    front *= s.light
    bite = d-v["contact"]+.08*sgn*np.sin(v["slide"]*2)
    mark = band(bite,.081+.072*call)*np.where(sgn==(1 if v["note"]%2 else -1),1.,.13+.36*go)
    front *= (1-.85*mark[:,None])
    paint(front,mark*(.57+.62*call)*s.hero_light,c["steel"])
    rgb[v["face"]] = front

    # The swarf is ejected backwards. On later drops the two streams
    # change hands, then wind in on themselves from opposite ends.
    z,top,bank = v["back"],v["top"],v["bank"]
    out = np.zeros((len(z),3),np.float32)
    firing = bank==bool(v["strike"])
    chips = band(z-slap*(1.4+.4*v["filings"]),.145)*top
    paint(out,chips*(.23+.72*firing)*go,c["spark"])
    paint(out,band(z-k*1.24,.153)*(~top)*go,c["hot"])
    if running:
        y = np.where(top==bank,1-z,z) if act%2 else z
        strip = (y*1.78-1.7*v["turn"]+.46*bank+.45*top)%1
        paint(out,(strip<.16+.065*low)*(.51+.38*open_),c["hot"])
        paint(out,(strip<.063)*open_,c["steel"])
        i = v["far"]
        crest = (v["rim"]-v["turn"]+2)%2
        rgb[i] = c["oxide"]*((crest<.29)*(.63+.26*open_))[:,None]
    else:
        paint(out,band(z-.15,.063)*(.18+.59*low)*go,c["oxide"])
    rgb[v["depth"]] = out*s.light
    rgb *= min(1.,.17+3*f.energy)*(.21+.79*min(1.,max(0.,s.togo/8)))
