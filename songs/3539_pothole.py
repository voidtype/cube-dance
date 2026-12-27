"""Global Erosion. A rust-red pebble rolls in a tea-coloured stream and cuts
a deeper bowl every bar. The cut exposes bands of slate, rose clay and ochre
on the posts. Each trumpet attack sends a shaft of light down the wet rock.
The bed breaks open, the whole stream dives through it, then a second bore
opens across the frame. Later breaks twist, fork and finally drain both holes."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Global Erosion (feat. Isaac Aesili)", "artist": "Chaos In The CBD",
        "bpm": 121.0, "seconds": 461}
SWATCHES = {"slate":"#5463a5","clay":"#f35a83","ochre":"#dd761d",
            "tea":"#e0a04a","stone":"#fb1807","sun":"#fff6bc"}
KNOBS = {"current":Knob(1.,.25,2.),"strata":Knob(1.,.63,1.5)}
PADS = {"breach":Pad("fire","sun"),"whirlpool":Pad("hold","stone")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    lane = np.zeros(cube.n,np.float32)
    for r in cube.runs:
        lane[r] = cube.rng.random()
    post = np.flatnonzero(cube.posts)
    rims = []
    for sign in (1,-1):
        i = np.flatnonzero(~cube.posts & (y*sign>0))
        a,d = x[i],z[i]
        r = np.maximum(abs(a),abs(d))
        # In edge lengths, zero at the middle of the front rail.
        arc = np.where(d>=abs(a),a/r,np.where(a>=abs(d),2-d/r,
                        np.where(-d>=abs(a),4-a/r,6+d/r)))*.5
        rims.append((i,arc%4,a,d,lane[i]))
    return dict(score=Score(),hero=Hero("lead",305,995),post=post,side=np.sign(x[post]),
                rear=(z[post]<0),depth=(1-y[post])*.5,lane=lane[post],rims=rims,
                time=0.,flow=0.,low=0.,kick=9.,snap=9.,voice=9.,notes=[],pitch=.5,
                age=99.,hole=0,start=0,hand=1,bank=.0,angle=0.,strike=1)


def lay(rgb,i,mask,tone,value):
    j = np.flatnonzero(mask)
    if j.size:
        rgb[i[j]] += tone*(value[j,None] if np.ndim(value) else value)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",305,995),kick=9.,snap=9.,voice=9.,notes=[],low=0.,
                 age=99.,hole=0,start=0,bank=0.,flow=0.,angle=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["time"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.15))
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["strike"] *= -1
    v["age"] += b
    if s.drop or f.pad["breach"].pressed:
        v.update(age=0.,start=e.beats,hole=max(1,s.drops),bank=1.)
        if s.drop and f.track and f.track.phrase:
            p = f.track.phrases
            number = sum(a.kind=="chorus" and (not j or p[j-1].kind!="chorus")
                         for j,a in enumerate(p) if a.time<=(f.track.elapsed or 0)+.25*s.span)
            v["hole"] = max(number,s.drops)
    age,hole = v["age"],v["hole"]
    n = e.beats-v["start"]
    layer = (n//32+hole)%4
    hand = 1 if (n//8+hole)%2 else -1
    deep = min(1.,max(0.,(16-age)/5))
    go = max(deep,s.drive)
    t,k,a,low = v["time"],v["kick"],v["snap"],v["low"]
    current = f.knob["current"]*(1.8 if f.pad["whirlpool"].held else 1.)
    v["flow"] += b*(.12+.19*go+.22*low)*current
    v["angle"] += b*(.47+.43*go+.26*e.thump)*current*hand
    flow,angle = v["flow"],v["angle"]
    # In each pair of phrases a new hole forms. The second cuts through
    # the first at an angle. The last few bars always find bedrock.
    bar = (n//4)%16
    dig = .14+.8*bar/15
    if layer in (1,3):
        dig = .39+.5*abs(np.cos(bar*np.pi/10))
    dig = max(dig,.94*e.lift,deep)
    v["bank"] += (dig-v["bank"])*(1-np.exp(-b/.75))
    v["voice"] += b
    if h.note or (h.on and v["voice"]>.26 and abs(h.pitch-v["pitch"])>.135):
        v.update(voice=0.,pitch=h.pitch,hand=-v["hand"])
        v["notes"] = v["notes"][-2:]+[[0.,v["hand"],h.pitch]]
    # Each stratum is interrupted twice round the shaft. Bass exposes a
    # fresh cross section, kick drops the cutting edge by a whole layer.
    i,d,side,rear,lane = v["post"],v["depth"],v["side"],v["rear"],v["lane"]
    shear = .045*side*np.sin(1.3*angle+4*d)+.08*rear
    if layer==1:
        shear += .10*side
    elif layer==2:
        shear += .12*np.sin(6*d+flow)*side
    elif layer==3:
        shear += .19*side*np.cos(t*np.pi/8)
    ground = v["bank"]+shear+.12*np.sin(min(k,1)*np.pi)
    strata = (d-shear-.052*low-.045*e.thump)*(5+layer)*f.knob["strata"]
    ring = strata%1
    rock = (np.floor(strata).astype(int)+hole+n//16)%3
    visible = (d<ground) & (ring<.20+.14*low+.08*go)
    visible &= ~rear | ((rock!=1)&(go>.38))
    weight = np.where(rear,.32*(lane<.34),1.).astype(np.float32)
    for j,tone in enumerate(("slate","clay","ochre")):
        lay(rgb,i,visible & (rock==j),c[tone],weight*(.59+.36*go)*(1-.59*deep))
    lay(rgb,i,abs(d-ground)<.041+.024*low,c["stone"],weight*(.66+.33*low))
    if k<1.05:
        cut = abs(d-.04-1.22*k)
        lay(rgb,i,cut<.078,c["clay"],weight*go*(1.05-.56*k))
    # Each successive breakthrough finds a different exit. First a straight
    # shaft, then two lips at different levels, helix, fork and twin torrents.
    if deep:
        fall = d-.04*lane
        if hole==2:
            fall -= .32*(side>0)
        elif hole==3:
            fall += .16*side*np.sin(3*d+2*age)
        elif hole==4:
            fall = abs(d-.52)*1.73
        elif hole>=5:
            fall += .22*side*(1-2*d)
        run = (fall*(2.4+.4*(hole%2))-1.35*age+.3*lane)%1
        wet = (fall<age*1.9+.16) & (run<.38+.14*low)
        lay(rgb,i,wet,c["tea"],deep*weight*.94)
        lay(rgb,i,wet & (run<.14),c["sun"],deep*weight*.78)
    # Upper stream, then the rim of the pit. The front centre breaks
    # first, leaving jaws of stone at the sides and a wake travelling back.
    pebble = .4*np.sin(angle)+.08*np.cos(2*angle)
    radius = .145-.062*v["bank"]+.04*h.level
    for bottom,(j,u,x,z,l) in enumerate(v["rims"]):
        bright = np.where(z>.78,1.,.46*(l<.39)*(z>-.8)).astype(np.float32)
        if not bottom:
            river = (u*(2 if layer!=1 else 3)-flow+.16*l)%1
            width = .14+.12*low+.056*go
            lay(rgb,j,river<width,c["tea"],bright*(.58+.32*go))
            lay(rgb,j,(river<.093)&(l<.62),c["sun"],bright*(.45+.52*e.air))
            # A glancing clap kicks chips out tangentially on the near edge.
            slash = (u*v["strike"]-1.48*a+.45)%4
            if a<1.1:
                lay(rgb,j,slash<.32,c["clay"],bright*(1-a*.74)*(.44+.56*go))
            # Pebble loops in a small eddy on the front shelf, wearing down.
            distance = abs((u-pebble+2)%4-2)
            stone = distance<radius
            rgb[j[distance<radius+.049]] *= .02
            lay(rgb,j,stone,c["stone"],1.25)
            lay(rgb,j,distance<radius*.36,c["ochre"],.92)
        else:
            seam = (u*(1+layer%2)+.17*hand+.09*l+.29*low)%1
            shelf = (seam<.18+.10*go) & ((z>-.7) | (layer==2))
            opening = .36+.63*min(1.,age*1.4)
            gap = (z>.78) & (abs(x)<opening) & (deep>.24)
            lay(rgb,j,shelf & ~gap,c["slate"],bright*(.59+.34*go))
            # A kick fractures the floor outwards. After it parts the same
            # push carries the broken chips along both side rails.
            dist = np.minimum(u,4-u)
            crack = abs(dist-1.54*k)
            lay(rgb,j,(crack<.19)&~gap,c["ochre"],bright*(.28+.7*go))
            if deep:
                edge = abs(dist-.5*opening)
                lay(rgb,j,edge<.086,c["sun"],deep*.84)
                lay(rgb,j,(dist>.5)&(dist<1.35)&((dist*2+1.24*age)%1<.43),c["clay"],.78*deep)
    rgb *= s.light*(.22+.78*min(1.,max(0.,s.togo/8)))*(1-.21*h.shine)
    # Brass on wet rock. The higher the note the longer the sun stays
    # on the rim and the narrower the shaft it sends down the front.
    j,u,x,z,l = v["rims"][0]
    distance_from_stone = abs((u-pebble+2)%4-2)
    for note in v["notes"]:
        elapsed,sign,pitch = note
        center = sign*(.12+.28*pitch)
        dab = abs((u-center+2)%4-2)
        light = max(0.,1-elapsed/1.38)*s.hero_light*(.4+.6*min(1.,max(0.,s.togo/6)))
        lay(rgb,j,(dab<.082+.035*pitch)&(distance_from_stone>radius+.049),c["sun"],.83*light)
        shaft = elapsed*(1.23-.39*pitch)-d
        glint = (side==sign)&~rear&(abs(shaft)<.118-.04*pitch)
        lay(rgb,i,glint,c["sun"],light*(.77+.21*h.level))
        note[0] += b
    v["notes"] = [note for note in v["notes"] if note[0]<1.6]
    rgb *= min(1.,.24+3.7*f.energy)
