"""Revolution 909. A tomato falls from a green sprig, rolls along the crate
and bursts in the pan. The kick boils it up, claps sweep a police torch
through the steam and the filtered chord turns a fresh tomato in its beam.
A jet crosses the white collar at the drop. Blue beams converge on the stain
as the crowd runs out the back. The sauce keeps spitting in time with the 909."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Revolution 909", "artist": "Daft Punk", "bpm": 126.27, "seconds": 334}
SWATCHES = {"skin": "#ff0a01", "pulp": "#ff4a09", "leaf": "#75d400",
            "torch": "#1160ff", "cloth": "#c2eaff", "peel": "#ffb367"}
KNOBS = {"boil": Knob(1,.4,1.6), "beam": Knob(1,.45,1.8)}
PADS = {"splat": Pad("fire","skin"), "raid": Pad("hold","torch")}


def setup(cube):
    x, y, z = (cube.xyz/1.3).astype(np.float32).T
    post = cube.posts
    side = cube.rails & (abs(x)>abs(z))
    front = (z>.78)
    # Unwrap the two front uprights and the rail between their feet.
    u = np.where(abs(y)<abs(x), np.sign(x)*(2+y), x)
    return dict(score=Score(), hero=Hero("stab",310,820), x=x, y=y, z=z,
                path=np.where(front & ((y<0)|post| (abs(x)>.8)), u, 20),
                post=post, side=side, rim=(z>.74) & (y>.73) & ~post & ~side,
                floor=cube.rails & (y<0), along=np.where(side,z,x),
                front=front, diag=cube.diagonals, seed=cube.rng.random(cube.n).astype(np.float32),
                clock=0., turn=0., jet=99., clap=9., kick=9., chord=9.,
                pos=-2.55, flip=1, spot=1, start=0, shots=0, low=0.)


def render(f, rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v.update(hero=Hero("stab",310,820), clock=0., turn=0., jet=99., clap=9.,
                 kick=9., chord=9., pos=-2.55, start=0, low=0., shots=0)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    v["clock"] += b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.14))
    t, low = v["clock"], min(1.,v["low"])
    if s.drop:
        v["start"] = e.beats
    count = e.beats-v["start"]
    act, reverse, pair = count//32%4, count//8%2, count//16%2
    accent = min(1.,max(0.,(10-s.since)*.5))
    go = max(s.drive,accent)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["clap"] += b
    if e.snap and v["clap"]>.4:
        v["flip"] *= -1
        v["clap"] = 0.
    v["chord"] += b
    if h.note:
        v["chord"] = 0.
        v["turn"] += (-1 if reverse else 1)*(.23+.16*h.pitch)
    v["jet"] += b
    if s.drop or f.pad["splat"].pressed or (go>.55 and e.kick and count%32 in (0,1)
                                          and count>=32 and v["jet"]>15):
        v["jet"], v["shots"] = 0., v["shots"]+1
        v["spot"] = -1 if v["shots"]%2==0 else 1
    jet, clap, k = v["jet"], v["clap"], v["kick"]
    x,y,z = v["x"], v["y"], v["z"]
    side,front,post = v["side"],v["front"],v["post"]
    a = v["along"]
    raid = f.pad["raid"].held
    stage = 0 if s.calm>5 else (t if not s.drops and t<21 and act==0 else 24)
    if not s.drops and f.track and f.track.phrase and f.track.phrase.kind == "intro":
        stage = min(10.,t)
    def paint(name, mask, power):
        rgb[mask] += c[name]*power

    # A pan with a moving meniscus. Bass pushes the sauce towards one
    # handle then the other. Each low hit flings hollow bubbles up its sides.
    simmer = (.15+.85*go) * (.31 if stage<12 else .83)
    dirn = 1-2*reverse
    belly = abs(a-.31*np.sin(t*.77)*dirn)
    if act==2:
        belly = abs(abs(a)-.54)*1.6
    width = (.10+.31*low+.12*e.thump)*f.knob["boil"]
    pan = v["floor"] & (front | (side & (z>-.3) & (stage>=12)) | bool(accent))
    paint("skin", pan & (belly<width), simmer*.83)
    paint("pulp", pan & (abs(belly-width)<.075), simmer)
    vheight = y*np.where((x>0) & bool(pair),-1.,1.)
    rise = min(1.,k*1.38)
    dy = vheight+.87-1.72*(1-(1-rise)**2)
    if act==1:
        dy = abs(y)*2-1.8*rise
    if act==3:
        dy = y-.70*np.sin(t*1.62+np.sign(x)*1.57)
    thick = (.17+.16*low+.11*accent)*f.knob["boil"]
    heat = simmer*(.45+.55*min(1.,max(0.,1.6-k)))
    pots = post & (front | ((x*dirn>0) & (stage>=12)) | bool(accent))
    paint("skin",pots & (abs(dy)<thick),heat)
    paint("pulp",pots & (abs(dy-.76*thick)<.082),heat*.84)
    # A second string of bubbles follows the offbeat bass through the pot.
    trail = (y*1.4-.68*t+np.sign(z*x)*.22)%1
    paint("skin",post & (trail<.065+.095*low) & (stage>=12) & (abs(dy)>thick+.09),simmer*(.33+.35*low))

    # Searchlights break at the clap, then home in on the stain.
    aim = np.sin(.61*t)+.24*np.sin(t*1.7)
    if clap<1:
        aim = v["flip"]*(1.7*clap-.85)
    focus = min(1.,max(0.,jet-.55))*min(1.,max(0.,5-jet))
    aim += (.65*v["spot"]-aim)*focus
    beam = abs((y if act!=2 else -y)-aim*np.sign(x)*(.88-.32*(z<0)))
    lamp = max(float(raid), .32+.56*max(0.,1-clap*1.45), .72*accent)
    wide = (.12+.19*e.crack+.08*raid)*f.knob["beam"]
    rgb[post & (beam<wide) & (front|bool(pair)|raid)] = c["torch"]*(lamp*1.25)
    paint("cloth",post & front & (beam<.052),lamp*.87)
    paint("torch",side & (y>0) & (abs(z-aim)<wide+.04), lamp)
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0)>.4 else k%1
    hat = min(1.,e.air*3)*max(0.,1-abs(phase-.51)*5)
    paint("cloth", v["diag"] & (y>0), hat*.78)
    paint("torch",v["diag"] & (y<0) & ((x*z>0)==bool(reverse)),go*(.36+.48*e.crack))

    # The white collar has a V cut out. Sauce shoots across it, hits
    # the lapel, spreads radially and leaves long uneven runs down it.
    lapel = v["rim"] & (abs(x)>.13) & (abs(x)<.73)
    paint("cloth",lapel,(.16+.25*go+.39*accent)*(.10 if jet>12 else 1.))
    if jet<8:
        target = v["spot"]*.76
        centre = v["spot"]*(-.91+1.67*min(1.,jet/.78))
        spread = min(1.,max(0.,(jet-.7)*3))
        d = np.sqrt((x-centre)**2+(y-.92)**2+(z-.91)**2)
        stain = (d<.32+spread*(.45+.14*np.cos(22*x))) & (v["seed"]>.08)
        stain |= post & front & (x*target>0) & (y>1-min(1.8,jet*.48)) & (v["seed"]>.18)
        rgb[stain] = c["skin"]*min(1.,(8-jet)/3)
        paint("pulp",stain & (d<.17),.8*min(1.,8-jet))
        run = ((1-z)*1.75-jet)%1
        paint("cloth",side & (run<.24) & (jet<4),.84)
        paint("torch",side & (run<.57) & (run>.29),.85*min(1.,(8-jet)/4))
    rgb *= s.light*(.17+.83*min(1.,max(0.,s.togo/8)))

    # The picked fruit rolls on a U. Its highlight turns with each chord.
    if stage<8:
        target = -2.59+.09*np.sin(t*1.6)
    elif stage<12:
        target = -2.59+1.71*((stage-8)/4)**2
    elif stage<20:
        target = -.88+1.76*(stage-12)/8
    else:
        target = 2.48*np.sin(v["turn"]+t*(.21 if act!=3 else .38))
    v["pos"] += (target-v["pos"])*(1-np.exp(-b/.16))
    delta = v["path"]-v["pos"]
    if pair and go>.45:
        delta = abs(v["path"])-abs(v["pos"])
    hit = max(h.level*.73,np.exp(-v["chord"]/.39))
    radius = .32+.19*hit+.15*(stage>=12 and stage<20)
    fruit = abs(delta)<radius
    power = s.hero_light*(.66+.34*hit)
    rgb[abs(delta)<radius+.28] *= .035
    rgb[fruit] = c["skin"]*power
    paint("peel",fruit & (abs(delta-.56*radius*np.cos(v["turn"]*4))<.06+.065*hit),power)
    paint("leaf",(delta< -radius) & (delta> -radius-.22),.79*power)
    rgb *= min(1., .13+3*f.energy)
