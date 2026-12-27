"""500 Days of Summer in a little flip calendar beneath a tree. Each clear
note turns a cream page and jumps to another day, the tree growing or losing
its crown in reply. Its branches fork at the front joint. The kick shakes
the trunk and a snare scatters cut-paper leaves down the opposite post.
At the chorus the pages fan out across the frame, then catch on day one
with a single copper leaf. When the bass returns the tree changes sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score, Place

API = 1
SONG = {"title": "500 Days Of Summer", "artist": "Netsky", "bpm": 172.98, "seconds": 247}
SWATCHES = {"paper": "#fff1b3", "sun": "#ffbd00", "mint": "#59ff86", "sky": "#189cfe",
            "copper": "#fd6012", "pencil": "#767898"}
KNOBS = {"foliage": Knob(1.,.45,1.45), "breeze": Knob(1.,.3,2.2)}
PADS = {"turn page": Pad("fire","paper"), "autumn": Pad("hold","copper")}


def setup(cube):
    g = Place(cube)
    x,y,z = cube.xyz.T/1.3
    # Three branches of one tree emerge at the junction. Work out
    # their distance from the fork, preserving the individual twigs.
    trees = []
    for sign in (-1,1):
        crown = np.flatnonzero((y>.76)&((z>.76)|(x*sign>.76)) | (cube.posts & (x*sign>0)&(z>0)))
        d = np.sqrt((x[crown]-sign*.91)**2+(z[crown]-.91)**2+(y[crown]-.91)**2)
        twigs = g.lane[crown].astype(np.float32)
        trees.append((crown,d,twigs,cube.posts[crown],z[crown]>.76))
    p = np.flatnonzero(cube.posts&(z>0))
    foot = cube.paths[1]
    shade = np.concatenate((cube.paths[8],cube.paths[10],cube.paths[2]))
    joint = np.flatnonzero(cube.corners&(z>0))
    return dict(hero=Hero("lead",288,860),score=Score(),trees=trees,p=p,
                left=x[p]<0,u=(y[p]+.78)/1.56,outer=abs(x[p])>.91,lane=g.lane[p].astype(np.float32),
                foot=foot,x=x[foot]/.78,high=y[foot]>-.91,shade=shade,
                path=np.where(y[shade]>0,x[shade],z[shade])/.78,
                shadow=y[shade]>0,joint=joint,
                west=x[joint]<0,high_j=y[joint]>0,day=1,leaf=.32,wind=0.,flip=9.,
                snap=9.,kick=9.,page=0.,aim=0.,pitch=.5,count=0,
                shower=99.,returning=False,rest=0.,tree=0,fill=0.,summer=0.)


def render(f,rgb):
    a,c = f.state,f.colour
    if f.discontinuity:
        a.update(hero=Hero("lead",288,860),kick=9.,snap=9.,flip=9.,day=1,
                 shower=99.,returning=False,rest=0.,tree=0,count=0,summer=0.)
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    a["shower"] += b
    a["flip"] += b
    a["kick"] = 0. if e.kick else a["kick"]+b
    a["snap"] = 0. if e.snap else a["snap"]+b
    # The long instrumental after the chorus has its own quiet interlude.
    # Let a sustained return of the drums replant the tree on the other side.
    if e.drive<.38:
        a["rest"] += b
    elif e.drive>.72:
        a["rest"] = 0.
    if a["rest"]>14 and a["shower"]>48 and s.drops:
        a["returning"] = True
    if s.drop or (a["returning"] and e.drive>.77 and (e.beat or e.kick)):
        a.update(shower=0.,rest=0.,returning=False,summer=a["summer"]+1,
                 kick=0.,snap=0.,tree=int(a["summer"]%2))
    age = a["shower"]
    deal = min(1.,max(0.,(9.5-age)/1.5))
    reset = 9.5<=age<12
    go = max(deal,s.drive)
    act = (s.scene+int(a["summer"]))%4
    mirror = e.beats//8%2
    a["wind"] += b*f.knob["breeze"]*(.29+.43*go+.42*e.air)
    wind = a["wind"]
    # Five hundred days out of order. The folded edge disappears edge-on
    # halfway through a flip. A held tone leaves a single card face up.
    note = h.note or (h.on and abs(h.pitch-a["pitch"])>.2 and a["flip"]>.32)
    if note or f.pad["turn page"].pressed or (deal and e.beat):
        a["count"] += 1
        a["pitch"] = h.pitch
        step = (199,-328,87,281,-146,54,-240)[a["count"]%7]
        day = (a["day"]-1+step+int(45*h.pitch))%500+1
        a.update(day=day,aim=.55*(day/250.-1),flip=0.)
    if reset:
        a.update(day=1,aim=0.)
    a["page"] += (a["aim"]-a["page"])*(1-np.exp(-b/.14))
    autumn = f.pad["autumn"].held or reset
    day = a["day"]
    season = (day//83)%4
    reach = 1. if deal else .12 if autumn else (.28,.68,1.,.54)[season]
    a["leaf"] += (reach-a["leaf"])*(1-np.exp(-b/.55))
    a["fill"] += (e.rumble-a["fill"])*(1-np.exp(-b/.18))
    low = a["fill"]
    leaf = a["leaf"]
    shoot = np.exp(-a["flip"]/.47)
    paint = c["copper"] if autumn else (c["pencil"],c["mint"],c["sun"],c["copper"])[season]
    # The tree grows outward from one joint. Separate arcs of leaves
    # open along the three forks, then break into small scraps in winter.
    tree = a["tree"]
    for j,(i,d,twig,post,front) in enumerate(a["trees"]):
        other = j!=tree
        if other and not deal and (go<.52 or act in (0,3) or reset):
            continue
        span = (.35+1.02*leaf+.38*low+.17*shoot)*f.knob["foliage"]
        if other:
            span *= .55+.4*deal
        wave = .074*np.sin(3.8*d+wind+twig*4)+.14*e.crack
        bud = (d+wave)*2.6+twig*.24
        petals = abs(bud-np.rint(bud))
        crown = (d<span+.1*twig)&(petals<.21+.09*low+.04*deal)
        crown |= (d<.17+.17*leaf+.07*shoot)&(twig<.86)
        if autumn:
            crown = (abs(d-.28)<.12)&front&~post
        edge = (petals<.055)&crown&~post
        colour = c["sky"] if other else c["mint"] if deal else paint
        weight = (.48+.28*go+.22*low+.17*shoot)*(.66+.34*front)
        if deal:
            weight *= np.where(post,.4,np.where(d>.94,.12,1.))
        rgb[i] += colour*(crown*weight)[:,None]
        rgb[i] += c["sun"]*(edge*(.23+.29*e.air+.12*deal))[:,None]
    # A slim graphite trunk and rings of sap punched up it by each kick.
    p,u = a["p"],a["u"]
    trunk = a["left"]==(tree==0)
    sap = u-min(1.4,a["kick"]*1.65)
    stroke = trunk&a["outer"]
    rgb[p] += c["pencil"]*(stroke*(.41+.26*low))[:,None]
    bolt = (abs(sap)<.15+.1*low)*max(0.,1-a["kick"])*(.6+.4*go)
    rgb[p] += c["sun"]*(bolt*(trunk | (go>.63)))[:,None]
    # A clap turns loose a handful of leaves. They do not fall in step.
    r = u+.66*a["snap"]+.16*a["lane"]
    down = abs(r-1.07)
    fall = (down<.14+.12*low)*max(0.,1-a["snap"]*.49)
    drift = u*(2.7+mirror)+wind*.39+.31*a["lane"]
    loose = abs(drift-np.rint(drift))<.09+.056*low
    rgb[p] += c["sky"]*((~trunk)*loose*(.41+.46*go))[:,None]
    rgb[p] += c["paper"]*((~trunk)*fall)[:,None]
    # A blue shadow on the ground shivers with the bass.
    q = a["path"]
    x = q*1.36+.31*np.sin(wind+.8*q)+.42*low
    pool = (abs(x-np.rint(x))<.085+.065*low)
    rgb[a["shade"]] += c["sky"]*(pool*(.22+.45*go)*(~a["shadow"] | (go>.5)))[:,None]
    # The entire stack comes off the binding and fans into three colours.
    if deal:
        for i,q in ((p,u),(a["shade"],a["path"]*.5)):
            offset = a["lane"]*.19 if i is p else 0.
            v = q*3.35+offset+age*(1. if a["summer"]==1 else -1.)
            edges = v-np.floor(v)
            # Coloured pages obscure the foliage while they are airborne.
            rgb[i] *= (1-deal*np.where((edges<.28)|(edges>.69),.94,.43))[:,None]
            rgb[i] += c["sun"]*((edges<.28)*deal)[:,None]
            rgb[i] += c["sky"]*((edges>.69)*deal*.98)[:,None]
    joint = (a["west"]==(tree==0))&~a["high_j"]
    rgb[a["joint"]] += c["copper"]*(joint*(.29+.64*e.thump))[:,None]
    rgb *= s.light*(.12+.88*min(1.,max(0.,s.togo/9)))
    # Calendar on the front sill. Its binding is above, its date is
    # one to five black notches along the bottom. Day one has one notch.
    x = a["x"]
    flip = min(1.,a["flip"]*2.4)
    width = .095+.29*abs(np.cos(np.pi*flip))+.065*h.level
    rel = (x-a["page"])/width
    page = abs(rel)<1.
    cuts = 1+(day-1)%5
    mark = rel*cuts*.5+.5*(cuts%2==0)
    holes = abs(mark-np.rint(mark))<.14
    sheet = page & ~(holes & ~a["high"])
    rgb[a["foot"]] = c["paper"]*(sheet*(.58+.35*shoot+.21*h.level)*s.hero_light)[:,None]
    rim = (page&a["high"]) | ((abs(rel)>1.06)&(abs(rel)<1.21))
    rgb[a["foot"][rim]] = (c["copper"] if day==1 else c["sun"])*s.hero_light
    rgb *= min(1.,f.energy*4)
