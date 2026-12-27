"""An ember-red dancer on a hollow log drum. His feet spring off the
buff hide on a kick, his two sticks slash down on the snare, and green
rim shots answer from the braces. He tucks into a spin over the lintel,
hangs there for an extra beat at the drop and lands on all fours. On the
second leap his shadow comes off the drum and vaults round the other side."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Drummer","artist":"Erb n Dub, Skope","bpm":174.0,"seconds":215}
SWATCHES = {"ember":"#ff1603","coal":"#b01c02","hide":"#ffaf49","rim":"#00df57","tip":"#fffae2"}
KNOBS = {"leap":Knob(1,.55,1.45),"sticks":Knob(1,.5,1.6)}
PADS = {"vault":Pad("fire","ember"),"duet":Pad("toggle","rim")}


def setup(cube):
    x,y,z = (cube.xyz.astype(np.float32)/1.3).T
    # Signed distance around the proscenium from the middle of the drum.
    face = np.flatnonzero(z>.78)
    u,v = x[face],y[face]
    scale = np.maximum(abs(u),abs(v))
    p = np.where(abs(v)>abs(u),np.where(v<0,u/scale,4*np.sign(u)-u/scale),
                 np.sign(u)*(2+v/scale))*.5
    # Two sticks use different rods of the truss, crossing while he spins.
    inner = z[face]<.96
    skin = np.flatnonzero((y<-.78)&(z>.78))
    log = np.flatnonzero((y<-.78)&(abs(x)>.78)&(z<.78))
    reply = np.flatnonzero(cube.posts & (z>.78))
    rods = np.flatnonzero(cube.rails & (abs(z)<abs(x)) & (y>0))
    corner = np.flatnonzero(cube.corners | ((abs(x)>.76)&(abs(y)>.60)&(abs(z)>.6)))
    a = np.sqrt((1-abs(x[corner]))**2+(1-abs(y[corner]))**2+(1-abs(z[corner]))**2)
    return dict(ear=Hero("drums"),score=Score(),face=face,p=p,inner=inner,
                reply=reply,height=y[reply],bank=np.sign(x[reply]),
                rods=rods,along=(1-z[rods])*.5,swing=np.sign(x[rods]),
                skin=skin,x=x[skin],hide=y[skin]>-.95,log=log,z=z[log],side=np.sign(x[log]),
                corner=corner,dist=a,lace=cube.diagonals[corner],near=z[corner]>0,
                place=(x[corner]>0).astype(int)+2*(y[corner]>0).astype(int),
                jump=99.,vault=99.,snare=9.,kick=9.,dir=1,start=0,which=0,step=0,
                calls=np.full(4,9.),turn=0.,bass=0.,clock=0.,verse=0)


def dancer(rgb,v,c,foot,side,tuck,stroke,span,colour,level):
    """Measure from the feet. Legs fold up, the arms pass the head on the upswing."""
    i = v["face"]
    d = side*v["p"]-foot
    d = np.where(d < -2,d+4,d)
    legs = .25-.16*tuck
    shoulder = legs+.28
    head = shoulder+.125
    lane = v["inner"] ^ (int(v["turn"])%2==1)
    shin = (d>0)&(d<legs)&(lane|(d>.073))
    chest = (d>=legs)&(d<shoulder)
    crown = abs(d-head)<.076
    body = shin|chest|crown
    rgb[i[body]] = colour*level
    rgb[i[abs(d-legs)<.044]] = c["hide"]*level
    rgb[i[abs(d)<.043]] = c["tip"]*level
    # The near stick strikes first. A quick response catches the other strip.
    tip = shoulder+span*np.where(lane,.28-.78*stroke,.18-.65*stroke**2)
    stick = (d>np.minimum(tip,shoulder))&(d<np.maximum(tip,shoulder))
    rgb[i[stick]] = c["hide"]*(.64+.3*stroke)*level
    rgb[i[abs(d-tip)<.042]] = c["tip"]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(jump=99.,vault=99.,snare=9.,kick=9.,step=0,start=0,verse=0,turn=0.,bass=0.)
        v["calls"][:] = 9.
    h = v["ear"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["calls"] += b
    for key in ("kick","snare","jump","vault"):
        v[key] += b
    if s.drop:
        v.update(verse=s.drops,start=e.beats,vault=0.,dir=1,step=0)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["verse"] = max(s.drops,sum(p.kind=="chorus" and (i==0 or ps[i-1].kind!="chorus")
                                      for i,p in enumerate(ps) if p.time <= (f.track.elapsed or 0)))
        v["calls"][:] = .06
    if f.pad["vault"].pressed:
        v["vault"] = 0.
    n = e.beats-v["start"]
    act = n//32%3
    chorus = max(0.,min(1.,(11-s.since)/2))
    go = max(chorus,s.drive)
    duet = (v["verse"]>=2 and n//16%2==0 and go>.4) or f.pad["duet"].active
    # A call on one corner, an answer across the drum. Change the pairing
    # every eight beats. The audience can see the roll on the crossed lacing.
    if e.snap:
        v["snare"] = 0.
        v["which"] = (v["which"]+1)%4
        j = ((0,3,1,2),(2,3,0,1),(1,3,2,0))[act][v["which"]]
        v["calls"][j] = 0.
        if go>.4:
            v["calls"][j^(3 if n//8%2 else 1)] = -.10
    if e.kick:
        v["kick"] = 0.
        if v["jump"]>.57:
            v["jump"] = 0.
            v["step"] += 1
            if v["step"]%(1 if act==2 else 2)==0:
                v["dir"] *= -1
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.14))
    bass = v["bass"]
    v["turn"] += b*(.28+go*.9+e.crack)
    # The last four beats carry him up. Freeze across the first beat,
    # accelerate down the opposite upright, then rebound off the hide.
    t = v["vault"]
    jump = min(1.,v["jump"]/(.90 if n//8%2 else 1.24))
    arch = 4*jump*(1-jump)
    foot = .11+.13*bass+arch*(.28+.49*go)*f.knob["leap"]
    tuck = arch*.68
    side = v["dir"]
    land = max(0,1-abs(t-1.76)*2.6)
    if 0<s.togo<4:
        q = 1-s.togo/4
        foot,side,tuck = .22+1.52*q*(2-q),1,q
    elif t<1.76:
        q = max(0.,(t-1)/.76)
        foot,side,tuck = (1.46 if duet else 1.77)*(1-q*q),-1,1-q
    elif t<2.75:
        foot = .48*4*(t-1.76)*(2.76-t)
        side = -1
    elif act==1 and go>.55 and n%8<2:
        # A travelling somersault in the second phrase.
        foot = .15+1.56*arch
        tuck = arch
    stroke = max(land,np.exp(-v["snare"]/.29),.66*e.thump)
    if t<1:
        stroke = .18
    # The drum flexes from the centre on impact. Two concentric ridges
    # part, with a dark hollow between the hide and the carved shell.
    x,i = v["x"],v["skin"]
    impact = min(v["kick"],abs(t-1.76) if t>=1.76 else 9.)
    radius = abs(x+.1*np.sin(v["clock"]*1.5))
    skin = (radius<.4+.26*bass+.17*land)&(v["hide"]|(radius<.27))
    ring = abs(radius-1.28*impact)
    rpm = max(0.,1-impact)
    rgb[i[skin]] = c["hide"]*(.37+.32*bass+.29*e.thump)
    rgb[i[ring<.19]] += c["ember"]*rpm
    rgb[i[ring<.064]] += c["tip"]*rpm*.87
    rgb[i[(radius>.71)&(radius<.82)]] = c["rim"]*(.5+.4*bass)
    z,j = v["z"],v["log"]
    depth = .76-z
    carving = np.sin(depth*15+v["side"]*v["turn"]*2)>.06
    rgb[j[carving & (depth<.36+1.1*bass)]] = c["coal"]*(.55+.45*go)
    rgb[j[abs(depth-1.75*impact)<.21]] = c["hide"]*rpm*(.28+.55*go)
    # Diagonal bindings between the two drum rims. Kick pushes the rings
    # apart and the bass tightens the alternating turns of the cord.
    binding = np.abs(np.sin(11*depth+v["side"]*bass*2.1))<.39+.17*go
    rgb[j[binding & ~carving]] = c["rim"]*(.23+.21*go)
    k,u = v["rods"],v["along"]
    tap = abs(u-.13-.78*v["snare"])
    knots = abs(np.sin(u*17+v["swing"]*v["clock"]*.78))<.31+.18*bass
    rgb[k[knots & (u<.44+.41*go)]] = c["coal"]*(.35+.43*go)
    rgb[k[tap<.17]] = c["rim"]*(.33+.42*go)
    # The other side answers. Two strokes leave the head in quick succession
    # and run up the unoccupied front upright like a drum roll.
    k = v["reply"]
    lift = v["height"]+1-2.42*v["snare"]
    echo = np.minimum(abs(lift),abs(lift+.59))
    spare = (v["bank"]!=side) | (t<1.76)
    rgb[k[spare & (echo<.19+.09*go)]] = c["rim"]*(.43+.25*go)
    rgb[k[spare & (echo<.066)]] = c["tip"]*(.45+.19*go)
    if chorus:
        kickback = abs(v["height"]+1-2.6*impact)<.43
        rgb[k[kickback]] += c["ember"]*.72*chorus
    # Rims. A green arc expands around each struck corner, then the little
    # offbeat strokes pick out just the diagonal cords on the front.
    j = v["corner"]
    age = v["calls"][v["place"]]
    front = v["near"]
    gap = abs(v["dist"]-.12-.52*age)
    arc = (age>=0)&(age<.93)&(gap<.16+.08*go)
    glow = np.maximum(0,1-age)*np.where(front,1.,.36*go)
    rgb[j] += c["rim"]*(arc*glow)[:,None]
    rgb[j[arc & (gap<.055)&front]] += c["tip"]*.61
    cords = v["lace"]&front
    rgb[j[cords]] += c["rim"]*(.15+.55*e.air+.28*go)
    if chorus:
        rgb[j[front & ~v["lace"] & (v["dist"]<.26)]] += c["hide"]*chorus*.68
    rgb *= s.light*(.25+.75*min(1,max(0,s.togo/8)))
    level = (.72+.17*h.level+.12*chorus)*s.hero_light
    dancer(rgb,v,c,foot,side,tuck,stroke,f.knob["sticks"],c["ember"],level)
    if duet:
        dancer(rgb,v,c,foot,-side,tuck,max(land,stroke**2),f.knob["sticks"],c["rim"],level*.89)
    rgb *= min(1.,.14+3*f.energy)
