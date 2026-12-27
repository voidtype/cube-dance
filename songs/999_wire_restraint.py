"""Insane. A plum mass pushes against two crossed windings of mint wire.
The voice draws them tight, one cinch per syllable, until a double buckle
splits overhead. The broken ends lash down both front posts. Next time
they tear upwards, then the two halves are peeled in opposite directions."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Insane Feat. Moon Holiday", "artist":"Flume", "bpm":188., "seconds":210}
SWATCHES = {"bruise":"#790693", "plum":"#cf0087", "wire":"#48ffbf", "glint":"#c6ffe9"}
KNOBS = {"Tension":Knob(1,.45,1.5), "Whip":Knob(1,.45,1.65)}
PADS = {"Tear":Pad("fire","wire"), "Strain":Pad("hold","plum")}


def setup(cube):
    x,y,z = cube.xyz.astype(np.float32).T/1.30
    front = (z>.75) & (cube.posts | cube.corners | (abs(x)<abs(z)))
    # Distance along each half of the front from the top clasp to the bottom one.
    u = np.where(abs(x)>abs(y), 2-y, np.where(y>0,abs(x),4-abs(x)))
    i = np.flatnonzero(front)
    body = np.flatnonzero((cube.posts & (z>0)) | (cube.corners & (z>0) & cube.diagonals))
    sides = np.flatnonzero(cube.rails & (abs(z)<abs(x)))
    return dict(score=Score(),voice=Hero("voice",307,825),front=i,u=u[i],
                x=x,y=y,z=z,body=body,sides=sides,
                wrap=np.arctan2(x,z).astype(np.float32),
                edge=(abs(x)+abs(y)>1.85) | cube.diagonals,
                tension=0.,pull=0.,low=0.,angle=0.,turn=1.,phase=0.,pitch=.4,
                spark=9., tear=99., kick=9., crack=9., start=0, order=0, pulse=0.)


def paint(rgb,i,tone,a):
    j = np.flatnonzero(a>.006)
    if len(j):
        rgb[i[j]] += tone*a[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",307,825),tension=0.,pull=0.,low=0.,angle=0.,
                 spark=9.,tear=99.,kick=9.,crack=9.,start=0,order=0,phase=0.,pulse=0.)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop:
        v.update(start=e.beats, order=s.drops, tension=0., pull=0.)
        if f.track and f.track.phrase:
            phrases = f.track.phrases
            v["order"] = max(1,sum(p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                                 for j,p in enumerate(phrases) if p.time<=(f.track.elapsed or 0)))
    n = e.beats-v["start"]
    flip = n//8%2
    fold = n//16%2
    act = (s.scene+v["order"])%3
    v["phase"] += b
    t = v["phase"]
    v["tear"] = 0. if s.drop or f.pad["Tear"].pressed else v["tear"]+b
    age = v["tear"]
    burst = min(1.,max(0.,(12-age)/4))
    loose = max(burst,s.storm*.82 if s.drops and s.drive>.45 else 0.)
    go = max(burst,s.drive)
    v["spark"] += b
    if h.note or (h.on and v["spark"]>.44 and abs(h.pitch-v["pitch"])>.18):
        v.update(spark=0.,pitch=h.pitch,turn=-v["turn"])
        v["pull"] += (.33+.36*h.pitch)*(1-2*flip)
    v["tension"] += (v["pull"]-v["tension"])*(1-np.exp(-b/.18))
    v["angle"] += b*(.094+go*.16+loose*.46)*(1-2*fold)*f.knob["Whip"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["crack"] = 0. if e.snap else v["crack"]+b
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.23))
    v["pulse"] += (h.level-v["pulse"])*(1-np.exp(-b/.32))
    k,slap,low = v["kick"],v["crack"],v["low"]
    impact = np.exp(-k/.66)
    breath = v["pulse"]
    twist = v["angle"]+v["tension"]
    taut = min(1.,e.lift+.52*breath+.19*h.held)
    strain = max(low,.9*f.pad["Strain"].held)
    # The captive leans into one sleeve, then the opposite shoulder. The two
    # wire courses wind around the body with opposite handedness.
    i = v["body"]
    x,y,z,w = v["x"][i],v["y"][i],v["z"][i],v["wrap"][i]
    lean = .48*np.sin(.55*t)+.26*impact*(1-2*flip)
    centre = x*lean+.29*np.sin(w*2+twist)+.21*(2*breath-1)
    width = .33+.41*strain+.22*impact+.20*burst
    belly = np.clip((width-abs(y-centre))*15,0,1)
    a = (y-centre*.46)*(1.17+.35*taut)*f.knob["Tension"]
    wind = w/np.pi+.23*twist
    over = a+wind+.28*loose*np.sin(4*y+twist)
    under = a-wind+.26*taut
    high = abs(over-np.rint(over))
    deep = abs(under-np.rint(under))
    depth = .83+.17*go
    # Leave a black groove on both sides of the tight wire.
    groove = (high<.139) | (deep<.106)
    skin = belly*(~groove)*depth
    paint(rgb,i,c["bruise"],skin*(.57+.34*go))
    paint(rgb,i,c["plum"],skin*(.15+.47*strain+.3*impact+.42*burst))
    strands = (high<.074) | ((deep<.055)&(belly>.1))
    paint(rgb,i,c["wire"],strands*depth*(.43+.22*go+.23*taut)*(1-.57*burst))
    paint(rgb,i,c["glint"],(high<.06)*(deep<.08)*depth*breath*.6)

    # Snare pulls the shoulder seams open toward the audience. The front
    # edge of the seam quivers on bright percussion.
    i = v["sides"]
    side = v["x"][i]*v["y"][i]>0
    dist = 1-v["z"][i]
    rip = dist-1.65*slap
    seam = (abs(rip)<.245) & ((side==bool(flip)) | (loose>.5))
    paint(rgb,i,c["wire"],seam*(.28+.43*go))
    ribs = (abs(dist-.42-.32*np.sin(t*.8+side*3))<.13+.16*low) & ((side!=bool(flip)) | (burst>.5))
    paint(rgb,i,c["plum"],ribs*(.25+.53*go))
    paint(rgb,i,c["glint"],(abs(rip)<.094)*min(.7,2*e.air))

    # The kick buckles the lower bar inwards like a bent spring.
    i,u = v["front"],v["u"]
    sign = np.sign(v["x"][i])
    bottom = 4-u
    d = bottom-(.11+.87*(1-impact))
    paint(rgb,i,c["plum"],(abs(d)<.14+.17*strain)*(.38+.45*go+.23*burst))
    paint(rgb,i,c["bruise"],(abs(d)<.32)*(.26+.43*impact))
    paint(rgb,i,c["wire"],(abs(d)<.062)*go*.58)
    # Each clasp has two shoulders and a floating tongue. When it fails,
    # peel a long length of wire off the body, with a hot cut end.
    route = u
    if loose>.05:
        if v["order"]%3==2:
            route = bottom
        elif v["order"]%3==0:
            route = np.where(sign>0,u,bottom)
    if age<2.6:
        end = .18+3.58*(1-(1-age/2.6)**2)
    else:
        wave = twist+sign*(.92 if act==1 else .26)+.55*np.sin(t*1.3)
        end = .16+.19*(1-taut)+loose*(1.76+1.51*np.cos(wave))
    length = .54+.35*breath+loose*.95
    delta = end-route
    outer = v["edge"][i]
    tail = (delta>.17)&(delta<length)&(outer | (burst>.4))
    paint(rgb,i,c["wire"],tail*loose*.58)
    paint(rgb,i,c["plum"],(abs(delta)<.46)*burst*.85)
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/8)))
    clasp = (abs(delta)<.132) | ((abs(delta)>.216)&(abs(delta)<.30))
    # Bare truss on the far side of the released end.
    rgb[i[(delta<-.31) & (delta>-.95)]] *= 1-.95*burst
    rgb[i[clasp]] *= .15
    paint(rgb,i,c["wire"],clasp*(.46+.24*breath+.29*loose)*s.hero_light)
    paint(rgb,i,c["glint"],(abs(delta)<.064)*(.4+.34*go)*s.hero_light)
    # Voice sparks run out of the clasp on alternating hands, stopped by pitch.
    reach = min(.35+2.63*v["pitch"],v["spark"]*2.3)
    spark = abs(route-.15-reach)<.16+.094*h.level
    live = max(np.exp(-v["spark"]/.75),h.level)
    paint(rgb,i,c["glint"],spark*(sign==v["turn"])*live*s.hero_light*.91)
    rgb *= min(1.,.16+3.4*f.energy)
