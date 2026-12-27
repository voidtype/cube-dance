"""Do you feel it? A vermilion needle quivers on a single ink-blue line
across the roof. The question makes the pendulum kick and the ink jumps
between the two edges of the paper. A low rumble rattles the scale.
On the drop the needle falls off the chart. Its trace races down the posts
and buckles the floor. The second shock comes up from under the floor and
two pens write against one another until the paper runs out."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Do you feel it", "artist": "Biscits", "bpm": 128.0, "seconds": 186}
SWATCHES = {"ink": "#164eff", "carbon": "#0c1c98", "blood": "#ff1704",
            "tip": "#ffb59b", "fault": "#ff3b0e"}
KNOBS = {"sensitivity": Knob(1.,.35,1.65), "paper": Knob(1.,.43,1.8)}
PADS = {"quake": Pad("fire","fault"), "jam": Pad("hold","ink")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    side = cube.rails & (abs(x)>abs(z))
    cross = cube.rails & ~side
    top = np.flatnonzero(cross & (z>0) & (y>0))
    # d is distance along either half of the chart, starting at the centre
    # of the roof. The two faces of each truss are opposite pen deflections.
    d = np.where(cube.posts,2-y,np.where(y>0,abs(x),4-abs(x)))
    upper = np.where(cube.posts,abs(x)>.89,abs(y)>.89)
    page = np.flatnonzero((cube.posts | cross) & (z>0))
    feet = np.flatnonzero(side | ((z<0)&cube.posts))
    corner = np.flatnonzero(cube.corners)
    return dict(hero=Hero("voice",305,650), score=Score(), low=Hero("bass",44,178),
                page=page,d=d[page],upper=upper[page],sign=np.sign(x[page]),
                tick=(np.abs(d[page]*5-np.rint(d[page]*5))<.11),
                top=top, across=x[top], foot=feet,
                ground=np.where(side,1-z,3-abs(y))[feet], high=y[feet]>0,
                corner=corner, front=z[corner]>0, cross=cube.diagonals[corner],
                slope=x[corner]*y[corner]>0, north=y[corner]>0,
                scale=(abs(y[corner])>.97)&(~cube.diagonals[corner]),
                paper=np.zeros(512,np.float32), at=0., angle=0., speed=0., loud=0.,
                kick=9.,slap=9.,age=9.,quake=99.,start=0,passage=0,dir=1.,time=0.,pitch=.5)


def draw(rgb,i,tone,light):
    j = np.flatnonzero(light>.016)
    if j.size:
        rgb[i[j]] += light[j,None].astype(np.float32)*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",305,650), low=Hero("bass",44,178),
                 kick=9.,slap=9.,age=9.,quake=99.,start=0,passage=0,dir=1.,time=0.,
                 at=0.,angle=0.,speed=0.,loud=0.,pitch=.5)
        v["paper"].fill(0)
    h,low = v["hero"],v["low"]
    s = v["score"].follow(f,h)
    e,b = s.ear, f.dt/s.span
    low.hear(f.audio,e,f.dt,s.span)
    if s.drop:
        v["start"] = e.beats
        v["passage"] = s.drops
        if f.track and f.track.phrase:
            # Keep the floor-first reprise when cued into the second build.
            phrases = f.track.phrases
            v["passage"] = max(s.drops, sum(
                p.kind=="chorus" and (j==0 or phrases[j-1].kind!="chorus")
                for j,p in enumerate(phrases) if p.time <= (f.track.elapsed or 0.)))
    if s.drop or f.pad["quake"].pressed:
        v.update(quake=0.,speed=7.,dir=1.)
    v["time"] += b
    v["quake"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    v["age"] += b
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.18 and v["age"]>.32):
        v["dir"] *= -1
        v.update(age=0.,pitch=h.pitch)
        v["speed"] = v["dir"]*(2.7+3.2*h.pitch)
    age, k, a, t = v["age"],v["kick"],v["slap"],v["time"]
    n = e.beats-v["start"]
    second = v["passage"]>=2
    swap = n//8%2
    fold = n//16%2
    act = (s.scene+int(second))%3
    burst = max(0.,min(1.,(11-v["quake"])/3))
    drive = max(s.drive,burst)
    if s.drops and f.track and f.track.phrase and f.track.phrase.kind=="chorus":
        drive = max(drive,.78*e.drive)
    loose = max(burst,drive*min(1.,1.47*s.storm) if s.drops else 0.,.64*drive if second else 0.)
    v["loud"] += (.58*low.level+.42*e.rumble-v["loud"])*(1-np.exp(-b/.1))
    bass = v["loud"]
    note = max(h.level,np.exp(-age/.38))
    # Damped pen. The stylus moves in small steps even at low frame rates.
    goal = .46*(2*v["pitch"]-1)*h.level+.10*(e.crack-e.thump)*drive
    for _ in range(1+int(b*19)):
        step = b/(1+int(b*19))
        v["speed"] += ((goal-v["angle"])*65-6.4*v["speed"])*step
        v["angle"] += v["speed"]*step
    pos = np.clip(v["angle"]*f.knob["sensitivity"],-.74,.74)
    # Roll the paper past the fixed drum. Store actual signed excursions,
    # including the short upward stroke of the clap and the low recoil.
    last = int(v["at"])
    if not f.pad["jam"].held:
        v["at"] += b*64*f.knob["paper"]
    now = int(v["at"])
    tremor = (.66*e.crack-.78*e.thump+.24*bass*np.sin(12*t))*drive
    v["paper"][np.arange(last+1,now+1)%512] = np.clip(pos+tremor,-1.,1.)
    v["at"] %= 512
    i,d,side = v["page"],v["d"],v["sign"]
    dist = 4-d if second else d
    lag = (dist*95 + side*(24 if swap else 0)).astype(int)
    mark = v["paper"][(now-lag)%512]
    if fold:
        mark = np.where(side>0,-mark,mark)
    stroke = v["upper"]==(mark>0)
    vertical = (d>1)&(d<3)
    # The scale and the line at zero. During the question a few ticks
    # turn red outwards from the top, leaving the rest of the page blank.
    line = (d<1)&v["upper"] & (abs(d*side-pos)>.24)
    draw(rgb,i,c["ink"],line*(.68-.43*loose))
    reach = .93+1.45*note+.76*drive
    draw(rgb,i,c["ink"],v["tick"]*(d<reach)*(.38+.31*bass))
    teeth = (abs(mark)>.16)*(d<reach)*stroke*(~line)
    draw(rgb,i,c["blood"],teeth*(.48+.51*abs(mark))*(1-.57*loose))
    # The torn page. Ink advances a whole side each half-beat then the
    # two posts run the same event with different delays.
    q = v["quake"]
    fall = min(4.4,.44+q*2.36)
    tape = (dist<fall) & (abs(mark)>.113)
    ink = (stroke | (abs(mark)>.63)) & tape
    draw(rgb,i,c["blood"],ink*loose*(.59+.35*bass))
    if burst:
        shock = abs(dist-fall)
        draw(rgb,i,c["tip"],(shock<.17)*burst*.86)
        draw(rgb,i,c["fault"],(shock<.53)*burst*.79)
    # Kick breaks the ground line in two. The halves ricochet up the
    # uprights. The bass spreads the following blue compression band.
    if k<1.32:
        travel = 4-2.57*min(1.,k)**.72
        delta = abs(d-travel)
        draw(rgb,i,c["fault"],(delta<.24+.21*bass)*drive*min(1.,1.32-k))
        draw(rgb,i,c["tip"],(delta<.093)*drive*.62)
    centre = 2+.69*(2*bass-1)*(side if act==1 else 1)
    if act==2:
        centre += .22*np.sin(t*2.2)
    depth = abs(d-centre)
    draw(rgb,i,c["ink"],vertical*(depth<.11+.31*bass)*drive*(.44+.35*bass)*(~ink | (loose<.25)))
    # Two quick offsets on the paper, one half a grid line apart.
    if a<1.2:
        slip = abs(d-.33-min(1.,a)*1.95)
        draw(rgb,i,c["ink"],(slip<.26)*(.28+.63*drive)*(1.2-a))
        draw(rgb,i,c["tip"],(slip<.08)*drive*.58)
    # Return waves along the depth rails echo the original deflection.
    j,g = v["foot"],v["ground"]
    echo = v["paper"][(now-((g+1.1)*83).astype(int))%512]
    half = v["high"]==bool(swap)
    draw(rgb,j,c["carbon"],(abs(echo)>.31)*half*(.47+.47*drive))
    draw(rgb,j,c["blood"],(abs(echo)>.46)*(~half)*loose*.67)
    shock = abs(g-(2.94-2.65*min(1.,k)))
    draw(rgb,j,c["ink"],(shock<.22+.11*bass)*drive*max(0.,1.19-k))
    phase = f.audio.beat if getattr(f.audio,"beat_confidence",0.)>.4 else k%1
    hat = min(1.,e.air*4)*max(0.,1-abs(phase-.50)*5)
    draw(rgb,j,c["tip"],v["high"]*(abs(g-.85)<.24)*hat*.75)
    # A tear across the corner paper as the pen crosses a seam.
    j = v["corner"]
    shear = v["front"] & (v["slope"]==bool(n%2)) & v["scale"]
    draw(rgb,j,c["ink"],shear*(.25+.58*drive))
    draw(rgb,j,c["blood"],v["front"]*v["scale"]*(v["north"]==bool(swap))*loose*.82)
    if burst:
        draw(rgb,j,c["fault"],v["cross"]*burst*.8*(v["north"]!=second))
    rgb *= s.light*(.22+.78*max(0.,min(1.,s.togo/8)))
    # The needle itself shivers above the zero line. Follow the torn
    # end in flight, then let the second stylus answer across the floor.
    if second and burst:
        # The inverted chart has its zero line on the floor.
        draw(rgb,i,c["blood"],(d>3)*v["upper"]*burst*.85)
    if q<1.63:
        gap = abs(dist-fall)
        draw(rgb,i,c["tip"],(gap<.23)*s.hero_light)
    else:
        j = v["top"]
        gap = abs(v["across"]-pos)
        rgb[j[gap<.225+.12*note]] *= .12
        draw(rgb,j,c["blood"],(gap<.10+.13*note)*s.hero_light)
        draw(rgb,j,c["tip"],(gap<.04+.045*note)*(.48+.51*note)*s.hero_light)
        if second:
            draw(rgb,i,c["tip"],(abs((4-d)*side+pos)<.14)*note*s.hero_light)
    rgb *= min(1.,.16+3.6*f.energy)
