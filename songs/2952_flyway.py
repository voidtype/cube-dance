"""Turn Down the Lights. Two searchlights catch a flock in their glare.
Each vocal attack takes a notch out of the beams and frees a silver bird.
The switch kills both lamps. In the dark a river of russet wings crosses
the tower, lifting on the kick, banking sharply on the snare. The second
migration comes in from the other side and splits around the bass shadow."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Turn Down the Lights", "artist": "Benny Page", "bpm": 175.0, "seconds": 348}
SWATCHES = {"arc": "#399cff", "silver": "#caf6ff", "night": "#132d9f",
            "russet": "#e3390b", "breast": "#ff9c41", "quill": "#ffdeab"}
KNOBS = {"span": Knob(1., .5, 1.45), "wind": Knob(1., .4, 1.8)}
PADS = {"release": Pad("fire", "quill"), "blackout": Pad("hold", "russet")}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz/1.3).astype('f').T
    post = np.flatnonzero(cube.posts & (z>0))
    floor = np.flatnonzero(cube.rails & (y<0) & (z>-.38))
    roof = np.flatnonzero(cube.rails & (y>0) & (z>-.42))
    # Crosswind changes with depth. Each pass through a truss has a
    # leading rod, two wingtips and a cross-brace at the turn.
    skin = np.flatnonzero((z>-.58) | cube.posts)
    outer = (abs(x)+abs(z)>1.82) & cube.posts
    high = abs(y)>.91
    wing = np.where(cube.posts,outer,high).astype('f')-.5
    return dict(score=Score(), voice=Hero("voice",450,1340), post=post, roof=roof,
                floor=floor, x=x,y=y,z=z, skin=skin, wing=wing[skin], fleck=a.grain,
                trim=np.flatnonzero(cube.corners & (z>0)), diag=cube.diagonals,
                lane=a.lane.astype('f'), u=np.minimum(abs(x),abs(z)), t=0.,
                tick=0., height=1., step=0, kick=9., slap=9., call=9., flap=0.,
                turn=1, start=0, flock=0., travel=0., switch=99., way=1, pitch=.5)


def paint(rgb,i,tone,power):
    j = np.flatnonzero(power>.01)
    if j.size:
        rgb[i[j]] += tone*power[j,None].astype('f')


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(voice=Hero("voice",450,1340),t=0.,tick=0.,height=1.,step=0,kick=9.,
                 slap=9.,call=9.,flap=0.,turn=1,start=0,flock=0.,travel=0.,switch=99.,way=1)
    h = v["voice"]
    s = v["score"].follow(f,h)
    e, b = s.ear,f.dt/s.span
    v["t"] += b
    v["switch"] += b
    if s.drop:
        index = s.drops
        if f.track and f.track.phrase:
            index = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
        v.update(start=e.beats,switch=0.,travel=0.,flock=1.,step=0,way=1 if index%2 else -1)
    count = e.beats-v["start"]
    age = v["switch"]
    act = s.scene%4
    boom = np.clip((12-age)/4,0,1)
    go = max(boom,s.drive)
    free = f.pad["blackout"].held or (s.drops>0 and (age<20 or
            (age<279 and s.calm<7 and s.togo>24)))
    v["flock"] += (float(free)-v["flock"])*(1-np.exp(-b/(.22 if free else 3.)))
    flock = v["flock"]
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["slap"] = 0. if e.snap else v["slap"]+b
    if e.snap:
        v["turn"] *= -1
    v["call"] += b
    if h.note or f.pad["release"].pressed:
        v["call"],v["pitch"] = 0.,h.pitch
        v["step"] = (v["step"]+1)%6
        v["flap"] = 1.
    v["flap"] *= np.exp(-b/.54)
    t,k,slap,call = v["t"],v["kick"],v["slap"],v["call"]
    # After six calls the lamps hunt back up. The last build pins the
    # shutters down, so the flock can get clear of the searchlights.
    aim = (1-.116*v["step"])*(1-.78*e.lift**2)
    v["height"] += (aim-v["height"])*(1-np.exp(-b/(.13 if aim<v["height"] else 1.4)))
    v["tick"] += b*(.32+.23*go+.24*e.air)
    if flock<.99:
        i = v["post"]
        x,y = v["x"][i],v["y"][i]
        top = -.66+1.65*v["height"]+.16*e.thump+.16*x*np.sin(.42*t)
        if count//16%2:
            top += .18*x*v["flap"]
        beam = (y<top) & (y>-.79)
        focus = (abs(x)>.9) if act in (0,3) else (v["z"][i]>.9)
        trapped = np.sin(7.4*y+6.28*v["tick"]*np.sign(x)+11*v["lane"][i])
        glint = (trapped>.12) & (v["fleck"][i]>.61)
        light = (1-flock)*(.68+.26*go)
        paint(rgb,i,c["arc"],beam*light*(.47+.44*focus))
        paint(rgb,i,c["silver"],beam*(glint | (focus & (trapped>.65)))*light)
        paint(rgb,i,c["silver"],(abs(y-top)<.111)*light)
        # The clap swivels the two mirror heads to let silver flecks spill out.
        i = v["roof"]
        across = v["x"][i]*v["turn"]
        lens = abs(across+.76-min(1.,slap*1.37)*1.55)
        paint(rgb,i,c["arc"],(lens<.32)*max(0.,1-slap)*light*(v["z"][i]>0))
        dots = np.sin(14*across+5*v["tick"]+v["lane"][i]*7)
        paint(rgb,i,c["silver"],(dots>.43)*(v["fleck"][i]>.64)*light*(.44+e.air))
        # Bass opens the lamp housings. Kick fires from both sockets.
        i = v["floor"]
        d = v["u"][i]
        socket = abs(d-.56)<.106+.21*e.rumble
        paint(rgb,i,c["night"],socket*light)
        paint(rgb,i,c["arc"],(abs(d-.79+1.28*k)<.23)*light*(.35+.56*go))
        i = v["trim"]
        paint(rgb,i,c["arc"],v["diag"][i]*(v["y"][i]<0)*light*(.53+.4*e.rumble))
    if flock>.01:
        # A tilted flight path through three axes prevents a broadside
        # flash. The rear birds lag just enough to see the line turning.
        i = v["skin"]
        x,y,z = v["x"][i]*v["way"],v["y"][i],v["z"][i]
        v["travel"] += b*(.24+.24*go+.15*e.rumble)*f.knob["wind"]
        bank = .19*v["turn"]*e.crack
        along = x+(.68+bank)*(1-y)+.54*(1-z)
        if act==1:
            along = x+.82*abs(y-.19)+.58*(1-z)
        elif act==2:
            along = .8*x+.93*(1+y)+.58*(1-z)
        elif act==3:
            along += .34*np.sin(2.35*y+.42*t)
        if v["way"]<0:
            along += .34*abs(y+.3*x)*(-1 if count//16%2 else 1)
        # Each V closes at the top of a wingbeat, then fans open.
        lift = np.sin(3.14*t+2.3*y+.78*x)+.74*e.thump
        spread = (.17+.12*lift+.16*v["flap"])*f.knob["span"]
        phase = (along-v["travel"]+spread*v["wing"])*(.97 if count//8%2 else 1.19)
        off = phase-np.rint(phase)
        breadth = .093+.054*e.rumble+.046*boom
        field = np.where(z>.71,1.,np.where(z<-.65,.32,.59))*flock
        # A shadow parts the river on every low note.
        hollow = abs(y+.37*np.sin(x*2.3+t*.7))<.27*e.rumble
        field *= np.where(hollow,.08,1.)
        feather = np.clip((breadth-abs(off))*33,0,1)
        paint(rgb,i,c["russet"],feather*field*(.93+.21*boom))
        paint(rgb,i,c["breast"],(abs(off-.03)<.052)*field*(.6+.26*e.air))
        if k<1.1:
            # Kick lifts the flock off the lowest rail in one stroke.
            up = abs(y+.84-2.08*k+.38*x)
            paint(rgb,i,c["breast"],(up<.22)*field*go*(1-.56*k))
        if slap<1:
            fan = abs(x*v["turn"]+.76-1.82*slap+.36*y)
            paint(rgb,i,c["quill"],(fan<.19)*field*go*(1-slap))
    rgb *= s.light*(.13+.87*min(1.,max(0.,s.togo/9)))
    # Each syllable releases one pair of silver wingtips, russet in
    # flight. They split in opposite directions at the front beam.
    if call<1.8:
        i = v["skin"]
        x,y,z = v["x"][i],v["y"][i],v["z"][i]
        d = np.where(v["step"]%2,1-x,x+1)+.82*(1-y)
        fly = abs(d-.19-(1.22+v["pitch"])*call)
        wing = abs(fly-.16*(1+np.sin(7*call)))<.125
        tone = c["silver"]*(1-flock)+c["quill"]*flock
        paint(rgb,i,tone,wing*(z>.72)*max(0.,1-.52*call)*s.hero_light)
    if flock>.04:
        # Each front corner is a crossed truss. Mask half the X on
        # both front diagonals to draw a bird with two hinged wings.
        i = v["trim"]
        x,y = v["x"][i]*v["way"],v["y"][i]
        upstroke = np.sin(np.pi*t-1.4*np.sign(x)+.86*np.sign(y)) + .63*v["flap"]
        above = (y-.9*np.sign(y))>0
        wings = v["diag"][i] & (above==(upstroke>0))
        bank = (x*y>0)==(v["turn"]>0)
        rgb[i] *= 1-.94*flock
        light = flock*s.hero_light*(.28+.72*min(1.,max(0.,s.togo/7)))
        paint(rgb,i,c["breast"],wings*(.83+.27*boom)*light)
        paint(rgb,i,c["quill"],wings*bank*(.36+.53*v["flap"])*light)
        paint(rgb,i,c["russet"],(~v["diag"][i])*bank*boom*.48*light)
    rgb *= min(1.,.22+3.2*f.energy)
