"""A time trial against yourself. The violet runner replays the last eight
beats of rose footwork. A sung pickup sends the live runner bounding ahead,
bass stretches the stride and the clap trips a split timer at the next bend.
The drop breaks the tape, the ghost falls behind and the torn chequers
fly down the side rails. Next race starts from the opposite finish line."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Better", "artist": "nimino, Manta", "bpm": 125.0, "seconds": 238}
SWATCHES = {"rose": "#ff0067", "spike": "#ffd5ee", "ghost": "#6335ff",
            "split": "#c093ff", "lane": "#82104e"}
KNOBS = {"stride": Knob(1.,.45,1.6), "handicap": Knob(0.,-.85,.85)}
PADS = {"sprint": Pad("fire","rose"), "photo": Pad("hold","split")}
SAMPLES = 256


def setup(cube):
    x,y,z = cube.xyz01.T
    # Clockwise distance in edge lengths, starting at the finish tape
    # halfway across the top. Each corner piece is a single timing gate.
    flat = np.abs(x-.5)<np.abs(y-.5)
    face = (cube.posts | cube.corners | (np.abs(x-.5)<np.abs(z-.5))) & (z>.5)
    track = np.where(flat,np.where(y>.5,x-.5,2.5-x),np.where(x>.5,1.5-y,2.5+y))
    gate = (x>.5).astype(int) + 2*(y>.5)
    i = np.flatnonzero(face)
    j = np.flatnonzero(cube.rails & (np.abs(x-.5)>np.abs(z-.5)))
    outer = (z>.97) | (np.abs(x-.5)>.47) & (np.abs(y-.5)>.47)
    corner = np.flatnonzero(cube.corners & (z>.5))
    return dict(score=Score(), hero=Hero("voice",305,985), front=i, road=track[i],
                outer=outer[i], side=j, back=1-z[j], high=y[j]>.5, bank=gate[j],
                corner=corner, clock=gate[corner], cross=cube.diagonals[corner],
                records=np.zeros((SAMPLES,3),np.float32), ghost=np.zeros(3,np.float32),
                time=0., phase=0., stop=None, last=-1, thrust=0., kick=9., snap=9., voice=9.,
                race=99., lap=0, start=0, line=0., timer=0, low=0., echo=0.)


def add(rgb,i,colour,v):
    j = np.flatnonzero(v>.006)
    rgb[i[j]] += colour*v[j,None]


def render(f,rgb):
    v, c = f.state, f.colour
    if f.discontinuity:
        v["records"].fill(0)
        v["ghost"].fill(0)
        v.update(hero=Hero("voice",305,985), time=0., phase=0., stop=None, last=-1, thrust=0.,
                 kick=9., snap=9., voice=9., race=99., lap=0, start=0, line=0.,
                 timer=0, low=0., echo=0.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    v["time"] += dt
    v["voice"] = 0. if h.note else v["voice"]+dt
    v["kick"] = 0. if e.kick else v["kick"]+dt
    v["snap"] = 0. if e.snap else v["snap"]+dt
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-dt/.13))
    if s.drop or f.pad["sprint"].pressed:
        v.update(race=0., lap=v["lap"]+1, start=e.beats, phase=0., thrust=.48)
        if s.drop and f.track and getattr(f.track,"phrases",None):
            v["lap"] = max(1,sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                                  for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0)+.16))
        v["line"] = (0.,2.,1.)[(v["lap"]-1)%3]
    else:
        v["race"] += dt
    a, n = v["race"], e.beats-v["start"]
    burst = min(1.,max(0.,(11-a)/3))
    drive = max(s.drive,burst)
    k, snap, bass = v["kick"], v["snap"], v["low"]
    note = np.exp(-v["voice"]/.37)
    if e.kick or h.note:
        v["thrust"] = min(.56,v["thrust"]+(.17 if e.kick else .26+.13*h.pitch))
    v["thrust"] *= np.exp(-dt/.35)
    # Save an eight-beat trace of the lead foot, heel and breath. Read
    # the old sample before replacing it, including cells between frames.
    tick = int(v["time"]*SAMPLES/8)
    if tick>v["last"]:
        v["ghost"][:] = v["records"][tick%SAMPLES]
        cells = np.arange(v["last"]+1,tick+1)%SAMPLES
        v["records"][cells] = (v["thrust"],e.thump,note)
        v["last"] = tick
    old, heel, breath = v["ghost"]
    # Starting blocks in the break. In the build the finish gets closer
    # on every step. At the gun the runner clears the line in one bound.
    way = -1 if v["lap"]==2 else 1
    if f.reverse:
        way *= -1
    pace = (.19+.31*drive+.22*drive*(n//16%2)+.40*burst)
    if f.pad["photo"].held or f.freeze:
        pace = 0.
    v["phase"] += dt*pace
    advance = v["phase"] + v["thrust"]*f.knob["stride"]
    target = 1.2+.39*np.sin(v["time"]*.59) if not v["lap"] or s.calm>6 else -1.32
    if s.togo<12:
        target *= s.togo/12
    if a<8:
        target = -1.65*min(1.,a*1.9)
    v["echo"] += (target-v["echo"])*(1-np.exp(-dt/.25))
    rival = v["phase"] + old + v["echo"] + f.knob["handicap"]
    base = v["line"]
    finish = base
    if s.togo<6:
        # Wind up at the tape, ending with both runners shoulder to shoulder.
        finish = (0.,2.,1.)[v["lap"]%3]
        if v["stop"] is None:
            goal = (finish-base)*way
            v["stop"] = goal+4*round((advance+pace*s.togo-goal)/4)
        shift = (v["stop"]-advance)*(1-max(0.,s.togo)/6)**2
        advance += shift
        rival += shift
    else:
        v["stop"] = None
    i, road = v["front"], v["road"]
    u = (road-base)*way
    if e.snap:
        v["timer"] = (3,1,0,2)[int(np.floor(base+way*advance+.5)-(way<0))%4]
    # Violet open stride, black gaps between ghost prints. A kick leaves
    # a pair of spiked soles on the two separate lanes of the truss.
    lag = (rival-u)%4
    stretch = 1.10+.34*drive+.25*heel
    holes = (lag*4.4)%1
    trail = (lag<stretch)*(holes<.61)*(.83-.38*lag/stretch)
    add(rgb,i,c["ghost"],trail*(.66+.42*drive))
    add(rgb,i,c["split"],(lag<.21+.16*breath)*(.57+.29*breath))
    gap = (advance-u)%4
    print1 = np.abs(gap-.78-.33*min(k,1.))<.16
    print2 = np.abs(gap-1.25-.31*min(k,1.))<.15
    feet = np.where(v["outer"],print1,print2)
    # The timing gate at the next bend opens on the snare. Four parallel
    # depth rails carry the split back to the judges.
    j, z = v["side"], v["back"]
    bank = v["bank"]
    split = np.abs(z-snap*1.58)
    select = (bank==v["timer"]) | ((bank==(v["timer"]^3)) & (n//8%2==1))
    add(rgb,j,c["split"],(split<.21)*select*max(0.,1-snap)*(.53+.56*drive))
    launch = np.abs(z-min(1.,k*1.65))
    add(rgb,j,c["rose"],(launch<.16)*max(0.,1-k)*drive*(v["high"]==bool(n%2)))
    g = v["corner"]
    clock = (v["clock"]==v["timer"])
    add(rgb,g,c["ghost"],clock*(v["cross"] if n//8%2 else ~v["cross"])*(.32+.64*e.crack))
    # The tape rips down the middle. The two ends are still attached to
    # the posts and stream out into the stands in opposite checker phases.
    if s.togo<16 or burst or f.pad["photo"].held:
        cloth = max(burst, e.lift, float(f.pad["photo"].held))
        squares = ((z*9+.85*a)%2<1) ^ v["high"]
        pair = v["high"]==(v["lap"]!=2)
        add(rgb,j,c["ghost"],squares*cloth*np.where(pair,.92,.56))
        add(rgb,j,c["spike"],(~squares)*pair*(z<.42)*cloth*.65)
        d = np.abs((road-finish+2)%4-2)
        # Once released, both pieces fly away, flutter and shrink.
        tear = min(1.91,.12+1.22*a) if a<8 else 0.
        strip = np.abs(d-tear)
        flag = (strip<(.45-.18*min(1.,a/2) if a<8 else .43))
        checks = ((road*8)%2<1) ^ v["outer"]
        add(rgb,i,c["ghost"],flag*(~checks)*cloth*.84)
        add(rgb,i,c["spike"],flag*checks*cloth*.95)
    rgb *= s.light*(.25+.75*min(1.,max(0.,s.togo/8)))
    # Solid live runner over the perforated replay. Lengthen the stride
    # on each sung pickup and leave a deep shadow just ahead of the nose.
    length = (.54+.49*bass+.22*drive+.31*burst)*f.knob["stride"]
    rgb[i[(gap>3.82)|(gap<length)]] *= .12
    add(rgb,i,c["rose"],(gap<length)*(.97-.55*gap/length)*s.hero_light)
    add(rgb,i,c["spike"],feet*max(0.,1-1.2*k)*drive*.79)
    nose = .115+.15*note+.105*h.level
    add(rgb,i,c["spike"],(gap<nose)*(.49+.58*note+.33*h.level)*s.hero_light)
    add(rgb,i,c["lane"],(gap>length+.075)*(gap<length+.24)*(.39+.6*drive)*s.hero_light)
    # For the instant of contact the tape lies over the runner.
    if a<.84 or 0<s.togo<3:
        contact = (1-a/.84) if a<.84 else .52
        add(rgb,i,c["split"],flag*(~checks)*contact*s.hero_light)
        add(rgb,i,c["spike"],flag*checks*contact*.87*s.hero_light)
    rgb *= min(1.,.23+3.6*f.energy)
