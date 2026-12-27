"""Four striped border gates hinge round the front. Every vocal jab waves a white courier through
one more checkpoint, to the thump of a passport stamp. In the lull he's stranded under a lamp.
The drop smashes the poles into the distance. Four searchlights scissor across his footprints,
missing by a whisker. The next escape sends a decoy back through the cordon in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "International - Dimension Remix", "artist": "Chase & Status, Dimension", "bpm": 174.0, "seconds": 272}
SWATCHES = {"paint":"#ff1006", "stripe":"#ffceb0", "pass":"#f4ffff", "jade":"#00ee80",
            "ochre":"#ffad00", "blue":"#20bbff", "rose":"#ff2161"}
KNOBS = {"stride": Knob(1., .45, 1.7), "beam": Knob(1., .55, 1.55)}
PADS = {"run": Pad("fire", "pass"), "decoy": Pad("hold", "blue")}
LAMPS = ("jade", "ochre", "blue", "rose")


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Front and back squares share a coordinate. Integers fall exactly on hinges.
    r = np.maximum(abs(x),abs(y))
    u,v = x/r,y/r
    p = np.where(-v>=abs(u),1+u,np.where(u>=abs(v),3+v,np.where(v>=abs(u),5-u,7-v)))*.5
    face = cube.corners | (cube.edges & (np.minimum(abs(x),abs(y))<abs(z)))
    rim, road = np.flatnonzero(face),np.flatnonzero(~face)
    return dict(score=Score(), hero=Hero("voice",350,930), rim=rim, p=p[rim], front=z[rim]>0,
                sector=np.rint(p[rim]).astype(int)%4, brace=cube.diagonals[rim],
                road=road, depth=(1-z[road])*.5, gate=np.rint(p[road]).astype(int)%4,
                time=0., step=0., runner=0., print=0., shout=9., kick=9., snap=9.,
                start=0, count=0, chase=0., low=0., way=1)


def delta(x):
    return x-4*np.rint(x*.25)


def draw(rgb, idx, paint, light):
    j = np.flatnonzero(light>.012)
    rgb[idx[j]] += paint * light[j,None]


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",350,930),step=0.,runner=0.,print=0.,shout=9.,kick=9.,snap=9.,
                  time=0.,start=0,count=0,chase=0.,low=0.,way=1)
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["time"] += b
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+b
    st["snap"] = 0. if e.snap or s.drop else st["snap"]+b
    st["shout"] += b
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.16))
    if s.drop:
        st.update(start=e.beats,way=1 if s.drops%2 else -1,chase=1.,runner=0.,step=0.,print=0.)
    n = e.beats-st["start"]
    act = (s.scene+s.drops)%4
    burst = min(1.,max(0.,(11-s.since)/3))
    drive = max(s.drive,burst)
    chase = s.drops>0 and (s.storm>.57 or s.since<16) and s.calm<5
    st["chase"] += (float(chase)-st["chase"])*(1-np.exp(-b/.7))
    hunt,low = st["chase"],st["low"]
    way = st["way"]
    # At a closed border he waits for permission. Once through, he never stops.
    if h.note or f.pad["run"].pressed or s.drop:
        st["shout"] = 0.
        st["count"] += 1
        st["step"] = round(st["step"])+way
    elif e.beat and st["shout"]>2 and drive>.5 and n%2==0:
        st["step"] += way
    if chase:
        st["step"] = st["runner"]
        st["runner"] += way*b*f.knob["stride"]*(.29+.28*low+.48*np.exp(-st["shout"]/.28))
    else:
        st["runner"] += (st["step"]-st["runner"])*(1-np.exp(-b*f.knob["stride"]/.32))
    run = st["runner"]
    st["print"] += (run-st["print"])*(1-np.exp(-b/.62))
    k,snap = st["kick"],st["snap"]
    i,p,front = st["rim"],st["p"],st["front"]
    home = st["sector"]
    hinge = delta(p-home)
    scale = (front | ((home==n//4%4) & (hunt>.3)))*np.where(front,1.,.48*drive).astype(np.float32)
    # The red bars lift one at a time. Their ends transfer to the next side of the hinge.
    signed = hinge*way
    gate = (home-round(st["step"]))%4
    lift = np.clip(1.3-st["shout"]*1.25,0,1)*(gate==0)
    away = np.abs(signed+.09-.31*lift-.14*e.thump*drive+.075*np.sin(.85*st['time']+home))
    mark = (np.floor((signed+.48)*10).astype(int)%2==0)
    length = .20+.059*drive+.052*low+.043*(gate==0)
    bar = (away<length)*(abs(hinge)>.084)*(1-hunt)
    if s.since<.68:
        bar = (abs(hinge)>.08)*(abs(hinge)<.49)*(1-s.since/.68)
    attended = (gate!=2) & ((gate!=1) | (drive>.42))
    power = bar*scale*(.64+.24*drive)*(attended | (s.since<.68))
    draw(rgb,i,c["paint"],power*mark)
    draw(rgb,i,c["stripe"],power*(~mark)*.66)

    # Bass expands lanterns down all three arms. Snare swings paired shutters
    # out from two opposite lamps, then the other diagonal answers.
    pair = (home+st["count"]//2+n//8)%2==0
    shutter = np.abs(abs(hinge)-(.06+.52*snap))<.117
    lamps = (abs(hinge)<.048+.083*low+.022*burst)
    for j,name in enumerate(LAMPS):
        hot = (.40+.36*(j==round(run)%4)+.16*low)*(1-.71*hunt)
        glow = lamps*hot*(1-.45*st["brace"])+shutter*pair*max(0.,1-snap)*drive
        draw(rgb,i,c[name],glow*(home==j)*scale)

    # Passport stamp on the floor, a hollow rectangle folding over both lower corners.
    stamp = abs(delta(p-.5))-(.24+.32*min(1.,k*2))
    draw(rgb,i,c["rose"],(abs(stamp)<.17)*scale*max(0.,1-k)*drive)
    j,d,g = st["road"],st["depth"],st["gate"]
    ink = np.clip((.17+.31*low+.15*e.thump-d)*24,0,1)
    draw(rgb,j,c["jade"],ink*(g<2)*(g==n//2%2)*(.22+.67*e.thump)*drive)
    draw(rgb,j,c["ochre"],ink*(g==2+n//4%2)*(.21+.53*low)*drive)
    # Splinters race away from the crowd, the next escape fires back at them.
    fragment = d if way>0 else 1-d
    gap = fragment+.12-.93*(s.since%2)
    if burst:
        draw(rgb,j,c["paint"],(abs(gap)<.29)*burst)
        draw(rgb,j,c["stripe"],(abs(gap+.36)<.058)*burst*.74)
    cut = abs(d-.85+snap*.96)<.17
    draw(rgb,j,c["blue"],cut*drive*max(0.,1-snap)*(g%2==n//8%2))

    if hunt>.02:
        # Two pairs of beams swing in opposite directions over the last footprint.
        # The second pair fans out into the square opposite it, then folds in.
        for a,name in enumerate(LAMPS):
            swing = (.72+.25*(act==2))*np.sin(np.pi*s.since*(.50 if act!=3 else .75))
            sep = (2. if n//16%2 else 1.35) if a>=2 else 0.
            aim = st["print"]+sep+(-1 if a%2 else 1)*swing
            off = abs(delta(p-aim))
            width = (.092+.071*low+.066*burst+.05*e.thump)*f.knob["beam"]
            beam = np.clip((width-off)*21,0,1)
            draw(rgb,i,c[name],beam*scale*hunt*(.52+.25*burst+.16*e.crack))
    rgb *= s.light*(.23+.77*min(1.,max(0.,s.togo/8)))*(1-.19*h.shine)
    # A white head in a black gap, with a torn blue travel document behind.
    for a in range(2 if (s.drops and way<0 and hunt>.25) or f.pad["decoy"].held else 1):
        trail = delta(run-p if not a else run+p-2)*way
        fire = np.exp(-st["shout"]/.38)
        size = .083+.077*fire+.028*h.level
        mask = (abs(trail)<size+.049)&front
        rgb[i[mask]] *= .06
        draw(rgb,i,c["pass"] if not a else c["ochre"],front*(abs(trail)<size)*s.hero_light*(.83+.38*fire))
        draw(rgb,i,c["blue"],front*(trail>size+.05)*(trail<size+.17+.18*hunt)*s.hero_light*.73)
    rgb *= min(1.,.19+3*f.energy)
