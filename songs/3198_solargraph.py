"""Sunsets. A year's solargraph folded at the lintel. The large loop of the
eight hangs towards the crowd, the small loop lies on the roof. Vocal attacks
expose apricot suns against slate glass. Bass reheats the old images, a kick
raises a reflection and the snare trips a travelling shutter. At the chorus
the shutter sticks and a gold filament joins all 52 prints. The second year
burns in from the opposite solstice with a second sun running backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Sunsets (feat. Lsb & Drs)", "artist":"Tokyo Prose", "bpm":174.0, "seconds":359}
SWATCHES = {"slate":"#40369c", "amber":"#ff4906", "apricot":"#ff9234", "film":"#ffefac"}
KNOBS = {"exposure":Knob(1,.55,1.55), "orbit":Knob(1,.4,2)}
PADS = {"print":Pad("fire","film"), "solstice":Pad("toggle","apricot")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.80
    top = y>.80
    # Two lanes share the cross-over rail, on opposite sides of the truss.
    roof = top & (~front | (y>.93))
    i = np.flatnonzero(front | roof)
    a,b,d = x[i],y[i],z[i]
    v = np.where(roof[i],d,b)
    u = np.where(roof[i],-a,a)
    # Measure from the middle of the shared edge, in opposite directions.
    turn = np.arctan2(u,v)
    phase = (turn/(2*np.pi))%1
    thread = ((np.abs(cube.xyz[i])>1.24).sum(axis=1)>=2)
    year = np.where(roof[i],32+20*phase,32*phase).astype(np.float32)
    week = np.floor(year).astype(int)%52
    off = year-np.floor(year)-.5
    water = np.flatnonzero((y<-.79)&(z<=.8))
    return dict(score=Score(), hero=Hero("voice",290,750), i=i, year=year, week=week, off=off,
                thread=thread,front=front[i], x=a, y=b, cycle=0,
                side=np.where(front[i],1.,.48).astype(np.float32), water=water,
                ripples=(z[water]+.23*x[water]), grain=cube.rng.random(len(water)),
                prints=np.zeros(52,np.float32), now=0, sweep=0., shutter=9., rise=9.,
                sign=1, last=9., pitch=.4, t=0., low=0., base=0)


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("voice",290,750),now=0,sweep=0.,shutter=9.,rise=9.,
                  sign=1,last=9.,base=0,cycle=0)
        st["prints"][:] = 0
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["t"] += b
    if s.drop:
        st["base"], st["sweep"] = e.beats,0.
        st["cycle"] = s.drops
        if f.track and f.track.phrase:
            st["cycle"] = max(s.drops, sum(p.kind=="chorus" and (not k or f.track.phrases[k-1].kind!="chorus")
                              for k,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.25*s.span))
        st["prints"][:] = 1
    n = e.beats-st["base"]
    second = (st["cycle"]>0 and st["cycle"]%2==0) ^ f.pad["solstice"].active
    scene = (n//32+int(second))%4
    open_lens = min(1.,max(0.,(12-s.since)/3))
    drive = max(s.drive,open_lens)
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-b/.22))
    bass = st["low"]
    st["last"] += b
    st["shutter"] = 0. if e.snap else st["shutter"]+b
    if e.snap:
        st["sign"] *= -1
    st["rise"] = 0. if e.kick or s.drop else st["rise"]+b
    # New exposures progress in weeks. A pitched leap skips a fortnight and
    # the missed weeks slowly develop as the image comes out of the bath.
    p = st["prints"]
    p *= np.exp(-b/(80 if drive>.4 else 15))
    if h.note or f.pad["print"].pressed or (st["last"]>2 and e.beat and drive>.35):
        step = 1+int(2.8*abs(h.pitch-st["pitch"]))
        st["now"] = (st["now"]+(-step if second else step))%32
        st["pitch"], st["last"] = h.pitch,0.
        p[st["now"]] = 1.
        p[32+int(st["now"]*20/32)] = .85
    i,u,w,off = st["i"],st["year"],st["week"],st["off"]
    side,front = st["side"],st["front"]
    # Slate negative. A crescent behind each dot drifts with the seasons.
    tilt = .19*np.sin(st["t"]*.22+u*.13)
    dot = np.abs(off)
    base = (.10+.36*drive)*(.55+.45*np.cos(.25*u-.4*st["t"])**2)
    neg = (np.abs(off-tilt)<.32)*base*side
    light = neg[:,None]*c["slate"]
    width = (.19+.082*bass+.04*open_lens)*f.knob["exposure"]
    disc = np.clip((width-dot)*14,0,1)
    developed = np.maximum(p[w],(.20+.25*drive)*min(1.,st["t"]/48))
    if not s.drops:
        unseen = (w%32>st["t"]*.45)&(p[w]<.03)
        light[unseen] *= .16
        developed[unseen] = 0
    heat = developed*(.41+.52*bass)*side
    light += (disc*heat)[:,None]*c["amber"]
    light += ((dot<.11)*heat*(.42+.47*bass))[:,None]*c["apricot"]
    # Kick lifts a pair of golden reflections out of the bottom of the image.
    # Every eight beats the prevailing wind tips the reflection the other way.
    k = st["rise"]
    wind = 1 if n//8%2 else -1
    y = st["y"]+.22*wind*st["x"]
    shore = y+.98-.5*np.abs(st["x"])
    jump = np.abs(shore-(-.49+min(2.6,2.38*k)))
    stripes = (dot<.36) if scene!=2 else (dot>.13)
    light += ((jump<.38)*stripes*front*max(0.,1.25-k)*(.23+.79*drive))[:,None]*c["apricot"]
    j = st["water"]
    wake = np.sin(11*st["ripples"]+st["t"]*3.14+st["grain"]*.93)
    rgb[j] += ((wake>.56)*(.27+.58*e.thump+.15*e.air)*drive)[:,None]*c["slate"]
    # The curtain cuts a dark slot with a narrow luminous edge into the plate.
    slit = st["x"]*st["sign"] if n//16%2 else st["y"]
    if scene==3:
        slit = 2*np.abs(slit)-1
    line = slit+1.16-2.86*st["shutter"]
    light *= np.where((line<0)&(line>-.26),.07,1.)[:,None]
    light += ((line>=0)&(line<.17))[:,None]*c["film"]*side[:,None]*(.22+.61*drive)
    # Long exposure. Both orbits are linked by the same thread. A second
    # image remains visible on the front glass while the sun crosses the roof.
    st["sweep"] += b*f.knob["orbit"]*(13 if open_lens else 3.25+3.25*drive)
    if s.drops and s.calm<6:
        arc = st["sweep"]%52
        season = -1 if second else 1
        tail = ((arc-season*u)%52)
        twin = ((arc+season*u-16)%52)
        if second or scene==2:
            tail = np.minimum(tail,twin)
        burn = np.clip(1-tail/(6+5*bass),0,1)
        line = np.maximum(open_lens,.54*drive*(tail<16))
        # Only the outer strip links the exposures. A solarised patch
        # of black film precedes the sun so it reads against the gold.
        shadow = (tail>46)&(tail<51)
        light[shadow] *= .06
        line = line*st["thread"]
        light += ((.61+.22*bass)*line*side)[:,None]*c["apricot"]
        light += (burn*drive)[:,None]*c["film"]
        ghost = np.abs((u+season*arc+16)%32-16)
        if arc>26 or second:
            light += ((ghost<1.75)*front*drive)[:,None]*c["apricot"]
    dim = .24+.76*min(1.,max(0.,s.togo/8))
    light *= dim*s.light*(1-.19*h.shine)
    rgb[j] *= dim*s.light
    # The current sun has a clear halo and a pale core. On a sustained note
    # it sinks below the nearest print, leaving that week's picture behind.
    center = st["now"]+.5+.29*min(st["last"],1.)
    gap = np.abs((u-center+16)%32-16)
    glow = max(h.level,np.exp(-st["last"]/.75))
    radius = .95+1.4*glow
    hot = np.clip((radius-gap)*2.6,0,1)*front*s.hero_light
    light += (hot*(.57+.5*glow))[:,None]*c["apricot"]
    light += ((gap<.53)*glow*front*s.hero_light)[:,None]*c["film"]
    rgb[i] = light
    rgb *= min(1.,.3+3*f.energy)
