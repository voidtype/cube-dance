"""Nothingtown. A bypass carries paired headlights high over a row of
windows. The singer lights a room, but every few bars another tenant leaves
and the mint population tally loses a stroke. A solitary traffic light keeps
changing for nobody. At zero the last house goes dark, all three lenses
burn together and a giant hollow zero appears around the crowd. Next time
the traffic comes down to street level, then goes both ways at once."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Nothingtown", "artist": "The Offspring", "bpm": 168.48, "seconds": 209}
SWATCHES = {"night":"#204dff", "mint":"#60ffcc", "lamp":"#d5edff",
            "stop":"#ff1810", "wait":"#ff9407", "go":"#00e468"}
KNOBS = {"Traffic": Knob(1.,.3,2.1), "Rooms": Knob(1.,.5,1.55)}
PADS = {"All three": Pad("hold","wait"), "High beam": Pad("fire","lamp")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # The bypass curves around to the front. One unit per side.
    m = np.maximum(abs(x),abs(z))+1.e-6
    road = np.where(abs(z)>=abs(x), np.where(z<0,1.5+.5*x/m,3.5-.5*x/m),
                    np.where(x<0,.5-.5*z/m,2.5+.5*z/m))
    decks = []
    for sign in (1,-1):
        i = np.flatnonzero((y*sign>.78)&~cube.posts)
        decks.append((i,road[i],z[i]))
    post = np.flatnonzero((z>.77)&cube.posts)
    back = np.flatnonzero((z<-.77)&cube.posts)
    # Two outer tubes trace the boundary of the zero, leaving the inner
    # ones for the signal and the population sign.
    radius = np.maximum(abs(x),abs(y))
    rim = np.flatnonzero((z>.93)&(radius>.93)&~cube.diagonals)
    lamps = np.flatnonzero(cube.diagonals & (z>0))
    return dict(hero=Hero("voice",315,1070), score=Score(), decks=decks,
                post=post, y=y[post], left=x[post]<0, rim=rim,
                back=back, by=y[back], bx=x[back], lamps=lamps, ly=y[lamps], lx=x[lamps],
                clock=0., beat=0., travel=0., low=0.,
                notes=np.zeros(7,np.float32), picked=2, sign=0, switch=0.,
                kick=9., snap=9., passby=9., day=0, base=0)


def paint(rgb,i,col,light):
    j = np.flatnonzero(light>.009)
    if j.size:
        rgb[i[j]] += light[j,None]*col


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(clock=0.,beat=0.,travel=0.,kick=9.,snap=9.,passby=9.,base=0,
                  sign=0,day=0,start=0,hero=Hero("voice",315,1070))
        st["notes"][:] = 0.
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    st["clock"] += dt
    st["beat"] = 0. if e.beat else st["beat"]+dt
    st["kick"] = 0. if e.kick else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    st["passby"] = 0. if f.pad["High beam"].pressed else st["passby"]+dt
    if s.drop:
        st.update(day=s.drops,base=e.beats,sign=0)
        if f.track and f.track.phrase:
            st["day"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0))
    n = e.beats-st["base"]
    day = st["day"]
    dead = min(1.,max(0.,(12-s.since)/3))
    go = max(dead,s.drive)
    build = max(0.,min(1.,1-s.togo/9))
    st["low"] += (e.rumble-st["low"])*(1-np.exp(-dt/.14))
    bass = st["low"]
    kick,clap = st["kick"],st["snap"]
    # On each return to town the houses fill up from the other end.
    # Count towards the next chorus if the deck knows where it is.
    if s.togo<32:
        tenants = min(7,1+int(max(0,s.togo)/4))
    else:
        tenants = 7-(n//8)%6
    if dead:
        tenants = 0
    st["notes"] *= np.exp(-dt/.86)
    if h.note:
        st["picked"] = (st["picked"]+1+int(3*h.pitch))%max(1,tenants)
        st["notes"][st["picked"]] = 1.
    voice = max(st["notes"][st["picked"]],.68*h.level)
    # The red, amber and green lenses are always in the same physical order.
    # A drum fill catches their reflections in the wet street.
    if e.beat and n%8 in (0,3,4):
        st["sign"] = {0:2,3:1,4:0}[n%8]
        st["switch"] = 1.
    st["switch"] *= np.exp(-dt/.6)
    all_on = max(dead,float(f.pad["All three"].held))
    i,y,left = st["post"],st["y"],st["left"]
    colours = (c["stop"],c["wait"],c["go"])
    for j,col in enumerate(colours):
        level = max(all_on,float(j==st["sign"]))
        r = abs(y-(.44-.44*j))
        lens = (r<.147+.043*voice)&left
        paint(rgb,i,col,lens*(.10+level*(.68+.2*st["switch"])))
        if level:
            paint(rgb,i,c["lamp"],(r<.061)*left*voice*level*.75)
            if dead:
                # Later choruses tip the signal down into the street,
                # then bounce it back up in three separate steps.
                shift = .17*np.sin(3*s.since) if day==2 else .12*np.sin(3*s.since+2*j) if day>2 else 0.
                paint(rgb,i,col,(abs(y+(.44-.44*j)+shift)<.123)*(~left)*dead)
    # Tally strokes on the opposite post. The current room gets a long
    # shaft of mint that sweeps out of its stroke on a syllable.
    cell = (y+.73)*4.8
    marks = (~left)&(cell>=0)&(cell<tenants)
    paint(rgb,i,c["mint"],marks*(cell%1<.48)*(.48+.24*bass))
    paint(rgb,i,c["lamp"],(~left)*(abs(cell-st["picked"]-.36)<.66)*voice*(1-dead))
    paint(rgb,i,c["night"],(~left)*(abs(y-.73+1.46*min(1.,kick))<.24)*max(0.,1-kick)*go)
    # Traffic. Two pinheads per car, a longer blue road shadow behind.
    # The snare sends a passing beam from the back corner to the front.
    st["travel"] += dt*f.knob["Traffic"]*(.36+.26*go+.22*bass)
    rush = max(0.,1-st["passby"]/2)
    for floor,(idx,u,z) in enumerate(st["decks"]):
        front = u>=3
        if floor:
            # Street level is still while the bypass races overhead.
            street = (u-3)*7
            window = (abs(street%1-.5)<.265*f.knob["Rooms"])&front
            room = np.clip(street.astype(int),0,6)
            if day%2:
                room = 6-room
            occupied = window & (room<tenants)
            paint(rgb,idx,c["wait"],occupied*(.47+.28*e.thump))
            paint(rgb,idx,c["lamp"],occupied*st["notes"][room])
            curb = abs(z-.93+1.9*min(1.,kick))<.15+.17*bass
            paint(rgb,idx,c["night"],curb*~front*go)
            if not (dead and day>1) and not (day and s.storm>.64 and n//8%2):
                continue
        way = -1 if (n//16+floor+day)%2 else 1
        frequency = (2.25 if s.scene%2 else 1.75) if not floor else 1.25
        pos = u*frequency-st["travel"]*way
        tail = pos-np.floor(pos)
        head = abs(abs(tail-.5)-.108)
        show = 1. if not floor else max(dead,.55*go)
        paint(rgb,idx,c["night"],(tail<.089+.123*bass)*(.26+.38*go+.25*dead)*show)
        paint(rgb,idx,c["lamp"],(head<.039+.036*rush)*(.54+.23*go+.18*rush)*show)
        beam = (abs(u-(1.5+way*1.8*clap))<.21) | (front & (abs(u-3.5-.54*way*(1-2*clap))<.12))
        paint(rgb,idx,c["mint"],beam*max(0.,1.08-clap)*go*.72)
        if dead:
            # All three colours spill along the outgoing lane, in order.
            sector = (u+way*min(1.,s.since*.45)+.16*np.sin(st["clock"]))%1
            for j,col in enumerate(colours):
                paint(rgb,idx,col,(abs(sector-.18-j*.31)<.071)*dead*(.69 if floor else .46))
    # Fan of reflected tail lights under the flyover.
    i = st["back"]
    pool = abs(st["by"]+.66-.88*bass-.22*st["bx"]*np.sin(st["clock"]))
    paint(rgb,i,c["night"],(pool<.15+.1*bass)*go*.68)
    i = st["lamps"]
    sign = (st["ly"]>0)^(st["lx"]>0)
    paint(rgb,i,c["mint"],(sign==bool(n//4%2))*(.22+.48*voice)*go)
    if dead:
        rgb[st["rim"]] += c["mint"]*(.66*dead)
    rgb *= s.light*(1-.75*build)*min(1.,.13+3*f.energy)
