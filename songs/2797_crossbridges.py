"""Flesh Music under a microscope. Crimson muscle fibres between opposed pink combs.
On each high note a chalk impulse runs down one front nerve and catches a bundle of
fibres. The bass draws the combs in one notch at a time, the snare releases the hooks.
There are bridges instead of choruses. On the first the whole muscle contracts,
trembles and recoils. On the next, opposing bundles twist and clench in sequence.
The last thin notes go on twitching after the muscle lets go.
"""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Flesh Music", "artist": "London Elektricity", "bpm": 175.0, "seconds": 306}
SWATCHES = {"fibre": "#e50625", "marrow": "#980039", "shell": "#ff7a78", "chalk": "#fff2da"}
KNOBS = {"tension": Knob(1.,.4,1.45), "conduction": Knob(1.,.4,1.9)}
PADS = {"clench": Pad("fire","fibre"), "twins": Pad("toggle","chalk")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    # Separate the actual chords of a truss. Thick myosin on the inside,
    # thin actin on the outer two chords, heads only in the overlap.
    fibres = []
    for axis,mask,u,v,w in ((0,cube.rails & (abs(z)>abs(x)),x,y,z),
                             (1,cube.posts,y,x,z),(2,cube.rails & (abs(z)<=abs(x)),z,y,x)):
        i = np.flatnonzero(mask)
        direction = np.sign(v[i])
        fibres.append((i,abs(u[i]),np.sign(u[i]),direction,
                       (abs(v[i])>.91),np.where(z[i]>.7,1.,.49).astype(np.float32)))
    j = np.flatnonzero(cube.corners)
    p = np.flatnonzero((z>.76) & (cube.posts | cube.corners))
    return dict(score=Score(), hero=Hero("lead",428,1390), fibres=fibres, corners=j,
                x=x,y=y,z=z,diag=cube.diagonals[j], nerve=p,
                path=(1-y[p])*.5,side=np.sign(x[p]), clock=0.,since=99.,last=None,
                twitch=9.,clack=9.,hand=1.,number=0,
                short=0.,low=0.,step=0,turn=0.,origin=0,impulses=[])


def draw(rgb,i,tone,light):
    lit = np.flatnonzero(light>.008)
    idx = i[lit]
    value = light[lit]
    for k in range(3):
        rgb[idx,k] += tone[k]*value


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(hero=Hero("lead",428,1390),since=99.,last=None,number=0,short=0.,
                  low=0.,twitch=9.,clack=9.,step=0,turn=0.,origin=0,impulses=[])
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    st["clock"] += b
    track = f.track
    phrase = track.phrase if track else None
    # Only a few fibres respond in the opening. Recruit more in stages.
    quiet = phrase and phrase.kind in ("intro","outro")
    recruitment = 1.
    if quiet:
        recruitment = .08
    elif phrase and not any(p.kind=="bridge" and p.time<=phrase.time for p in track.phrases):
        recruitment = min(1.,.2+.17*sum(p.kind=="verse" for p in track.phrases if p.time<=phrase.time))
    approaching = 99.
    if phrase and track.next_phrase and track.next_phrase.kind=="bridge":
        approaching = (track.next_phrase_in or 0.)/s.span
    bridge = phrase and phrase.kind=="bridge"
    st["since"] += b
    start = bridge and phrase.time!=st["last"] and (e.beat or e.kick or h.note)
    if start:
        st["last"] = phrase.time
    if start or s.drop or f.pad["clench"].pressed or (not phrase and e.drop and st["since"]>24):
        st.update(since=0.,origin=e.beats,step=0,number=st["number"]+1)
        if start:
            st["number"] = sum(p.kind=="bridge" for p in track.phrases if p.time<=phrase.time)
    n = e.beats-st["origin"]
    mode = (n//32+st["number"])%4
    swap = -1 if n//8%2 else 1
    st["twitch"] = 0. if e.kick else st["twitch"]+b
    st["clack"] = 0. if e.snap else st["clack"]+b
    if e.beat:
        st["step"] += 1
    st["turn"] += (st["step"]-st["turn"])*(1-np.exp(-b/.12))
    low = st["low"] = st["low"]+(e.rumble-st["low"])*(1-np.exp(-b/.16))
    k,a,t = st["twitch"],st["clack"],st["since"]
    snap = np.exp(-a/.38)
    kick = np.exp(-k/.52)
    slam = min(1.,max(0.,(9-t)*.5))
    go = max(s.drive*recruitment,slam)
    # One stroke has a power phase, a locked interval and a sudden release.
    cycle = st["step"]%(4 if mode==3 else 8)
    goal = min(1.,(.10+.095*cycle)*go+.36*low+.24*kick)
    goal *= (1-.61*snap)
    st["short"] += (goal-st["short"])*(1-np.exp(-b/(.15 if goal>st["short"] else .33)))
    hold = min(1.,max(0.,(4-t)*.58))
    pull = min(.98,st["short"]*f.knob["tension"])
    if approaching<12:
        pull *= .28+.72*approaching/12
    if h.note or s.drop or start:
        st["hand"] *= -1
        st["impulses"] = st["impulses"][-2:]+[[0.,st["hand"],h.pitch]]
    # Three orientations operate as separate muscle groups. First a row
    # across the front, then the antagonist posts, finally the deep fibres.
    for axis,(i,u,end,group,outer,depth) in enumerate(st["fibres"]):
        if axis==2 and (go<.4 or not (n//16%2 or slam)) or axis==1 and quiet:
            continue
        if axis==0:
            gain = .79+.21*go
        elif axis==1:
            gain = .42+.5*go
        else:
            gain = .88*go if n//16%2 or slam else .52*go
        # Each rack has a return stroke in darkness. Only the working
        # end of the rear bundle lights during a clench.
        facing = st["z"][i]>.70 if axis!=2 else (end>0)&(group==swap)
        active = facing | ((slam>.1)&(group!=swap)&(end==swap))
        if axis==1 and go>.44:
            active |= (group!=swap)&(end==swap)&(u<.24+.46*low)
        if axis==0 and recruitment<.56:
            active &= group==swap
        if axis==1 and not slam:
            active &= (group==swap) | ((end==swap)&(go>.4))
        strength = gain*depth*active
        offset = group*swap
        clench = hold
        if st["number"]%2==0 and t<5:
            delay = (offset+1)*.42+.22*axis
            clench = np.clip((t-delay)*4+.28,0,1)*hold
        if mode==0:
            grip = pull*(.77+.23*offset)
        elif mode==1:
            grip = pull*(.81+.19*end*offset)
        elif mode==2:
            grip = np.where(group==swap,pull,1-pull)*go
        else:
            grip = pull if axis!=1 else (1-pull)*go
        grip = grip*(1-clench)+clench*(.96+.04*np.cos(t*13+group))
        # Positions measured from the centre line. The gap at each end of
        # the thick rod is eaten by the thin rods from the two ends.
        tip = .66-.51*grip
        root = .79-.15*grip
        row = u*(3.85+.8*(axis==1))-.48*st["turn"]-end*.22*grip
        tooth = abs(row-np.rint(row))
        heads = tooth < (.066+.064*grip)
        red = (u<.39)&(~outer | heads)
        shell = (u>tip)&(u<root)&(outer | heads)
        if axis==2:
            red &= heads | (group==swap)
        thick = np.maximum(red*(.47+.27*go+.18*low), (u<.59)*clench)
        pink = shell*(.48+.27*kick+.14*slam)*(1-.75*clench)
        hook = heads & (u<.53) & (u>tip-.14)
        pink += hook*(.39+.28*low)
        # The kick throws both walls in. A snare tears them back apart,
        # starting at opposite ends of the two front fibres.
        strike = np.abs(u-(.79-.74*min(1.,k*2.2)))<.124
        rip = np.abs(u-(1.16*a-.12*offset*end))<.105
        draw(rgb,i,c["marrow"] if axis==2 else c["fibre"],(thick+strike*kick*1.45)*strength)
        draw(rgb,i,c["shell"],(pink+rip*max(0.,1-a)*.79)*strength)
    j = st["corners"]
    select = np.sign(st["x"][j]*st["y"][j])==swap
    firing = np.where(select,kick,snap)
    on = (st["z"][j]>0) & (select | (slam>.01) | (firing>.55) | ((low>.52)&(go>.5)&(mode==3)))
    draw(rgb,j,c["marrow"],st["diag"]*on*(.26+.47*low+.31*slam)*(go>.32))
    draw(rgb,j,c["shell"],(~st["diag"])*on*firing*(go>.26)*(.42+.39*go))
    if slam:
        draw(rgb,j,c["fibre"],on*select*slam*(.75+.2*np.sin(8*t)))
    dim = .24+.76*min(1.,max(0.,approaching/8))
    rgb *= s.light*dim*(1-.17*h.level)
    # The leading pulse runs on all three strands. A narrow train of
    # action potentials follows on one, with a second nerve on later takes.
    p,path = st["nerve"],st["path"]
    for nerve in st["impulses"]:
        nerve[0] += b*f.knob["conduction"]
        age,sign,pitch = nerve
        other = st["side"]!=sign
        two = f.pad["twins"].active or (mode==2 and go>.55) or slam
        d = (1.43+.42*pitch)*age-path
        if two:
            d = np.where(other,d+2*path-1,d)
        lead = np.clip((.112-abs(d))*28,0,1)
        tail = ((d>.16)&(d<.42)&(np.cos(d*45)>.24))*.36
        level = np.maximum(lead,tail)*np.where(other,.71*float(bool(two)),1.)
        draw(rgb,p,c["chalk"],level*s.hero_light*(.51+.44*dim))
    st["impulses"] = [v for v in st["impulses"] if v[0]<1.08]
    rgb *= min(1.,.24+3*f.energy)*(.62 if quiet else 1.)
