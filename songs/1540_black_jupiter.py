"""Thursday under a black sun. Six violet planets flank a striped copper Jupiter.
The lead still skips two planets with every stroke. A kick splits Jupiter's belt
and the snare hurls a fork of light out of it. At the short chorus the seven
planets tip forward into a blazing toothed corona. A black disc bites through
it in the heavier breaks, leaving two horns. On the return they trade places
and the eclipsed teeth reappear behind the disc, running backwards."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Thursday - Black Sun Empire Remix", "artist": "Noisia, Black Sun Empire", "bpm": 172.0, "seconds": 258}
SWATCHES = {"ion": "#7821ff", "penumbra": "#4111cd", "copper": "#ff4805",
            "rim": "#ff9b36", "star": "#eadaff"}
KNOBS = {"Orbit": Knob(1.,.32,1.8), "Umbra": Knob(1.,.25,1.6)}
PADS = {"Eclipse": Pad("hold","ion"), "Flare": Pad("fire","rim")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    post = np.flatnonzero(cube.posts)
    day = np.where(z>0,np.where(x>0,2,np.where(y>0,3,4)),
                   np.where(x>0,np.where(y>0,1,0),np.where(y>0,5,6)))[post]
    belt = np.where(day==2,0.,np.sign(y[post])*.39).astype(np.float32)
    front = np.flatnonzero(z>.745)
    angle = (np.arctan2(y[front],x[front])*(7/(2*np.pi))+2).astype(np.float32)
    rays = np.flatnonzero(cube.rails & (abs(z)<.745))
    rear = np.flatnonzero((z<-.745)&~cube.posts)
    return dict(score=Score(), h=Hero("lead",310,955), b=Hero("bass",42,190),
                planets=(post,day,belt,y[post],z[post]>0,np.sign(x[post])),
                orbit=(front,angle,cube.diagonals[front],cube.corners[front]),
                spokes=(rays,z[rays],x[rays]*y[rays]>0),
                shadow=(rear,np.arctan2(y[rear],x[rear])*(7/(2*np.pi))+2),
                clock=0., turn=0., wish=0., sun=0., beat=0, section=None, bridges=0,
                rise=99., kick=9., crack=9., punch=9., note=9., age=9.,
                focus=2, hand=1, pitch=.5, dark=0., wobble=0.)


def beam(rgb,i,c,w):
    k = np.flatnonzero(w>.01)
    if k.size:
        a = i[k]
        v = w[k]
        for b in range(3):
            rgb[a,b] += c[b]*v


def render(f,rgb):
    st,c = f.state,f.colour
    if f.discontinuity:
        st.update(h=Hero("lead",310,955),b=Hero("bass",42,190), turn=0., wish=0.,
                  sun=0., beat=0, section=None, bridges=0, rise=99., kick=9.,
                  crack=9., punch=9., note=9., age=9., focus=2, dark=0., wobble=0.)
    h,b = st["h"],st["b"]
    s = st["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    b.hear(f.audio,e,f.dt,s.span)
    st["clock"] += dt
    t = st["clock"]
    phrase = f.track.phrase if f.track else None
    kind = phrase.kind if phrase else None
    if kind != st["section"]:
        st["section"] = kind
        if kind=="bridge":
            st["bridges"] = sum(p.kind=="bridge" for p in f.track.phrases if p.time<=phrase.time)
            st["rise"] = 0.
            st["beat"] = 0
    if s.drop:
        st.update(beat=0, turn=0., wish=0., focus=2, sun=1.)
    elif e.beat:
        st["beat"] += 1
    st["rise"] += dt
    n = st["beat"]
    act = (n//32)%4
    back = st["bridges"]>1 or s.drops>1
    sign = -1 if bool(n//16%2)^back else 1
    heavy = kind=="bridge" or (phrase and phrase.name=="Verse 5") or (not phrase and s.drops)
    wide = max(0.,min(1.,(11-s.since)*.6))
    impact = max(wide, max(0.,1.-st["rise"]/12)*e.drive)
    go = max(s.drive,impact,e.drive if heavy else 0.)
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["crack"] = 0. if e.snap else st["crack"]+dt
    st["age"] = 0. if f.pad["Flare"].pressed or s.drop else st["age"]+dt
    if e.snap:
        st["hand"] *= -1
    st["note"] += dt
    if h.note or (h.on and abs(h.pitch-st["pitch"])>.21 and st["note"]>.3):
        st.update(focus=(st["focus"]+3)%7, note=0., pitch=h.pitch)
    if b.note:
        st["wish"] += sign*(.24+.43*b.pitch)*go*f.knob["Orbit"]
        st["punch"] = 0.
    st["punch"] += dt
    drive = max(b.level, np.exp(-st["punch"]/.43))
    k,r = st["kick"],st["crack"]
    kick,snap = max(0.,1-k/1.05),max(0.,1-r/.94)
    shine = max(h.level,np.exp(-st["note"]/.48))
    flare = max(0.,1-st["age"]/2.3)
    st["wish"] += sign*dt*(.045+.17*drive+.27*kick)*go*f.knob["Orbit"]
    st["turn"] += (st["wish"]-st["turn"])*(1-np.exp(-dt/.15))
    turn = st["turn"]
    target = max(wide,go if heavy else .36*go,float(f.pad["Eclipse"].held))
    st["sun"] += (target-st["sun"])*(1-np.exp(-dt/(.18 if target>.5 else 1.4)))
    sun = st["sun"]
    shadow = max(float(f.pad["Eclipse"].held),float(bool(heavy))*go)
    st["dark"] += (shadow-st["dark"])*(1-np.exp(-dt/.44))
    st["wobble"] += dt*(.26+.47*drive)*sign
    # Latitude oscillates slowly until the break dislodges all seven.
    i,day,y0,y,front,hand = st["planets"]
    lat = y0+.103*np.sin(t*.52+day*1.4)
    d = abs(y-lat)
    chosen = day==st["focus"]
    size = .086+.05*drive+.071*chosen
    bead = (day!=2)&(d<size)
    beam(rgb,i,c["ion"],bead*(.46+.32*chosen+.2*drive)*(1-.91*sun))
    jove = (day==2)&(d<.32+.17*drive)
    beam(rgb,i,c["copper"],jove*(d>.125)*(.92-.83*sun))
    beam(rgb,i,c["rim"],jove*(d<.064)*(.93-.86*sun))
    # Two fragments of the belt fork away from the equator on the kick.
    fork = abs(abs(y-.15*hand*st["hand"])-1.23*k)
    beam(rgb,i,c["rim"],(fork<.106+.068*drive)*kick*go*(.45+.55*front))
    if not heavy:
        beam(rgb,i,c["star"],(d<size)*chosen*shine*.8)
    else:
        shock = abs(y-.61*hand*np.sin(st["wobble"]))
        beam(rgb,i,c["copper"],(~front)*(shock<.15+.12*drive)*go*.8)
    # A shadow with two sharp horns. The leading edge chews off whole
    # teeth, then they reappear through the back on the second bridge.
    i,a,lace,corner = st["orbit"]
    pos = a-turn
    tooth = (pos+.5)%1-.5
    middle = 2+st["hand"]*.22*snap+2.8*np.sin(st["wobble"]*.66)
    width = st["dark"]*(.79+.72*drive+.45*(act%2))*f.knob["Umbra"]
    edge = abs((a-middle+3.5)%7-3.5)-width
    clear = np.clip(edge*13,0,1) if width>.04 else 1.
    bite = tooth*sign
    blade = (bite>-.06)&(bite<.10+.13*drive+.17*impact)
    if sun>.48:
        beam(rgb,i,c["copper"] if wide else c["ion"],blade*clear*(.28+.69*sun))
    enamel = (abs(bite+.06)<.043+.054*sun)
    if sun<=.48:
        enamel &= ~corner & (abs(a-2)>.9)
    beam(rgb,i,c["rim"] if wide else c["copper"],enamel*clear*(.39+.6*sun))
    if width>.04:
        beam(rgb,i,c["rim"],(abs(edge)<.21+.11*kick)*st["dark"])
        beam(rgb,i,c["star"],(abs(edge)<.052)*st["dark"])
    # The star that skipped two teeth now pulls a barbed plume with it.
    hero = (pos-st["focus"]+3.5)%7-3.5
    barb = ((hero*sign<-.24)&(hero*sign>-1.47)&(bite<-.17))
    beam(rgb,i,c["copper"],barb*(.38+.5*shine))
    if snap:
        bolt = abs((a-2-r*2.42*st["hand"]+1.75)%3.5-1.75)
        beam(rgb,i,c["star"],(bolt<.235)*snap*go)
    if impact or flare:
        plume = abs(abs((a-2+3.5)%7-3.5)-st["age"]*1.65)
        beam(rgb,i,c["copper"],(corner&~lace)*impact*.95)
        beam(rgb,i,c["rim"],(plume<.62)*flare)
    j,z,pair = st["spokes"]
    launch = abs(z-.78+2*r)
    beam(rgb,j,c["star"],(pair==(st["hand"]>0))*(launch<.31)*snap*go)
    orbit = abs(z-.46*np.sin(st["wobble"]+pair*3.14))
    beam(rgb,j,c["ion"],(orbit<.059+.083*drive+.15*impact)*(.23+.67*go))
    if back or act==3:
        j,angle = st["shadow"]
        counter = abs((angle+.76*turn+.5)%1-.5)
        beam(rgb,j,c["penumbra"],(counter<.115)*sun*.8)
    rgb *= s.light*(.2+.8*min(1.,max(0.,s.togo/8)))*(1-.25*shine)
    beam(rgb,i,c["star"],(abs(hero)<.14+.23*st["pitch"])*(.34+.91*shine)*s.hero_light)
    rgb *= min(1.,.19+3*f.energy)
