"""No Stress unwinds like a watch. A white reflection jumps with Eric Carter's
syllables between two turns of blue steel. Bass winds the inner turn tighter,
kick flexes the ends and the brass click lifts on the clap. With the catch off,
one long pale strip rolls free, then two, finally opening from opposite ends."""
import numpy as np
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "No Stress", "artist": "Laurent Wolf/Eric Carter", "bpm": 130.0, "seconds": 198}
SWATCHES = {"blue": "#184e94", "brass": "#ee7323", "milk": "#72f6ce",
            "edge": "#ddffff", "steel": "#4587ac"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x,g.y,g.z
    r = np.maximum(abs(x),abs(y))
    # Measure along a square from the middle of the top rail. The two
    # visible chords of the truss are the inner and outer turn of the coil.
    p = np.where(abs(x)>abs(y), np.where(x>0,1-y/(2*r),3+y/(2*r)),
                 np.where(y>0,x/(2*r),2-x/(2*r)))
    face = np.flatnonzero(z>.75)
    deep = np.flatnonzero((abs(x)>.75)&(abs(y)>.75))
    clicks = [g.gaps[:,i] for i in (3,7,5,1)]
    return dict(s=Score(), h=Hero("voice",280,1000), face=face, p=p[face],
                inner=(r[face]<.9), deep=deep, dz=(1-z[deep])*.5,
                parity=x[deep]*y[deep]>0, clicks=clicks, diag=cube.diagonals,
                floor=(y<-.75)&(z>-.55), gap=abs(x)+.76*(1-z),
                roof=(y>.75)&(z>0), x=x, clock=0., catch=0, hit=9., lift=9.,
                act=0, start=0, release=0., tension=0., gleam=0., ring=0., point=0)


def put(rgb, col, v, idx=None):
    j = np.flatnonzero(v>.006)
    k = j if idx is None else idx[j]
    w = v[j].astype(np.float32)
    for a in range(3):
        rgb[k,a] += col[a]*w


def arc(p, at, length):
    d = p-at
    d -= 4*np.rint(d*.25)
    return np.clip((.5*length-abs(d))*60+.5,0,1)


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["h"]
    s = st["s"].follow(f,h)
    e, dt = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(hit=9.,lift=9.,ring=0.,act=0,start=0,release=0.,tension=0.,point=0)
    if s.drop:
        st.update(start=e.beats, release=0., hit=0., lift=9., catch=0)
        # A cue or a short mix may have skipped a whole chorus.
        st["act"] = s.drops
        if f.track and f.track.phrase:
            count, chorus = 0, False
            for phrase in f.track.phrases:
                if phrase.time > f.track.phrase.time:
                    break
                now = phrase.kind == "chorus"
                count += int(now and not chorus)
                chorus = now
            st["act"] = max(count,s.drops)
    act = st["act"]
    st["hit"] = 0. if e.kick else st["hit"]+dt
    st["lift"] = 0. if e.snap else st["lift"]+dt
    st["clock"] += dt
    n = e.beats-st["start"]
    block = n//8
    t = st["clock"]
    free = min(1.,max(0.,(10-s.since)/2))
    drive = max(s.drive,free)
    open_air = max(free,s.storm)
    live = min(1.,4*f.energy)
    if e.snap:
        st["catch"] = (st["catch"]+1) % (4 if block%2 else 2)
    if h.note:
        st["point"] += 1
        st["ring"] = 1.
        st["gleam"] = (.25*int(5*h.pitch) + (1 if st["point"]%2 else -1)*.5
                       + (block%4)*.5)
    st["ring"] *= np.exp(-dt/.52)
    # The spring remembers how far it has been allowed to unwind.
    st["release"] += dt*((.7+.48*(act==2))*np.exp(-s.since/2.5)
                         + .032*open_air+.018*drive)
    st["tension"] += (min(1.,e.rumble)-st["tension"])*(1-np.exp(-dt/.14))
    bass = st["tension"]
    direction = -1 if (act+block//2)%2 else 1
    flex = np.exp(-st["hit"]/.38)*np.cos(8*st["hit"])
    slow = np.sin(t*np.pi/4)
    pivot = (.75*max(0,act-1)+.5*(block%4)+s.scene + direction*(st["release"]+.12*slow+.17*flex))
    p, inner, face = st["p"],st["inner"],st["face"]
    # A coiled strip, anchored at opposite ends. The gap in one turn is
    # covered by the next. Tension pulls them apart against the ratchet.
    length = 1.05+.65*drive+.83*open_air+.21*slow
    start = pivot+.48*bass*direction
    outer = arc(p,start,length)*(~inner)
    under = arc(p,pivot+1.25-direction*.74*bass, .84+.83*bass+.52*open_air)*inner
    blue = c["blue"]*(1-open_air)+c["milk"]*open_air
    put(rgb,blue,outer*(.69+.23*e.thump),face)
    put(rgb,c["steel"],under*(.47+.49*bass),face)
    # The loose end doubles back in the last chorus.
    if act>=2 or block%4==3:
        echo = arc(p,2-start if act>=3 else 2+start,.41+.53*drive)
        put(rgb,c["milk"],echo*inner*(.36+.38*open_air),face)
    # Two long tails spill out of the front corners into depth.
    ix,d = st["deep"],st["dz"]
    reach = .04+.22*drive+.44*open_air+.11*slow+.17*bass
    which = st["parity"] == bool((block+act)%2)
    loose = np.clip((reach-d)*22,0,1)*np.clip((d-.10)*40,0,1)
    put(rgb,blue,loose*(which | (free>.5))*(.44+.41*free),ix)

    # On release a glint runs all the way to the far end of each tail.
    # The final release rewinds one pair against the other.
    if free:
        travel = (s.since*.49)%1.25
        front = np.where(which & (act>=3),1.1-travel,travel)
        rim = np.clip((.135-abs(d-front))*24,0,1)
        put(rgb,c["steel"] if act==1 else c["brass"],rim*.74*free,ix)

    # Knee of the spring spreads out from the centre on each kick.
    k = st["hit"]
    if k<1.2:
        d = st["gap"]-1.87*k
        bow = st["floor"]*np.clip((.48-abs(d))*12,0,1)
        put(rgb,c["milk"],bow*(.3+.65*drive)*max(0.,1-k*.8))
    # A click has a fixed pin and a short brass lever that snaps outward.
    a = st["lift"]
    if a < 1.2:
        gap = st["clicks"][st["catch"]]
        lever = np.clip((.14+.32*np.sin(np.pi*a/1.2)-gap)*23,0,1)
        put(rgb,c["brass"],lever*(.35+.66*drive)*(1-a/1.2))
    tick = np.clip(1-abs(.5-f.audio.beat)*6,0,1)*e.air
    put(rgb,c["brass"],st["roof"]*st["diag"]*tick)
    rgb *= live*s.light*(.34+.66*min(1.,max(0.,s.togo/8)))*(1-.31*h.shine)

    # The white glint splits in two as the note rings along the metal.
    centre = st["gleam"] + .11*slow
    strength = max(h.level,st["ring"])
    spread = (.04+.52*(1-st["ring"]))*strength
    marks = arc(p,centre+spread,.15+.38*strength)
    marks = np.maximum(marks,arc(p,centre-spread,.1+.29*strength)*.82)
    put(rgb,c["edge"],marks*(.34+.83*strength)*live*s.hero_light,face)
