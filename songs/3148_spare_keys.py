"""Places. A contact print of old house keys, one for each place left
behind. Each pitched sound sets down a different cut. The sub rocks the
glass. The kick presses it flat and a violet line exposes the paper. At the
drop the keys lift off, leaving their exact shapes in the blue. In the last
rinse those shapes turn pale and come loose from the corners.
"""
import numpy as np
from cube_dance.songkit import Hero, Score
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Places", "artist": "Shlohmo", "bpm": 178.0, "seconds": 302}
SWATCHES = {"prussian": "#152dbc", "paper": "#03bcfc", "salt": "#acf9ff", "uv": "#8022ff"}
KNOBS = {"teeth": Knob(1., .45, 1.6), "float": Knob(1., .2, 2.)}
PADS = {"print": Pad("fire","paper"), "negative": Pad("toggle","uv")}


def setup(cube):
    x,y,z = (cube.xyz/1.30).astype(np.float32).T
    # Four full-size keys hinged on the corners of the glass. Each can
    # point along either edge. Separate the outside rod from the teeth.
    keys = []
    for sx,sy in ((-1,1),(1,-1),(1,1),(-1,-1)):
        for upright in (True,False):
            u, cross = (sy*y,sx*x) if upright else (sx*x,sy*y)
            i = np.flatnonzero((cross>.76)&(z>.76)&(u>-.84))
            shaft = cross[i]>.916
            eye = cube.corners[i]&~cube.diagonals[i]
            keys.append((i,1-u[i],shaft,eye))
    glass = np.flatnonzero(z>.76)
    # Violet light leaks down the four edges behind the print.
    side = np.flatnonzero((abs(x)>.78)&(abs(y)>.78)&(z<.78))
    return dict(hero=Hero("lead",290,540), score=Score(), keys=keys, glass=glass,
                x=x[glass],y=y[glass], 
                side=side, z=z[side], sidepair=(x[side]*y[side]>0),
                line=x[glass]*.72+y[glass]*.39, dust=cube.rng.random(len(glass)).astype(np.float32),
                clock=0., k=9., snap=9., hit=9., soak=99., turn=0, start=0, low=0.,
                pitch=.4, which=0, stamp=np.zeros(8), cuts=np.full(8,.45),
                tilt=0., count=0)


def lay(rgb,i,c,a):
    j = np.flatnonzero(a>.005)
    w, amount = i[j],a[j].astype(np.float32)
    for ch in range(3):
        rgb[w,ch] += c[ch]*amount


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("lead",290,540), k=9., snap=9., hit=9., soak=99.,
                 turn=0, start=0, low=0., pitch=.4, which=0, tilt=0., count=0)
        v["stamp"][:] = 0
        v["cuts"][:] = .45
    h = v["hero"]
    s = v["score"].follow(f,h)
    b,e = f.dt/s.span,s.ear
    v["clock"] += b
    v["hit"] += b
    v["soak"] += b
    if s.drop or f.pad["print"].pressed:
        v.update(soak=0.,turn=v["turn"]+1,start=e.beats)
        if s.drop and f.track and f.track.phrase:
            v["turn"] = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                            for j,p in enumerate(f.track.phrases) if p.time <= (f.track.elapsed or 0))
        v["stamp"][[v["which"],v["which"]^2]] = 1.
    age,t = v["soak"],v["clock"]
    n = e.beats-v["start"]
    turn, horizontal = n//8%2,n//16%2
    act = s.scene%3
    fresh = np.clip((13-age)/4,0,1)
    go = max(fresh,s.drive)
    v["low"] += (e.rumble-v["low"])*(1-np.exp(-b/.3))
    v["k"] = 0. if e.kick or s.drop else v["k"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    low,k,sn = v["low"],v["k"],v["snap"]
    press = np.exp(-k/.68)
    v["tilt"] += (.41*low*(1-2*turn)-v["tilt"])*(1-np.exp(-b/1.85))
    # New keys arrive on the small pitched sounds. The previous print
    # remains on the glass, in the colour it had when the note ended.
    v["stamp"] *= np.exp(-b/(5.+6*s.storm))
    if h.note or (h.on and abs(h.pitch-v["pitch"])>.185 and v["hit"]>.45):
        v["count"] += 1
        side = (v["count"]+turn)%2
        corner = side+2*(h.pitch>.43)
        if act==2:
            corner = (v["count"]//2 + 2*side)%4
        key = 2*corner+horizontal
        if key==v["which"]:
            key ^= 2
        v.update(which=key,hit=0.,pitch=h.pitch)
        v["cuts"][key],v["stamp"][key] = h.pitch,1.
    v["stamp"][v["which"]] = max(.55,v["stamp"][v["which"]])
    # The blue sheet bends about a diagonal. Let the lifted edge move
    # under the press instead of blinking the entire print on every kick.
    i,x,y = v["glass"],v["x"],v["y"]
    yaw = .54*np.sin(.119*t)+v["tilt"]+.49*press
    if act==1:
        yaw += 1.57
    d = x*np.cos(yaw)+y*np.sin(yaw)
    centre = .47*np.sin(.27*t)+.33*(1-2*turn)*(1-press)
    if act==2:
        d = abs(d)-.57
    width = .23+.21*low+.205*go+.41*fresh
    dist = abs(d-centre)
    paper = np.clip((width-dist)*8,0,1)
    texture = .69+.31*v["dust"]
    lay(rgb,i,c["prussian"],paper*texture*(.39+.48*go+.19*fresh))
    lay(rgb,i,c["paper"],np.clip((.105-abs(dist-width+.11))*16,0,1)*(.46+.49*press))
    # A slap of ultraviolet slides across the glass and runs down its edges.
    line = abs(v["line"]*(1-2*turn)+1.12-1.61*sn)
    lay(rgb,i,c["uv"],np.clip((.30-line)*12,0,1)*(.32+.62*go))
    lay(rgb,i,c["salt"],(line<.061)*(.18+.4*go))
    j,z = v["side"],v["z"]
    delay = v["sidepair"]*.35
    bead = abs(z-.78+1.41*k-delay)
    lay(rgb,j,c["paper"],np.clip((.41-bead)*9,0,1)*go*.76)
    bath = abs(z-.26*np.sin(t*.37+delay*6))
    lay(rgb,j,c["prussian"],(bath<.105+.205*low+.34*fresh)*(.17+.48*go))
    # A developing bath advances across the face, reversing the contrast
    # behind its edge. It recedes in the quiet and leaves just a thin stain.
    printed = age<15 or (s.drops and s.storm>.61 and (turn or act==1))
    negative = bool(printed) != f.pad["negative"].active
    rinse = v["turn"]>1 and age<16
    if age<12:
        edge = abs(v["line"]-1.4*np.cos(age*.73))
        lay(rgb,i,c["paper"],np.clip((.54-edge)*7,0,1)*.71)
        lay(rgb,i,c["salt"],(edge<.094)*.71)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Draw the faintest impression first so a fresh key always reads.
    for number in np.argsort(v["stamp"])[-3:]:
        a = v["stamp"][number]
        if a<.095:
            continue
        now = number==v["which"]
        i,u,rod,eye = v["keys"][number]
        pitch = v["cuts"][number]
        floatby = (.105+.14*low)*(1-press)*f.knob["float"]
        slide = floatby*(.5+.5*np.sin(t*.42+number)) if not fresh else 0.
        if rinse:
            slide += .24*np.sin(.37*age)**2
        q = u-slide
        # Leave the entire hollow bow intact while the shank slides.
        handle = (eye & (u<.29)) | ((u>=.21)&(u<.31))
        end = 1.03+.59*pitch+.13*low
        cuts = np.minimum(abs(q-end),abs(q-end+.29))
        tooth = (cuts<.087*f.knob["teeth"]) & ~rod
        shape = handle | (rod & (u>.27) & (q<end+.09)) | tooth
        active = max(np.exp(-v["hit"]/.62),h.level) if now else 0.
        strength = min(1.,a+.37*active+.16*fresh)
        mask = (u<end+.21+slide)
        exposure = s.hero_light*(.37+.63*min(1.,max(0.,s.togo/7)))
        if negative:
            rgb[i[mask]] *= 1-strength*.94
            lay(rgb,i,c["paper"],mask*(~shape)*strength*exposure*(.77+.38*fresh))
            lay(rgb,i,c["salt"],tooth*active*exposure*.62)
        else:
            rgb[i[mask]] *= 1-strength*.91
            lay(rgb,i,c["paper"],shape*strength*exposure*.94)
            lay(rgb,i,c["salt"],shape*strength*(.12+.69*active)*exposure)
        if rinse:
            lay(rgb,i,c["salt"],shape*strength*exposure*.88)
        if now:
            lay(rgb,i,c["salt"],handle*exposure*(.22+.73*active))
    rgb *= min(1.,.28+3.3*f.energy)*(1+.27*fresh)
