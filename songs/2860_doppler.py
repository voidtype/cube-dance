"""Two mouths on the front square. The singer pulls them apart leaving long violet vowels
and a stack of tight blue compression lines ahead of each lip. In the build the lines
bunch up until they touch. At the drop the mouths break through, outrunning a staircase
of shocks. On the second break the echo turns the corner and collides across the sides."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Supersonic (My Existence) [with Noisia, josh pan & Dylan Brady]",
        "artist": "Skrillex/Noisia/josh pan/Dylan Brady", "bpm": 172.0, "seconds": 164}
SWATCHES = {"lip":"#cafbff", "air":"#00bfff", "wake":"#6b0aff", "sub":"#3402ea"}
KNOBS = {"Mach": Knob(1., .35, 1.8), "Spacing": Knob(1., .6, 1.4)}
PADS = {"Break through": Pad("fire","air"), "Inhale": Pad("hold","wake")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).T
    # Signed distance round each face from the centre of its bottom rail.
    # Keep all the corner lacing in the same cross-section as the lips.
    u,v = x/np.maximum(.1,np.maximum(abs(x),abs(y))), y/np.maximum(.1,np.maximum(abs(x),abs(y)))
    loop = np.where(abs(u)>abs(v), np.sign(u)*(2+v), np.where(v<0,u,np.sign(u)*4-u))
    rims = np.flatnonzero((abs(z)>.77) & (cube.posts | cube.corners | (abs(x)<.78)))
    ribs = np.flatnonzero(cube.rails & (abs(x)>.78))
    return dict(hero=Hero("voice",390,970), score=Score(), rim=rims, ribs=ribs, z=z[ribs],
                up=y[ribs]>0, flank=np.sign(x[ribs]), p=loop[rims], back=z[rims]<0,
                y=y[rims], x=x[rims], spine=(abs(x[rims])+abs(y[rims])+abs(z[rims])-np.minimum(abs(x[rims]),abs(y[rims]))>1.87),
                seam=cube.diagonals[rims], speed=0., age=99.,
                clang=99., call=99., count=0, turn=0., bass=0., boom=99., way=1, origin=0,verse=0)


def mark(rgb, i, color, mask):
    sel = np.flatnonzero(mask>.012)
    rgb[i[sel]] += color * mask[sel,None]


def band(d,w):
    return np.clip((w-np.abs(d))*27+.5,0,1)


def render(f, rgb):
    a,c = f.state, f.colour
    if f.discontinuity:
        a.update(age=99.,clang=99.,call=99.,boom=99.,turn=0.,bass=0.,origin=0,verse=0,count=0,hero=Hero("voice",390,970))
    h = a["hero"]
    s = a["score"].follow(f,h)
    e,dt = s.ear,f.dt/s.span
    if s.drop:
        verse = s.drops
        if f.track and f.track.phrase:
            verse = sum(p.kind=="chorus" and (not j or f.track.phrases[j-1].kind!="chorus")
                        for j,p in enumerate(f.track.phrases) if p.time<=(f.track.elapsed or 0)+.12) or verse
        a.update(origin=e.beats,turn=0.,verse=verse,way=1 if verse%2 else -1)
    n = e.beats-a["origin"]
    a["boom"] = 0. if s.drop or f.pad["Break through"].pressed else a["boom"]+dt
    a["age"] = 0. if e.kick or s.drop else a["age"]+dt
    a["clang"] = 0. if e.snap else a["clang"]+dt
    a["call"] += dt
    if h.note or (h.on and abs(h.pitch-a.get("pitch",.4))>.19 and a["call"]>.3):
        a.update(call=0.,count=a["count"]+1,pitch=h.pitch)
    punch = max(0.,1.-a["call"]*1.8)
    voice = max(punch,h.level)
    a["bass"] += (e.rumble-a["bass"])*(1-np.exp(-dt/.18))
    bass = min(1.,a["bass"])
    blast = min(1.,max(0.,(10.-a["boom"])/2))
    go = max(s.drive,blast)
    fast = blast or (s.storm>.64 and s.drops and go>.4)
    second = a["verse"]>0 and a["verse"]%2==0
    act = (s.scene+second)%3
    # Doppler shift. The space between waves shrinks before the break.
    before = min(1.,max(0.,s.togo/8))
    width = (.37+.18*bass+.08*voice)*f.knob["Spacing"]*(.55+.45*before)
    pace = (.13+.32*go+.29*voice+.28*e.thump) if not fast else (.86+.74*bass+.33*punch)
    a["speed"] += (pace-a["speed"])*(1-np.exp(-dt/.22))
    direction = a["way"]*(-1 if f.pad["Inhale"].held else 1)
    a["turn"] += dt*direction*a["speed"]*f.knob["Mach"]
    i,p,back = a["rim"],a["p"],a["back"]
    # Rotate the axis of collision by a quarter turn after each answer.
    pivot = (2*((n//16)%4) if act!=2 else 2*((n//8)%4)) + 2*second
    q = p-pivot
    axis = np.abs(q-8*np.rint(q/8))
    if n//8%2:
        axis = 4-axis
    travel = np.where(back, -a["turn"]+2, a["turn"])
    d = (axis-travel)*direction
    d -= 4*np.rint(d/4)
    # One long exhalation on the chosen side. In the chorus both wake trains
    # stream backwards. The pressure front becomes a pair of separated teeth.
    focus = (a["x"]>0)==bool(a["count"]%2)
    depth = np.where(back,(.29*go+.27*blast)*a["spine"]*(.18+.82*bool(fast)),1.).astype(np.float32)
    run = -d if fast else d
    wave = run/width
    folds = band(wave-np.rint(wave),.105+.035*bass)*(wave>.52)*(wave<2.35+go)
    throat = np.clip((d+.44+.39*bass+.26*voice)*6,0,1)*(d<-.28)
    if fast:
        throat = band(d-.48,.13+.08*bass) + .48*throat*(1-folds)
    mark(rgb,i,c["wake"],throat*depth*(.55+.36*go))
    mark(rgb,i,c["air"],folds*depth*(.44+.25*voice+.26*blast))
    # Snare shears the roof in half. The kick dents the bottom and then
    # the dent curls up the two posts, as a single continuous impact.
    r = np.abs(p)
    k,j = a["age"],a["clang"]
    if k<1.3:
        kick = band(r-(.26+2.18*k),.35+.18*bass)*min(1.,(1.3-k)*2.6)
        mark(rgb,i,c["sub"],kick*depth*(.16+.85*go))
    if j<1.1:
        snap = band(4-r-j*2.52,.28)*min(1.,(1.1-j)*2.)
        mark(rgb,i,c["air"],snap*depth*(.15+.65*go))
    # A cross-section through the sound tunnel. The upper pair split on
    # the snare, the lower pair extrude to the actual sub pressure.
    z,lid = a["z"],a["up"]
    side = a["flank"]
    echo = z if not second else abs(z)*2-1
    gap = echo-(.87-1.55*bass)+(.23*side if n//8%2 else 0)
    mark(rgb,a["ribs"],c["wake"],band(gap,.12+.20*bass+.13*blast)*(~lid)*(.20+.8*go))
    mark(rgb,a["ribs"],c["air"],band(echo-.86+2.55*j,.31)*lid*go*max(0.,1.-j))
    teeth = (echo+.22*side)*2.25
    mark(rgb,a["ribs"],c["lip"],band(teeth-np.rint(teeth),.105)*lid*min(.62,1.8*e.air)*go)
    if blast:
        shock = z + (.48*side if second else 0.) + a["boom"]*(1 if second else 1.5)
        mark(rgb,a["ribs"],c["air"],band(shock-np.rint(shock),.19)*blast*.82)
        mark(rgb,i,c["wake"],a["seam"]*blast*(~back))
    rgb *= s.light*(.22+.78*before)*(1.-.20*punch)
    # A note gives the lips a bright attack, the vowel holds them open.
    jaw = .16+.13*voice+.19*blast+.065*go
    lip = band(d,jaw)*depth
    mark(rgb,i,c["air"],lip*(.66+.32*go)*s.hero_light)
    mark(rgb,i,c["lip"],band(d,.062+.12*voice+.12*blast)*depth*(.24+.75*voice+.24*blast)*(.58+.42*focus)*s.hero_light)
    rgb *= min(1.,.16+3*f.energy)
