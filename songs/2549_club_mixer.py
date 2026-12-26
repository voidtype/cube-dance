"""A cement mixer for Club Mix. A kick ratchets the striped screw, a clap throws
blue stone across the mouth, and the riff tips a white scoop down a front chute.
The load rides up one side and folds back every bar. Reverse at the drop, pour
from both sides the next time and leave a slab behind when the drum stops."""
import numpy as np
from cube_dance.songkit import Place, Score, Hero

API = 1
SONG = {"title": "Club Mix", "artist": "Zedd", "bpm": 128.0, "seconds": 370}
SWATCHES = {"signal": "#ffdf00", "stone": "#143aff", "slurry": "#8195a3",
            "lime": "#fffef5", "chip": "#427aff"}


def setup(cube):
    g = Place(cube)
    x, y, z = g.x, g.y, g.z
    # Unroll a cylinder with its spindle above the right front corner.
    axial = .91*x+.36*y-.2*z
    seam = np.arctan2(.93*y-.37*x, .98*z+.19*x)/6.283185
    front = z>.76
    beam = cube.rails & (y<0)
    floor = np.flatnonzero(beam | ((y<-.72)&front))
    posts = np.flatnonzero(cube.posts | (g.corner & front))
    runs = []
    for side in [-1, 1]:
        # From the centre of the roof, down the chosen post and in to the centre.
        ix = np.flatnonzero(front & (x*side>=0))
        u = np.where(abs(y) > abs(x), np.where(y>0, abs(x),4-abs(x)), 2-y)
        runs.append((ix,u[ix]))
    return dict(score=Score(), h=Hero("lead",320,660), x=x, y=y, z=z, posts=posts,
                floor=floor, chute=runs, seam=seam, axis=axial,
                weight=np.where(front,1.,np.where(z>-.7,.62,.36)).astype(np.float32),
                gravel=((np.floor(10*x+3*y)+np.floor(7*y-2*z))%4!=1),
                front=front, roof=(y>.74)&(abs(x)<.8),
                spin=0., kick=9., snap=9., clock=0., first=0, side=0, pours=[])


def paint(rgb, c, v, idx=None):
    j = np.flatnonzero(v>.009)
    k = j if idx is None else idx[j]
    a = v[j].astype(np.float32)
    for i in range(3):
        rgb[k,i] += a*c[i]


def render(f, rgb):
    st, c = f.state, f.colour
    h = st["h"]
    s = st["score"].follow(f,h)
    e, dt = s.ear, f.dt/s.span
    if f.discontinuity:
        st.update(pours=[], kick=9., snap=9., first=0, spin=0.)
    if s.drop:
        st.update(spin=0., first=e.beats, pours=[[0,0,1.],[1,0,1.]])
    st["clock"] += dt
    st["kick"] = 0. if e.kick or s.drop else st["kick"]+dt
    st["snap"] = 0. if e.snap else st["snap"]+dt
    if e.snap:
        st["side"] ^= 1
    t = st["clock"]
    bars = e.beats-st["first"]
    block = bars//8
    phase = ((bars%4)+f.audio.beat)*.25
    slam = min(1.,max(0.,(10-s.since)*.5))
    power = max(s.drive,slam)
    live = min(1.,f.energy*4.)
    bass = min(1.,e.rumble)
    a = st["kick"]
    direction = -1 if s.storm>.58 else 1
    st["spin"] += direction*dt*(.045+.091*power+1.35*np.exp(-a/.145))
    x,y,z = st["x"], st["y"], st["z"]
    # A pair of narrower flights engage on alternate phrases. The far side
    # goes into shadow so the opposing diagonals are easy to read.
    teeth = (1.10,1.65,1.34,.86)[(s.scene+s.drops)%4]
    handed = -1 if block%4 >= 2 else 1
    pos = st["axis"]*teeth + handed*st["seam"]*(1+block%2) - st["spin"]
    gap = pos - np.rint(pos)
    # Only the exposed half of the drum catches the work light.
    facing = (y if block%2 else x)*handed + .37*z
    mouth = (facing > -.23-.52*slam) & ((z>-.77) | (power>.6))
    width = .048+.022*power+.022*e.thump+.018*slam
    fin = np.clip((width-abs(gap))*85+.5,0,1)
    shade = st["weight"]*mouth*(.39+.34*power+.25*slam)
    paint(rgb,c["signal"],fin*shade)
    tip = np.clip((.023-abs(gap-direction*(width+.049)))*90+.5,0,1)
    paint(rgb,c["lime"],tip*shade*(.6+.4*e.thump)*(z>.2))
    if a < .7:
        # The leading edge slams a wedge of empty space shut.
        jaw = np.clip((.13-.13*a-abs(gap+direction*(.26-.44*a)))*40,0,1)
        paint(rgb,c["signal"],jaw*st["front"]*(1-a/.7)*(.45+.56*power))

    # Bass loads the low side, then the whole weight falls in a quarter bar.
    lift = min(phase/.73,(1-phase)/.27)
    slope = 1 if (block+s.drops)%2 else -1
    ix = st["posts"]
    high = np.where(x[ix]*slope>0,lift,1.-lift)
    level = -.78 + (1.18*high+.27*bass)*(.33+.67*power)
    muck = np.clip((level-y[ix])*22,0,1)*np.clip((y[ix]-level+.13+.33*bass)*25,0,1)
    paint(rgb,c["slurry"],muck*(z[ix]>0)*(.28+.42*bass)*st["weight"][ix],ix)
    # A shovelful of stones scatters on the opposite diagonal on each clap.
    b = st["snap"]
    if b<1.1:
        side = 1 if st["side"] else -1
        d = 1.-y+.52*(1-side*x)+.65*(1-z)
        chips = np.clip((.36-abs(d-.28-3.5*b))*16,0,1)*st["gravel"]*(z>-.35)
        paint(rgb,c["stone"],chips*(1-b/1.1)*(.53+.67*power))
    hat = max(0.,1-abs(f.audio.beat-.51)*5)
    paint(rgb,c["chip"],st["roof"]*(abs(gap)>.32)*e.air*hat)

    # Pour along the floor from the discharge end. On the second drop
    # twin pours meet at the centre, on the third the slab breaks into tiles.
    ix = st["floor"]
    u = x[ix]*slope
    span = 1-u if s.drops<2 else 1-abs(u)
    if s.drops>=3:
        span = np.abs(u*3-np.rint(u*3))*2
    pool = np.clip((.06+.65*max(s.storm,slam)+.21*bass-span)*16,0,1)
    tail = bool(f.track and f.track.phrase and f.track.phrase.kind=="outro")
    if tail and s.drops:
        pool = np.maximum(pool, np.clip((1.-power)*2+z[ix]-.8,0,1))
    paint(rgb,c["slurry"],pool*(z[ix]>-.46)*(.28+.55*slam+.21*bass),ix)
    rgb *= live*s.light*(.28+.72*min(1.,max(0.,s.togo/8)))*(1-.27*h.shine)

    # Scoop and chute. Short, high notes drop most steeply, leaving a
    # cobalt lining exposed behind a blunt, white mass of cement.
    if h.note and s.since>.42:
        side = int(h.pitch>.46) ^ (block%2)
        st["pours"] = st["pours"][-1:]+[[side,0.,h.pitch]]
    st["pours"] = [q for q in st["pours"] if q[1]<1.8]
    for q in st["pours"]:
        q[1] += dt
        side, age, pitch = q
        dist = .22+(1.5+pitch)*age+1.22*age**2
        ix,u = st["chute"][int(side)]
        behind = dist-u
        mass = np.clip((.24+.16*pitch-abs(behind))*30,0,1)
        lining = np.clip((1.0-behind)*1.25,0,1)*(behind>.25)
        paint(rgb,c["stone"],lining*.86*live*s.hero_light,ix)
        paint(rgb,c["lime"],mass*live*s.hero_light,ix)
