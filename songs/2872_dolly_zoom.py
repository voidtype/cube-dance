"""Better Perspective. Hold one peach point dead still on the front sill.
Jinadu's vowels scatter lens ghosts above it. Behind it, four real rows of
truss become successively smaller lilac windows in a dolly zoom. At the drop
the corridor telescopes shut and morning comes right through the glass.
The later verse keeps the sun but lets the corridor breathe again."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "Better Perspective", "artist": "Technimatic/Jinadu", "bpm": 174., "seconds": 275}
SWATCHES = {"point":"#ff9661", "glass":"#9e73ff", "far":"#4322d5",
            "day":"#ffcd42", "glint":"#fff4c6"}
KNOBS = {"focal length": Knob(1., .42, 1.7), "aperture": Knob(1., .52, 1.38)}
PADS = {"dolly": Pad("fire","day"), "flare": Pad("hold","point")}


def setup(cube):
    x,y,z = cube.xyz.T.astype(np.float32)
    # A square has an inner and outer outline on both faces of each truss.
    # Follow the contour straight through a corner, leaving its cross unlit.
    inset = np.maximum(abs(x),abs(y))
    face = abs(z)>.98
    trim = cube.corners & ~cube.diagonals & (abs(z)>1.25) & (inset>1.27)
    borders = face & (cube.edges | trim)
    layer = (z<0)*2 + (abs(z)<1.15).astype(int)
    along = np.where(abs(x)>abs(y),y,x)
    # The long axes are where the corridor actually has depth.
    long = np.flatnonzero(~face & cube.rails)
    front = np.flatnonzero(face & (z>0) & cube.edges)
    outline = np.flatnonzero(borders)
    sill = (z>.98) & (y<-.98) & cube.rails
    lip = np.flatnonzero(sill & (abs(x)<.115))
    return dict(score=Score(),hero=Hero("voice",280,960), front=front, long=long,
                outline=outline, layer=layer[outline], inset=inset[outline],
                arm=np.minimum(abs(along[outline]),1.), top=y[outline]>0,
                upright=cube.posts[outline], left=x[outline]<0, x=x, y=y, z=z,
                shade=np.flatnonzero(sill & (abs(x)<.22)), jamb=np.flatnonzero((z>.98)&cube.posts), lip=lip, tick=0., travel=0.,
                rail=(1-z[long])*.5, lens=[], near=0., snap=9., kick=9., age=99.,
                start=0, sign=1, bass=0., focal=0.)


def draw(rgb, i, tone, a):
    j = np.flatnonzero(a>.012)
    if j.size:
        rgb[i[j]] += a[j,None].astype(np.float32)*tone


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lens=[],age=99.,snap=9.,kick=9.,near=0.,start=0,hero=Hero("voice",280,960))
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["tick"] += b
    v["age"] += b
    if s.drop or f.pad["dolly"].pressed:
        v.update(age=0.,start=e.beats,travel=0.)
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if e.snap:
        v["sign"] *= -1
    n = e.beats-v["start"]
    reverse = n//8%2
    split = n//16%2
    act = n//32%3
    age,t = v["age"],v["tick"]
    lock = np.clip((10-age)/3,0,1)
    drive = max(s.drive, lock)
    k,sh = v["kick"], v["snap"]
    v["bass"] += (min(1.,e.rumble)-v["bass"])*(1-np.exp(-b/.22))
    bass = v["bass"]
    v["near"] += (h.pitch-v["near"])*(1-np.exp(-b/.37))
    v["travel"] += b*(.22+.67*drive+.42*bass)*(-1 if reverse else 1)
    if h.note or f.pad["flare"].pressed:
        v["lens"] = v["lens"][-2:]+[[0.,h.pitch,v["sign"]]]
    # The vanishing point draws back in the build. At the cut all four
    # picture planes register on the front, outside to inside, in one beat.
    push = max(0.,1-s.togo/24)
    v["focal"] += ((.18+.49*bass+.34*push)-v["focal"])*(1-np.exp(-b/.46))
    zoom = v["focal"]*f.knob["focal length"]
    day = max(lock, s.storm if s.drops else 0., .30 if s.drops else 0.)
    i = v["outline"]
    layer, arm = v["layer"],v["arm"]
    outer = v["inset"]>1.15
    post = v["upright"]
    vertical = post if not split else ~post
    swing = .5+.5*np.sin(np.pi*t/4)
    # Brackets at four distances. Bass draws out the jambs while the
    # shorter edges recede. Each layer slips behind the last.
    phase = v["travel"]*.33 + layer*.25
    extent = .31+.27*np.sin(phase*3.14159)+.28*zoom
    extent += np.where(vertical,.19*bass,-.14*bass)
    if act==1:
        extent += np.where(v["left"] ^ bool(reverse),.25,-.23)
    elif act==2:
        extent += np.where(v["top"],swing-.46,.46-swing)*.66
    extent = np.clip(extent*f.knob["aperture"],.12,.98)
    # The focus alternates between corner brackets and their negative.
    opening = arm if not reverse else 1-arm
    frame = np.clip((opening+extent-1)*24+.5,0,1)
    if lock:
        shut = np.clip(1.6*age+.38*(layer-1),0,1)
        frame = frame*(1-lock)+lock*np.where(layer<2, np.maximum(shut,frame), 1-shut)
    # The floor receives the plane after it clears the last depth marker.
    run = abs(arm-(1.06-1.48*k))
    foot = ~v["top"] & ~post & (layer<2) & (k<.84)
    frame = np.where(foot, frame*(1-.76*np.clip(1.8-run*5,0,1)), frame)
    draw(rgb,i,c["point"],foot*np.clip(1.33-run*8,0,1)*drive)
    chord = (outer == (layer%2==0)) | ((layer==0) & (lock>.2))
    # The base has a single row. Keep the bottom of the inner frame.
    chord |= (~v["top"] & ~post & (layer==1))
    tone = c["glass"]*(1-day) + c["day"]*day
    draw(rgb,i,tone,frame*chord*(layer<2)*(.53+.26*drive+.18*lock))
    draw(rgb,i,c["far"],frame*chord*(layer>=2)*(.49+.26*drive))
    # Kick launches a new plane outwards. Marks compress geometrically
    # towards the back, then race forward and disappear into the jamb.
    i,d = v["long"],v["rail"]
    q = np.log1p((1-d)*(1+zoom*3))/np.log(2+zoom*3)
    teeth = q*(2.4+1.45*zoom)+v["travel"]
    spacing = abs(teeth-np.rint(teeth))
    burst = 1-d if age<2 or reverse else d
    bar = np.clip(1.4-abs(burst-1.6*k+.07)*6.4,0,1)
    draw(rgb,i,c["far"],(spacing<.13)*(.48+.44*drive)*(1-.90*lock))
    draw(rgb,i,tone,bar*(.31+.68*drive))
    # The clap pulls a shutter across both posts. With the glass square on,
    # the sun cuts an oblique stripe across the frame from the opposite side.
    i = v["jamb"]
    tilt = v["x"][i]*(.18 if not split else .48)
    slit = abs(v["y"][i]+tilt-v["sign"]*(1.04-2.55*sh))
    draw(rgb,i,c["glint"],np.clip(1.3-slit*3.2,0,1)*(.32+.57*drive)*max(0.,1-sh))
    i = v["front"]
    if day>.08:
        edge = v["y"][i]+.64*v["x"][i]
        shaft = abs(edge-1.53*np.sin(age*.78))
        draw(rgb,i,c["day"],np.clip(1.38-shaft*3,0,1)*day*.69)
    rgb *= s.light*(.26+.74*min(1.,max(0.,s.togo/8)))*(1-.22*h.shine)
    # Ghost images spread out on the opposite rail for each sung vowel.
    # The original pin stays the same size even at maximum zoom.
    x,y = v["x"][i],v["y"][i]
    for ghost in v["lens"]:
        a,p,sign = ghost
        ghost[0] += b
        radius = .14+(1+.64*p)*a
        off = abs(x+.14*sign)-radius
        twin = np.clip(1.25-abs(off)*5,0,1)*(y>.98)
        draw(rgb,i,c["point"],twin*max(0.,1-a*.69)*s.hero_light)
    v["lens"] = [g for g in v["lens"] if g[0]<1.4]
    iris = abs(abs(x)-(.16+v["near"]*.72))
    focus = np.clip(1.25-iris*7,0,1)*(y>.98)
    draw(rgb,i,c["glint"],focus*max(h.level,float(f.pad["flare"].held))*s.hero_light)
    rgb[v["shade"]] = 0.
    i = v["lip"]
    rgb[i] = c["point"]*(1.+.24*h.level)*max(.21,s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
