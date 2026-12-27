"""The Opioid Diaries. A grey-green poppy capsule nods on one thin stalk.
Every sung line leaves a silver cut. The beads that run from it turn brown.
The chorus opens all the seams together. The next time the two halves
split first, shaking loose a rattle of black seeds through the white."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "The Opioid Diaries", "artist": "The Offspring", "bpm": 171.55, "seconds": 181}
SWATCHES = {"husk":"#4d997c", "stalk":"#366858", "cut":"#c8edff",
            "milk":"#fff4da", "resin":"#a43d13", "dry":"#de8045"}
KNOBS = {"capsule":Knob(1,.63,1.32), "flow":Knob(1,.52,1.54)}
PADS = {"score":Pad("fire","cut"), "rattle":Pad("hold","dry")}


def setup(cube):
    a = Place(cube)
    x,y,z = cube.xyz01.T
    pods = []
    for k in (3,7):
        i = np.flatnonzero(a.gaps[:,k]<.61)
        pods.append((i,a.gaps[i,k],a.lane[i],cube.diagonals[i]))
    floor = np.flatnonzero(cube.rails & (y<.5))
    top = np.flatnonzero(cube.rails & (y>.5))
    post = np.flatnonzero(cube.posts)
    across = abs(x-.5)<abs(z-.5)
    return dict(hero=Hero("voice",380,970),score=Score(),x=x,z=z,y=y,post=post,
                top=top,floor=floor,pods=pods,arm=a.arm,grain=a.grain,
                lane=a.lane.astype(np.float32),outer=abs(cube.xyz[:,2])>1.16,
                low=np.flatnonzero(cube.corners & (y<.5)),along=np.where(across,x,z),
                clock=0.,beat=0,score_age=9.,kick=9.,snap=9.,stroke=0,voice=0.,
                stream=[],last=False,line=0.,side=0,shake=0.,bass=0.,split=False)


def ink(rgb,i,tone,power):
    j = np.flatnonzero(power>.01)
    rgb[i[j]] += tone*power[j,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",380,970),clock=0.,beat=0,score_age=9.,kick=9.,snap=9.,
                 stroke=0,voice=0.,stream=[],last=False,line=0.,side=0,shake=0.,bass=0.,split=False)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["clock"] += b
    v["score_age"] += b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    v["bass"] += (e.rumble-v["bass"])*(1-np.exp(-b/.11))
    v["voice"] = 1. if h.note else v["voice"]*np.exp(-b/.43)
    v["line"] = min(5.,v["line"]+b) if h.on else v["line"]*.87
    if s.drop:
        v.update(beat=e.beats,stroke=0,side=(s.drops-1)%2,split=s.drops%2==0,stream=[])
    t,n = v["clock"],e.beats-v["beat"]
    open_ = np.clip((10-s.since)/2,0,1)
    go = max(s.drive,open_,min(.57,1.7*f.energy))
    side = v["side"]
    # A cut on the release of a line or a fresh attack after a rest.
    # Short syllables only prick the rim, leaving the blade time to fall.
    release = v["last"] and not h.on and v["line"]>.33
    v["last"] = h.on
    cut = (release or h.note and v["score_age"]>4) and v["score_age"]>1.6
    all_four = s.drop or (e.beat and s.drops and s.storm>.6 and n%(4 if n//8%2 else 8)==0)
    if cut or all_four or f.pad["score"].pressed:
        v["stroke"] += 1
        v["score_age"] = 0.
        v["stream"] = v["stream"][-3:]+[[0.,side,all_four,h.pitch]]
    k,slap,bass = v["kick"],v["snap"],v["bass"]
    shake = max(float(f.pad["rattle"].held),e.crack*go,.52*e.thump*go)
    v["shake"] += (shake-v["shake"])*(1-np.exp(-b/.075))
    tremor = v["shake"]*np.sin(14*t)
    dry = min(1.,v["stroke"]/8)*(.92-.69*open_)
    fade = 1-.28*dry
    # Serrated leaves rise with bass pressure. On a kick the folded
    # leaf snaps out from the root in a wide copper fan.
    i = v["floor"]
    u = v["along"][i]
    foot = u if not side else 1-u
    front = v["z"][i]>.56
    if n//16%2:
        foot = 2*abs(u-.5)
    teeth = (foot*5+.38*bass+.14*tremor)%1
    leaf = (teeth<.41+.18*bass)*(foot<.3+.56*bass)
    ink(rgb,i,c["stalk"],leaf*front*(.59+.38*go)*fade)
    fan = abs(foot-1.24*k)
    ink(rgb,i,c["dry"],(fan<.16)*go*np.where(front,.87,.15))
    ink(rgb,i,c["milk"],(fan<.033)*go*front*.68)
    j = v["low"]
    ink(rgb,j,c["resin"],f.cube.diagonals[j]*(v["z"][j]>.5)*(.28+.69*bass)*go)

    # Stalk and dried runners on the opposite post. The snare pulls
    # the top of the seed case away from the stem in jagged strips.
    i = v["post"]
    front = v["z"][i]>.5
    root = ((v["x"][i]>.5)==bool(side)) & front
    y = 1-v["y"][i]
    lane = v["lane"][i]
    stem = root & v["outer"][i]
    ink(rgb,i,c["husk"],stem*(.45+.4*bass)*fade)
    rib = abs((y*3.3+.19*t-.18*bass)%1-.5)
    ink(rgb,i,c["resin"],(~root)*front*(rib<.059+.084*bass)*go)
    if slap<1.06:
        tear = abs(y+.13*lane-1.18*slap)
        ink(rgb,i,c["husk"],(tear<.18)*go*np.where(front,.91,.19))
        ink(rgb,i,c["cut"],(tear<.06)*front*go*.7)
    # A scored line extends along each rail from its closest joint.
    # The bitter brown band stays behind after the white lip passes.
    j = v["top"]
    a = v["arm"][j]
    cracks = abs((v["along"][j]*6+.22*tremor)%1-.5)
    ink(rgb,j,c["resin"],(cracks<.088)*(v["z"][j]>.45)*(.44+.43*dry)*go)
    ink(rgb,j,c["cut"],(cracks<.036)*min(1.,e.air*2.3)*go*max(0.,1-abs(f.audio.beat-.5)*5))
    if open_:
        for j in (v["floor"],v["top"]):
            dist = v["arm"][j]
            if v["split"]:
                dist = 1-dist
            ridge = abs(dist-(.31+.38*(1-np.cos(np.pi*s.since/2))))
            ink(rgb,j,c["milk"],(ridge<.104)*open_*.47)
            ink(rgb,j,c["dry"],(ridge>=.104)*(ridge<.20)*open_*.70*(v["z"][j]>.47))
    # Different streams run at slightly different speeds down each rod.
    # After the impact they drain, leaving a resin stain with black pits.
    for stream in v["stream"]:
        age,where,wide,pitch = stream
        stream[0] += b*f.knob["flow"]
        active = ((v["x"][i]>.5)==bool(where)) & front
        if wide:
            active = np.ones_like(front)
        fall = age*(.26+.13*pitch+.1*lane)+.105*age**2
        if wide and v["split"]:
            fall -= .47*(v["x"][i]>.5)
        gap = fall-y
        stain = (gap>.07)*(gap<.72)*(v["grain"][i]>.49)
        ink(rgb,i,c["resin"],stain*active*max(0.,1-age/4)*.82)
        bead = np.clip((.082+.043*wide-abs(gap))*28,0,1)
        ink(rgb,i,c["milk"],bead*active*np.where(front,.84,.39))
        if wide and age<3:
            ink(rgb,i,c["husk"],(abs(gap-.43)<.056)*.84)
    v["stream"] = [r for r in v["stream"] if r[0]<4]
    rgb *= s.light*fade*(.21+.79*np.clip(s.togo/8,0,1))

    # Grey-green globe, raised ribs, and a ring of notches around the
    # crown. Each vocal onset exposes a fresh pale arc just inside it.
    pair = bool(open_ or (s.storm>.62 and n//8%2))
    for index in ((side,1-side) if pair else (side,)):
        j,r,laces,diagonal = v["pods"][index]
        radius = (.29+.052*h.level+.044*bass+.036*tremor)*f.knob["capsule"]
        if index!=side:
            radius *= .84
        shell = radius-r
        pits = (r*20+laces+.42*tremor)%1
        rind = np.where((pits<.26) & (dry>.43),0.,.64+.27*(laces>.5))
        tone = c["husk"]*(1-dry)+c["dry"]*dry
        ink(rgb,j,tone,(shell>0)*rind*s.light)
        ink(rgb,j,c["stalk"],diagonal*(.45+.47*go)*s.light)
        pulse = max(h.level,v["voice"])
        ink(rgb,j,c["milk"],(abs(shell)<.026+.024*pulse)*(.30+.46*pulse)*s.hero_light)
        blade = abs(r-(.08+.48*v["score_age"]))
        ink(rgb,j,c["cut"],(blade<.066)*s.hero_light)
    np.minimum(rgb,.73,out=rgb)
    rgb *= min(1.,.16+3.45*f.energy)
