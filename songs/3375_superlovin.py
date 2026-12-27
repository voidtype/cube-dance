"""Peacock satin and two straining rows of pearl snaps. Each call undoes
one and sends it skittering off. The drop bursts the seams in a spray of
pearls, turning out the enormous lime lapels of a disco shirt. The shoulders
trade shrugs with the drums. Next time the cuffs go first."""
import numpy as np
from cube_dance.songkit import Place, Hero, Score

API = 1
SONG = {"title": "Superlovin", "artist": "MarkFunk, Danny Cruz", "bpm": 122.0, "seconds": 318}
SWATCHES = {"satin": "#0085ed", "fold": "#1034cd", "silk": "#00e5bf",
            "lining": "#bdfa0a", "pearl": "#f5ffda"}


def setup(cube):
    a = Place(cube)
    x,y,z = (cube.xyz / 1.30).T
    # Two folded lengths, measured from the centre of the collar over
    # each shoulder to the bottom hem. The arms extend back from the folds.
    face = np.flatnonzero(z>.815)
    u = np.where(a.post,2-y,np.where(y>0,abs(x),4-abs(x)))
    # Spread the crossed lacing over the bend, so pearls roll smoothly
    # around it instead of lighting an entire corner in one frame.
    bend = .5*(abs(x)-abs(y))
    u = np.where(a.corner,np.where(y>0,1.+bend,3.-bend),u)
    arm = np.flatnonzero((abs(x)>.78)&(z<=.815))
    sleeve = np.where(a.post,2-y,np.where(y>0,1-z,5+z))
    return dict(score=Score(), hero=Hero("lead",395,1270), face=face, u=u[face],
                side=np.sign(x[face]), crease=(.94-z[face])*1.55,
                arm=arm, sleeve=sleeve[arm], hand=np.sign(x[arm]),
                flip=1, clock=0., kick=2., clap=2., sway=0., bass=0., pulse=2.,
                pearls=[], pop=0, loose=0., call=1., beat=0, hip=1)


def render(f,rgb):
    st,c = f.state,f.colour
    h = st["hero"]
    s = st["score"].follow(f,h)
    e,db = s.ear,f.dt/s.span
    if f.discontinuity:
        st.update(clock=0., kick=2., clap=2., sway=0., bass=0., pulse=2.,
                  pearls=[], pop=0, loose=0., call=1., beat=0, hip=1, flip=1)
    if e.kick:
        st["hip"] *= -1
    st["kick"] = 0. if e.kick else st["kick"]+db
    st["clap"] = 0. if e.snap else st["clap"]+db
    st["clock"] += db
    st["beat"] += int(e.beat)
    if s.drop:
        st.update(beat=0, pop=0, pearls=[])
        for i in range(6):
            st["pearls"].append([1.32+.27*i,(-1)**i,(-1)**(i//2)*(.68+.14*i),0.])
    if h.note:
        st["pop"] = (st["pop"]+1)%12
        st["flip"] *= -1
        st["call"] = 1.34+.265*(st["pop"]//2)
        st["pulse"] = 0.
        st["pearls"].append([st["call"],st["flip"],(1.1+h.pitch)*(-1 if h.pitch>.32 else 1),0.])
    st["pulse"] += db
    kick = np.exp(-st["kick"]/.40)
    clap = np.exp(-st["clap"]/.39)
    shot = np.exp(-st["pulse"]/.5)
    st["bass"] += (e.rumble-st["bass"])*(1-np.exp(-db*6))
    bass = st["bass"]
    party = s.drops>0 and (s.since<16 or s.storm>.53 and s.togo>16 and s.calm<4)
    st["loose"] += (float(party)-st["loose"])*(1-np.exp(-db/(.12 if party else 2.)))
    loose = st["loose"]
    go = max(s.drive,.9*loose)
    flung = np.clip((10-s.since)*.5,0,1)
    lift = np.clip((s.togo-1)/7,0,1) if s.since>12 else 1.
    power = (.26+.74*min(1.,f.energy*3.5))*s.light*(.32+.68*lift)
    block = st["beat"]//8
    mirror = (s.drops%2==0 and s.drops>0) ^ (block//4%2==1)
    swing = st["hip"]*(1 if block%2 else -1)
    st["sway"] += (swing*(.23+.24*bass)-st["sway"])*(1-np.exp(-db*5))
    side,u = st["side"],st["u"]
    v = 4-u if mirror else u
    # Shoulder pads in blue satin with a crease across the grain. The bass
    # tugs one side tighter and makes the other billow out.
    lean = st["sway"]*side*go
    centre = 1.+lean*.65+.16*np.sin(st["clock"]*1.5)*side
    spread = .33+.19*bass+.12*kick+.12*loose
    gap = v-centre+st["crease"]
    body = abs(gap)<spread
    gloss = np.clip(1-abs(gap+.13-.28*shot*side*st["flip"])*4.3,0,1)
    front = (body[:,None]*(c["satin"]*(.57+.28*go)+gloss[:,None]*c["silk"]*.48))
    # As the first snap lets go a black wedge tears right through each
    # shoulder. A sharp point of green silk folds out below the opening.
    cut = .10+.18*clap+.06*bass
    if loose>.015:
        front *= (1-loose*(abs(gap)<cut))[:,None]
        flap = .33+.39*bass+.37*flung+.21*(side==swing)*kick
        if block//2%2:
            flap += .3*clap*side
        end = centre+cut+flap
        lapel = (gap>cut) & (v+st["crease"]<end)
        front[lapel] = c["lining"]*(.65+.28*flung)*loose+front[lapel]*(1-loose)
        front += (abs(v-end)<.085)[:,None]*c["pearl"]*loose*(.48+.38*clap)
    # One missing stud for each sung answer. A thin seam tears after it.
    snap = (u-1.34)/.265
    studs = (abs(snap-np.rint(snap))<.19) & (snap>-.4) & (snap<5.4)
    undone = np.rint(snap)*2+(side>0) < st["pop"]
    front += (studs & ~undone)[:,None]*c["pearl"]*(1-loose)*(.68+.29*e.air)
    seam = (u>1.25)&(u<2.77)&(st["crease"]<-.094)
    front += seam[:,None]*c["fold"]*(1-loose)*.52
    # A kick swings the hem. The clap travels back along both sleeves and
    # comes out at the cuffs. Every other eight the kick takes both sides.
    cuff = 3.15+.4*side*st["sway"]+.40*kick
    hem = (abs(v-cuff)<.26+.12*bass) & ((side==swing)|(block%2==1)|(flung>.1))
    front += hem[:,None]*c["silk"]*(.42+.38*kick)*go
    sleeve = st["sleeve"]
    w = 6-sleeve if mirror else sleeve
    fold = abs(w-(.24+3.35*st["clap"]+.21*st["hand"]*swing))
    arm = (fold<.38+.14*clap)[:,None]*c["silk"]*.63*go
    bounce = abs(w-(5.7-2.8*st["kick"]))
    arm += (bounce<.27+.18*bass)[:,None]*c["fold"]*.91*go
    if loose>.02:
        crease = abs(w-(.55+.42*np.sin(st["clock"]*2.1+.8*st["hand"])))
        arm += (crease<.22+.17*flung)[:,None]*c["lining"]*loose*.65
    rgb[st["arm"]] += arm*power
    rgb[st["face"]] += front*power*(1-.17*shot)

    # Loose pearls skip between collar and hem, crossing the centre line.
    # The reflection stays on the stud until the note dies away.
    pearls = np.zeros_like(u)
    for bead in st["pearls"][-8:]:
        start,hand,rate,age = bead
        bead[3] += db
        if age>=2.6:
            continue
        pos = (start+rate*age+4)%8-4
        near = abs(u*side-pos*hand)
        near = np.minimum(near,8-near)
        radius = .077+.052*np.exp(-age*1.6)
        weight = np.clip((2.6-age)/1.7,0,1)
        np.maximum(pearls,np.clip((radius+.035-near)*14,0,1)*weight,out=pearls)
    st["pearls"] = [bead for bead in st["pearls"][-8:] if bead[3]<2.6]
    catch = (abs(u-st["call"])<.22) & (side==st["flip"])
    rgb[st["face"]] += (pearls[:,None]*c["pearl"]*.93+catch[:,None]*c["silk"]*
                        max(shot,h.level)*.87)*s.hero_light
