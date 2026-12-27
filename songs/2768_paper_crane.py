"""Simple Beginnings. A sheet of warm paper lies on the floor. A note
takes one corner to another and a blue thumb presses the crease flat.
Fold by fold the sheet stands on its point. Pull the tail and it becomes
a crane: the two wings open, beat twice and lift it through the roof.
It banks on a snare, cranes its vermilion beak to the lead, then at the
second drop a second bird unfolds upside down in its reflection."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title":"Simple Beginnings","artist":"Fred V","bpm":174.0,"seconds":310}
SWATCHES = {"paper":"#ffe4ac","fold":"#3b90ff","edge":"#fff9e4","beak":"#ff3016","silk":"#ff8051"}
KNOBS = {"wingspan":Knob(1,.58,1.36),"bank":Knob(1,0,1.8)}
PADS = {"takeoff":Pad("fire","paper"),"reflection":Pad("toggle","fold")}


def setup(cube):
    x,y,z = cube.xyz.T/1.3
    face = np.flatnonzero((z>.78) & (cube.posts | cube.corners | cube.rails))
    # A continuous arc from the centre of the bottom rail, up each
    # front pillar, round the shoulder, to the middle of the roof.
    u = np.where(abs(x)>abs(y),2+y,np.where(y>0,4-abs(x),abs(x)))
    sheet = np.flatnonzero(y<-.8)
    flanks = np.flatnonzero((abs(x)>.79) & (abs(z)<.8))
    return dict(score=Score(),lead=Hero("lead",370,1330),face=face,u=u[face],
                sign=np.sign(x[face]),rib=(abs(y[face])> .94)|(abs(x[face])>.94),
                sheet=sheet,rim=np.maximum(abs(x[sheet]),abs(z[sheet]))>.94,
                diag=cube.diagonals,side=flanks,x=x,y=y,z=z,
                t=0.,age=9.,pitch=.48,stage=0,travel=0.,sideways=1,press=0.,
                snapped=9.,kick=9.,turn=1,power=0.,flight=0.,wing=0.,
                start=0,other=False,launch=99.,bend=0.,after=np.zeros((cube.n,3),np.float32))


def paint(rgb,i,c,w):
    j = np.flatnonzero(w>.008)
    a = i[j]
    for k in range(3):
        rgb[a,k] += w[j]*c[k]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(lead=Hero("lead",370,1330),t=0.,age=9.,pitch=.48,stage=0,travel=0.,
                 sideways=1,press=0.,snapped=9.,kick=9.,turn=1,power=0.,
                 flight=0.,wing=0.,start=0,other=False,launch=99.,bend=0.)
        v["after"].fill(0)
    h = v["lead"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    if s.drop or f.pad["takeoff"].pressed:
        if s.drop:
            later = s.drops>1
            if f.track and f.track.elapsed is not None and f.track.phrases:
                later |= any(p.kind=="chorus" and p.time<f.track.elapsed-16*s.span for p in f.track.phrases)
            v.update(other=later,start=e.beats,stage=0)
        v.update(launch=0.,t=0.,flight=1.,wing=0.,bend=0.)
    else:
        v["launch"] += b
    v["t"] += b
    time,count = v["t"],e.beats-v["start"]
    v["age"] += b
    v["snapped"] = 0. if e.snap else v["snapped"]+b
    v["kick"] = 0. if e.kick or s.drop else v["kick"]+b
    if e.snap:
        v["turn"] *= -1
    k,clap = v["kick"],v["snapped"]
    v["power"] += (e.rumble-v["power"])*(1-np.exp(-b/.14))
    low = v["power"]
    launch = v["launch"]
    opening = min(1.,max(0.,(12-launch)/3))
    second = v["other"] ^ f.pad["reflection"].active
    # A bass-free middle eight has time to fold a new sheet.
    fly = max(opening,s.drive if s.drops and s.calm<5 else 0.)
    v["flight"] += (fly-v["flight"])*(1-np.exp(-b/(.55 if fly>.5 else 2.5)))
    bird = v["flight"]
    go = max(opening,s.drive)
    phase = (s.scene+int(second))%4
    press = h.note or (h.on and abs(h.pitch-v["pitch"])>.146 and v["age"]>.24)
    if press:
        v.update(age=0.,pitch=h.pitch,sideways=-v["sideways"],press=1.)
        if bird<.45:
            v["stage"] = min(5,v["stage"]+1)
    v["press"] *= np.exp(-b/.65)
    hit = max(v["press"],h.level)
    v["travel"] += ((.28+.52*v["pitch"])-v["travel"])*(1-np.exp(-b/.14))
    x,y,z = v["x"],v["y"],v["z"]
    i,u,hand = v["face"],v["u"],v["sign"]
    live = min(1.,.15+3.9*f.energy)
    crease = .22+.78*min(1.,max(0.,s.togo/8))
    # A sheet lying flat, then one edge folded back on itself. The
    # diagonal travels further on each group of notes, leaving less paper.
    if bird<.97:
        stage = min(v["stage"],int(time/6)+int(s.drops>0)*2)
        fold = max(stage/5.,e.lift)
        j = v["sheet"]
        diagonal = x[j]*(1 if stage%2 else -1)+.63*z[j]
        edge = 1.8-fold*2.52+.17*np.cos(time*.71)
        visible = (diagonal<edge) & (v["rim"] | (z[j]>.8))
        base = (1-bird)*(.52+.3*low)
        paint(rgb,j,c["paper"],visible*base)
        paint(rgb,j,c["fold"],(abs(diagonal-edge)<.18)*base*1.35)
        # A broad turned-up flap and its thin blue return. In the build
        # they meet as a narrow kite above one front corner.
        flip = (1-np.cos(np.pi*min(1.,v["age"]/.94)))/2
        left = hand==v["sideways"]
        lift = np.where(left,flip,1-flip)
        peak = .67+fold*(.39+lift*(.6+v["travel"]))
        width = .48-.22*fold+.12*low
        flap = (u<peak) & (u>peak-width*1.9)
        paper = (1-bird)*min(1.,time/4+int(s.drops>0))
        paint(rgb,i,c["paper"],flap*paper*(.4+.38*lift))
        paint(rgb,i,c["fold"],(abs(u-peak)<.12)*paper)
        paint(rgb,i,c["edge"],(abs(u-peak+.05)<.19)*left*hit*paper)
        paint(rgb,i,c["silk"],(abs(u-.92)<.22)*v["diag"][i]*paper*fold)
        # The paper's underside is blue. A second diagonal unfolds
        # along the deeper strips when the flap leaves the floor.
        back = (u>peak+.19) & (u<peak+.24+.93*fold) & (~v["rib"])
        paint(rgb,i,c["fold"],back*paper*(.36+.42*lift))
    # Kick pulls the tail tight. The bass determines the fan of paper
    # either side of its red seam. Snare flicks the two back corners up.
    j = v["side"]
    cut = z[j]-.74+1.68*k
    snap = z[j]+.66-1.84*clap
    under = y[j]<0
    paint(rgb,j,c["silk"],under*(abs(cut)<.31+.15*low)*go)
    paint(rgb,j,c["fold"],(~under)*(abs(snap)<.39)*go)
    paint(rgb,j,c["edge"],(~under)*(abs(snap-.42)<.08)*go)
    tail = abs(u-.12-1.23*k)
    paint(rgb,i,c["beak"],(tail<.28)*(u<1.1)*go)
    paint(rgb,i,c["paper"],(u<.2+.57*low)*go*.71)
    if bird>.02:
        # Open from the two feet, flap twice, then coast above the DJ.
        # During flight the leading and trailing edges bank separately.
        v["wing"] += b*(.25 if phase in (0,2) else .125)
        v["bend"] += (.48*v["turn"]*e.crack-v["bend"])*(1-np.exp(-b/.125))
        flap = np.sin(2*np.pi*v["wing"])
        lean = v["bend"]+.19*np.sin(time*.52)
        if launch<8:
            height = 1.46+1.04*min(1.,launch/.95)
            height += .68*np.sin(np.pi*min(4.,max(0.,launch-1))) + 1.22*min(1.,max(0.,(launch-5)/2))
            lean *= .35
        else:
            height = 2.22+.73*flap+.31*np.sin(time*.36)
            if phase==2:
                height = 2.4+.73*np.cos(time*.51)
                lean += .48*flap
            elif phase==3:
                height = 2.05+.94*abs(flap)
        bank = hand*lean*f.knob["bank"]*(1-2*(count//8%2))
        front = height+bank+.34*e.thump
        chord = (.6+.58*low+.36*opening)*f.knob["wingspan"]
        # Folds alternate above and below the leading edge on each
        # longitudinal strip. Leave a sharp dark slit in the wing.
        d = front-u+.15*v["rib"]
        cover = (d>-.23) & (d<chord) & (abs(d-.43*chord)>.079)
        paint(rgb,i,c["paper"],cover*bird*(.69+.23*opening))
        paint(rgb,i,c["fold"],(abs(d+.21)<.116)*bird)
        paint(rgb,i,c["silk"],(abs(d-chord)<.18)*bird)
        # Fan the blue underside open above the two shoulders.
        crown = (u>3.05) & (u<3.17+.73*opening+.46*e.crack+.12*low)
        paint(rgb,i,c["fold"],crown*bird*(.53+.32*opening))
        if second:
            reflected = 4-u-height+bank
            shadow = abs(reflected)<.36
            rgb[i[shadow]] *= .24
            paint(rgb,i,c["fold"],shadow*bird*.87)
            paint(rgb,i,c["edge"],(abs(reflected+.44)<.082)*bird*.71)
        # The points of the wings project onto the side walls at
        # each extreme of their stroke.
        tip = np.where(under,1.,3.)
        joint = height+lean*np.sign(x[j])-tip
        along = .89-z[j]
        wing = (abs(joint)<.42+.34*opening) & (along<.52+low+.38*opening)
        paint(rgb,j,c["paper"],wing*bird*.77)
        paint(rgb,j,c["fold"],(abs(joint+.19*along)<.11)*bird)
    rgb *= s.light*crease*(1-.2*h.shine)
    # The long neck hinges at a shoulder. On every attack the beak
    # pokes out, and the two rods of the neck change places.
    if bird>.02:
        neck = (hand>0)==bool((count//16+int(second))%2)
        head = 2.51+1.26*v["travel"]+.38*hit
        reach = head-u
        inside = v["rib"] ^ (v["sideways"]>0)
        beak = neck & (reach<.14) & (reach>-.26)
        shaft = neck & (reach>.14) & (reach<1.08) & inside
        rgb[i[beak]] *= .04
        shine = s.hero_light*bird
        paint(rgb,i,c["edge"],shaft*shine*(.55+.43*hit))
        paint(rgb,i,c["beak"],beak*shine*(.77+.54*hit))
        paint(rgb,i,c["edge"],(abs(reach-.075)<.04)*neck*shine*hit)
    rgb *= live
    # A short afterimage softens the abrupt change of area as the wing
    # crosses a joint. Keep the paper below saturation when folds overlap.
    np.minimum(rgb,.83,out=rgb)
    np.maximum(rgb,v["after"]*np.exp(-b/.17),out=rgb)
    v["after"][:] = rgb
