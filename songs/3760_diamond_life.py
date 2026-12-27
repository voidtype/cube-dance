"""Diamond life. A velvet presentation case with a champagne clasp opens
on an emerald-cut stone. The bass rocks it in the setting. Sade and the
sax catch one polished bevel at a time. The chorus tips the lid right back
and reveals the stepped cut, then a second stone underneath turning in reverse."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Place, Score

API = 1
SONG = {"title": "Smooth Operator - Single Version", "artist": "Sade", "bpm": 119.3, "seconds": 258}
SWATCHES = {"velvet": "#aa0723", "wine": "#ec1434", "gold": "#ffad42",
            "stone": "#00bd72", "water": "#62ffc2", "silk": "#fff2ca"}
KNOBS = {"carats": Knob(1., .86, 1.16), "turn": Knob(1., .18, 2.)}
PADS = {"polish": Pad("fire","silk"), "double": Pad("toggle","stone")}


def setup(cube):
    a = Place(cube)
    axis = np.argmin(np.abs(np.stack((a.x,a.y,a.z))),axis=0)
    # Facets meet at bevels. Their normals divide the face into octants.
    front = np.flatnonzero((a.z>0)&(cube.corners|(axis!=2)))
    x,y = a.x[front],a.y[front]
    # Flatten the depth of each truss a little, preserving the three
    # separate lines of a step cut on its inner, middle and outer rods.
    norm = np.maximum(abs(x),abs(y))
    factor = .56+.44/np.maximum(.5,norm)
    tray = np.flatnonzero(cube.rails & (axis==2))
    clasp = np.flatnonzero((axis==0)&cube.edges&(a.z>0))
    return dict(a=a, hero=Hero("voice",355,910), score=Score(fade=False),
                front=front, x=x*factor,y=y*factor, tray=tray, clasp=clasp,
                corners=np.flatnonzero(cube.corners&(a.z>0)),
                t=0., roll=0., turn=0., target=0., kick=9., snap=9., note=9.,
                started=0, side=1, face=0, last=.5, bass=0., lid=0., reveal=99.,
                shows=0, gleam=np.zeros(8,np.float32))


def add(rgb,i,tone,power):
    k = np.flatnonzero(power>.008)
    rgb[i[k]] += tone*power[k,None]


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("voice",355,910),t=0.,roll=0.,turn=0.,target=0.,kick=9.,snap=9.,
                 note=9.,started=0,face=0,bass=0.,lid=0.,reveal=99.,shows=0)
        v["gleam"][:] = 0
    h,a = v["hero"],v["a"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    v["t"] += b
    v["note"] += b
    v["reveal"] += b
    if e.snap:
        v["side"] *= -1
    v["kick"] = 0. if e.kick else v["kick"]+b
    v["snap"] = 0. if e.snap else v["snap"]+b
    if s.drop:
        v.update(started=e.beats,reveal=0.,shows=s.drops)
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["shows"] = max(s.drops,sum(p.kind=="chorus" and (not j or seq[j-1].kind!="chorus")
                                      for j,p in enumerate(seq) if p.time <= (f.track.elapsed or 0)+.15))
    if f.pad["polish"].pressed:
        v["reveal"] = 0.
    t,k,snap = v["t"],v["kick"],v["snap"]
    n = e.beats-v["started"]
    act = (n//32+v["shows"])%3
    backwards = n//8%2
    age = v["reveal"]
    show = min(1.,max(0.,(13-age)/3))
    drive = max(show,s.drive)
    bass = v["bass"] = v["bass"]+(e.rumble-v["bass"])*(1-np.exp(-b/.29))
    second = v["shows"]>=3 or f.pad["double"].active
    # The lid stays open during a long refrain. It closes slowly on a build.
    want = max(show,.65*drive+.2*h.held+.14*np.sin(t*.16))
    closing = 1-min(1.,max(0.,s.togo/9))
    v["lid"] += (want*(1-closing)-v["lid"])*(1-np.exp(-b/(.32 if show else 1.85)))
    lid = v["lid"]
    # The case lining folds back along the two side rails. Kick pushes
    # the lower velvet bolster forward, each brush of treble picks out braid.
    i = v["tray"]
    z,top,right = a.z[i],a.y[i]>0,a.x[i]>0
    stroke = max(0.,1-k/1.14)
    reach = np.where(top,.67-1.27*lid+.18*e.crack,.50-.94*stroke**2-.29*bass)
    gap = np.abs(z-reach)
    thick = .18+.085*bass+.06*show
    side = np.where(top,right==backwards,right!=backwards)
    add(rgb,i,c["velvet"],(gap<thick)*(.44+.52*drive)*(side | (top & (show>.4))))
    add(rgb,i,c["gold"],(abs(gap-thick)<.033)*(.34+.55*stroke+.32*e.air))
    # A two-piece clasp on the bottom, with its reflection in the lid.
    i = v["clasp"]
    x,y = a.x[i],a.y[i]
    slide = .10+.48*lid+.18*np.exp(-snap/.42)
    line = abs(abs(x)-slide)
    clasp = (line<.116)*(y<0)
    add(rgb,i,c["gold"],clasp*(.52+.42*e.crack))
    add(rgb,i,c["silk"],(line<.049)*(y>0)*(.21+.63*e.crack))
    i = v["corners"]
    left = a.x[i]*v["side"]>0
    choose = left ^ (a.y[i]>0)
    add(rgb,i,c["wine"],choose*(a.y[i]<0)*(.44+.54*e.crack)*(1-.86*lid))
    add(rgb,i,c["gold"],(~choose)*(a.y[i]>0)*f.cube.diagonals[i]*(.35+.58*e.crack))
    # Long legato phrases carry the same glint until the pitch changes.
    # Short calls turn the stone a little, with inertia after each syllable.
    if h.note or (h.on and v["note"]>.38 and abs(h.pitch-v["last"])>.19) or s.drop:
        jump = 1+int(3.95*h.pitch)
        v["face"] = (v["face"]+(-jump if backwards else jump))%8
        v["gleam"][v["face"]] = 1.
        v["note"],v["last"] = 0.,h.pitch
        v["target"] += (.16+.19*h.pitch)*(-1 if backwards else 1)
    v["gleam"] *= np.exp(-b/.85)
    v["gleam"][v["face"]] = max(v["gleam"][v["face"]],.72*h.level)
    v["turn"] += (v["target"]-v["turn"])*(1-np.exp(-b/.43))
    v["roll"] += b*f.knob["turn"]*(.043+.10*drive+.09*show)*(1 if act!=1 else -1)
    spin = v["roll"]+v["turn"]+.51*lid
    i = v["front"]
    X,Y = v["x"],v["y"]
    for under in range(1+int(second or (n//16%2 and drive>.6))):
        angle = (.65-spin if under else spin)
        co,si = np.cos(angle),np.sin(angle)
        u = (co*X+si*Y)*(1.05+.095*np.sin(t*.34))
        w = (co*Y-si*X)*(.91+.13*bass)
        # Eight planes, four broad flats and four diagonal cuts.
        diag = .735*(abs(u)+abs(w))
        d = np.maximum(np.maximum(abs(u),abs(w)),diag)
        face = np.where(diag>np.maximum(abs(u),abs(w)),
                        np.where(w>0,np.where(u>0,1,3),np.where(u>0,7,5)),
                        np.where(abs(u)>abs(w),np.where(u>0,0,4),np.where(w>0,2,6)))
        # The pavilion rocks inside the rim, showing a new terrace on each bass accent.
        radius = (.88+.14*bass+.14*lid+.07*stroke)*f.knob["carats"]
        off = d-radius-(.14 if under else 0.)
        broad = abs(off)<(.068+.022*drive+.03*show)
        edge = abs(off+.038)<.029
        step = abs(off-.17)<.037
        glow = v["gleam"][face]
        if under:
            add(rgb,i,c["gold"],edge*(w*u<0)*(.38+.36*lid))
            add(rgb,i,c["wine"],broad*(w*u<0)*(.34+.42*glow))
        else:
            # Two facets face away from the light. This black pair
            # turns with the stone, breaking up the square silhouette.
            cut = face%4 != (act+backwards)%4
            water = (.33+.32*drive+.26*lid)*(.63+.37*np.cos(face*1.57+angle))
            add(rgb,i,c["stone"],broad*cut*water)
            add(rgb,i,c["water"],edge*cut*(.38+.32*lid))
            add(rgb,i,c["gold"],step*cut*(.30+.57*lid))
            # The bright plane is allowed to extend beyond the narrow cut.
            # At the reveal a reflection runs across the opposing faces.
            light = (abs(off)<.235)*glow
            if show:
                glint = abs(np.cos(face*.7854-1.05*age))**10
                light = np.maximum(light,glint*show*(abs(off)<.185))
            add(rgb,i,c["silk"],light*(.72+.38*h.level))
    rgb *= min(1.,.14+3.4*f.energy)*(.22+.78*(1-closing))*(.93+.25*show)
