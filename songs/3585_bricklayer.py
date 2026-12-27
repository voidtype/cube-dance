"""A yellow bricklayer on one end of a rope and a red barrel of bricks on the
other. Each growl hauls him up or down. They collide halfway, the barrel sheds
bricks on impact and the rope shudders. In the break he hangs by his fingertips.
He lets go on the drop. The empty barrel lands on him, bounces and pulls the wall down.
Next time both ends carry a barrel."""
import numpy as np
from cube_dance.program import Knob, Pad
from cube_dance.songkit import Hero, Score

API = 1
SONG = {"title": "On The Block - Original Mix", "artist": "Eptic, Habstrakt", "bpm": 128.0, "seconds": 217}
SWATCHES = {"brick": "#ff380b", "iron": "#ad1905", "hat": "#ffeb02",
            "rope": "#cb7842", "clonk": "#fff0b5"}
KNOBS = {"weight": Knob(1,.55,1.7), "bricks": Knob(1,.45,1.6)}
PADS = {"let go": Pad("fire","hat"), "swap": Pad("toggle","brick")}


def setup(cube):
    x,y,z = (cube.xyz/1.3).astype(np.float32).T
    front = z>.79
    up = (y+1)*.5
    outside = z>.96
    def group(mask,*values):
        i = np.flatnonzero(mask)
        return (i,)+tuple(a[i] for a in values)
    return dict(score=Score(),hero=Hero("bass",76,275),
                posts=group(front & (abs(x)>.79),up,x>0,outside,cube.diagonals),
                beam=group(front & (y>.79) & (abs(x)<=.79),x,outside),
                floor=group((y<-.79) & (abs(x)<=.79),x,front),
                sides=group((abs(z)<=.79) & (abs(x)>.79),z,x>0,y>0),
                far=group((z<-.79) & (abs(x)>.79),up,x>0),
                time=0., start=0, pos=0., end=0., hit=9., kick=9., snap=9.,
                spill=9., pull=9., fall=99., rounds=0, speed=1., side=1, pitch=.4)


def light(rgb,i,col,amount):
    j = np.flatnonzero(amount>.01)
    rgb[i[j]] += col*amount[j,None].astype(np.float32)


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(hero=Hero("bass",76,275), pos=0.,end=0.,fall=99.,rounds=0,hit=9.,
                 pull=9.,spill=9.,time=0.,start=0,kick=9.,snap=9.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e,b = s.ear,f.dt/s.span
    for key in ("time","hit","kick","snap","pull","fall","spill"):
        v[key] += b
    if e.kick or s.drop:
        v["kick"] = 0.
    if e.snap:
        v["snap"],v["side"] = 0.,-v["side"]
    if s.drop or f.pad["let go"].pressed:
        v.update(start=e.beats,fall=0.,hit=0.,end=0.,pos=0.,spill=0.)
    if s.drop:
        v["rounds"] = s.drops
        if f.track and f.track.phrase:
            seq = f.track.phrases
            v["rounds"] = max(1,sum(a.kind=="chorus" and (not k or seq[k-1].kind!="chorus")
                                for k,a in enumerate(seq) if a.time<=(f.track.elapsed or 0)+.15*s.span))
    n = e.beats-v["start"]
    act, other = (s.scene+v["rounds"])%3, n//8%2
    double = v["rounds"]%2==0
    swap = bool((n//16+v["rounds"])%2) ^ f.pad["swap"].active
    fall = v["fall"]
    loose = fall<8
    go = max(s.drive, float(loose))
    # A fresh bass attack releases the ratchet. The man and barrel have
    # the same travel, including the short recoil when they pass each other.
    if not loose:
        new = h.note or (h.on and abs(h.pitch-v["pitch"])>.17 and v["pull"]>.36)
        if new:
            v["pitch"] = h.pitch
            v["pull"] = 0.
        if v["pos"]==v["end"] and (new or (e.kick and go>.4) or (e.beat and e.rumble>.35 and go>.6)):
            v["end"] = 1.-v["end"]
            v["speed"] = (.81+.78*h.level+.34*other)*f.knob["weight"]

        old = v["pos"]
        step = (1 if v["end"] else -1)*b*v["speed"]*(.67+.63*e.rumble)
        v["pos"] = min(1.,max(0.,old+step))
        if (old<.5) != (v["pos"]<.5):
            v["hit"] = 0.
        if old!=v["pos"] and v["pos"]==v["end"]:
            v["spill"] = 0.
    p = v["pos"]
    strain = max(0.,min(1.,(12-s.togo)/10))
    clonk = max(0.,1-3*v["hit"])
    heave = max(0.,1-v["pull"]*2.6)
    kick = min(1.,v["kick"]*1.55)
    slap = min(1.,v["snap"]*1.7)
    man = .19+.62*p + .028*np.sin(v["time"]*2)*(1-go)
    man += (.95-man)*strain
    tub = 1-man
    dropped = 0.
    if loose:
        # The man goes flat. Give him just long enough to look up before
        # the barrel comes down, then a diminishing series of rebounds.
        cycle = fall%(2 if double else 4)
        free = max(0.,cycle-.3)
        if free<.7:
            rise = 1-(free/.7)**2
        else:
            flight = free-.7
            rise = 4*(flight%1)*(1-flight%1)*(.57**(1+int(flight)))
        tub,man = .16+.67*rise,.065
        dropped = max(0.,1-min(abs(cycle-round(cycle))*4,1)) if cycle>.65 else 0.
        clonk = max(clonk,dropped)
    # The snare sends a knot skidding across the roof. A second knot
    # runs the other way when the two collide. Hats pick out the twist.
    i,x,outer = v["beam"]
    rope = ((x*4+man*3)%1<.32) | outer
    knot = abs(x*v["side"]+.77-1.54*slap)<.28
    light(rgb,i,c["rope"],rope*(.38+.32*e.air)*(1-.92*loose))
    light(rgb,i,c["hat"],knot*(1-slap**4)*(.45+.55*go))
    light(rgb,i,c["clonk"],(abs(x)<.19+.47*clonk)*clonk)
    if loose:
        # The wall above the pulley breaks into two courses. The gap
        # between them follows the barrel all the way to the ground.
        broken = abs(x)>.44*tub
        row = (x*3.5+.7*tub)%1<.74
        light(rgb,i,c["brick"],broken*row*(.83+.17*e.thump))
        light(rgb,i,c["hat"],(~broken)*(~row)*.86)
    # Bricks fan out through the floor on kicks. Each backbeat sends
    # the ones that missed the floor up the two scaffold rails.
    i,x,front = v["floor"]
    pos = x*(-1 if swap else 1)
    dist = abs(pos) if act==0 or loose else .5*(1+pos*v["side"])
    phase = v["time"]*.24 if go<.4 else .3*p+.2*other
    bricks = (pos*(3+other)+phase)%1<.69
    spread = abs(dist-.9*kick)<(.23+.29*h.level)*f.knob["bricks"]
    light(rgb,i,c["brick"],bricks*(spread | (dist<.33))*np.where(front,1.,.36*go)*(.45+.55*e.thump))
    if loose:
        prone = front & (abs(pos+.16)<.49)
        rgb[i[prone]] *= .15
        light(rgb,i,c["hat"],prone*((abs(pos+.13)>.055) | (pos<-.3))*(.76+.24*dropped))
        light(rgb,i,c["clonk"],front*(pos<-.56)*dropped)
    i,z,right,high = v["sides"]
    wave = .5*(1-z)
    move = np.where(high,slap,kick)
    pick = (right==swap) ^ high ^ bool(other)
    brick = abs(wave-move)<.24*f.knob["bricks"]
    light(rgb,i,c["brick"],brick*(pick | loose)*(move<1)*(.24+.76*go))
    rubble = ((z*2.15+.34*right+v["time"]*(.5 if other else -.5))%1<.49)
    light(rgb,i,c["iron"],rubble*(~pick | loose)*go*(.86+.27*h.level))
    if loose:
        light(rgb,i,c["hat"],(abs(wave-tub)<.19)*(~high)*.83)
    course = (z*2.8+v["spill"]*1.3)%1<.61
    light(rgb,i,c["rope"],course*(~high)*max(0.,1-v["spill"])*go)
    light(rgb,i,c["clonk"],(abs(wave-slap)<.105)*high*(1-slap)*go)
    i,y,right = v["far"]
    stagger = (right==swap)*.52
    gap = (y*(3+other)+stagger+v["time"]*(.55 if act==1 else .82))%1
    light(rgb,i,c["iron"],(gap<.51*f.knob["bricks"])*(loose | (right==bool(other)) | ((act==2)&(y<.67)))*go*.79)
    # Rope only above each load. Two steel hoops and a black middle
    # distinguish the empty barrel from the solid load going down.
    i,y,right,outer,lace = v["posts"]
    cargo = right!=swap
    if loose and double:
        cargo = y>.14
    height = np.where(cargo,tub,man)
    d = y-height
    coil = ((y*10+np.where(cargo,-man,man)*10)%1<.22)
    light(rgb,i,c["rope"],(outer|coil)*(d>.18)*(~lace)*(.31+.22*heave)*(1-.94*loose))
    drum = cargo & (abs(d)<.19+.052*h.level)
    hoops = drum & (abs(abs(d)-.139)<.023)
    full = (v["end"]==1. and not loose)
    light(rgb,i,c["brick"],drum*((abs(d)>.043) | full | lace)*(.83+.17*go))
    light(rgb,i,c["clonk"],hoops*(.51+.47*clonk))
    if loose:
        # Slack rope whips off the pulley, first one end then the other.
        whip = abs(y-(1-(fall*.5+.5*right)%1))<.17
        light(rgb,i,c["brick"],whip*(~drum)*.83)
    light(rgb,i,c["clonk"],(abs(y-.5)<.29)*clonk*(~lace)*(not loose))
    rgb *= s.light*(1-.73*strain)
    person = (~cargo) & ((abs(d)<.076) | ((d<-.09)&(d>-.21)) | ((d>.083)&(d<.17)))
    light(rgb,i,c["hat"],person*(.77+.29*heave)*s.hero_light)
    light(rgb,i,c["clonk"],(d>.07)*(d<.145)*(~cargo)*(.26+.74*heave)*s.hero_light)
    rgb *= min(1.,.13+f.energy*3.5)
