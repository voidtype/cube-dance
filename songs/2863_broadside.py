"""Powder Monkey. A lantern hurries up out of the hold, along the gun deck
and up one ladder, then dives back for the next bag. The growling riff sends
it to a different port. Kick heaves the deck, bass pries the oxblood lids up
and snare rolls smoke off the beams. At the drop a broadside fires from bow
to stern. The next catches the two sides in crossfire and the last one
fires from the waist out. Look for the boy still running under the smoke."""
import numpy as np
from cube_dance.songkit import Score, Hero, Place
from cube_dance.program import Knob, Pad

API = 1
SONG = {"title": "Powder Monkey - Original Mix", "artist": "Spor", "bpm": 173.0, "seconds": 364}
SWATCHES = {"tallow":"#ffe633", "wick":"#ffface", "oak":"#ab1010",
            "flash":"#ff4903", "smoke":"#968396"}
KNOBS = {"stride":Knob(1,.45,1.75), "recoil":Knob(1,.15,1.75)}
PADS = {"salvo":Pad("fire","flash"), "lantern":Pad("fire","tallow")}


def setup(cube):
    g = Place(cube)
    x,y,z = (cube.xyz/1.3).T
    # A continuous U on the crowd face. 0 is the hatch beneath the DJ.
    front = np.flatnonzero((z>.76)&((y<-.77)|(abs(x)>.77)))
    path = np.sign(x[front])*(abs(x[front])+1+y[front])
    # Batteries mounted vertically at the bow and lengthwise along both
    # sides. A row of four ports per beam with the lids hinged at the top.
    bank = np.flatnonzero(cube.posts | (cube.rails & (abs(x)>.77)))
    p = cube.posts[bank]
    axis = np.where(p,y[bank],-z[bank])
    u = np.clip((axis+.79)/1.58,0,.999)*4
    rank = u.astype(int)
    right = x[bank]>0
    tier = np.where(p,z[bank]<0,y[bank]<0)
    gun = rank + 4*right + 8*tier
    deck = np.flatnonzero((abs(y)>.78)&(abs(z)>.76))
    return dict(score=Score(), hero=Hero("lead",330,820), front=front, path=path,
                bank=bank, gun=gun, slot=u-rank, rank=rank, right=right,
                exposure=np.where(p,np.where(z[bank]>0,1.,.084),.47).astype('f'),
                deck=deck, x=x[deck], y=y[deck], near=np.where(z[deck]>0,1.,.09).astype('f'),
                grain=g.grain[deck], lane=g.lane[deck].astype('f'), lacing=cube.diagonals[deck],
                fire=np.full(16,99.,'f'), t=0., hit=9., kick=9., snap=9., start=0, calls=0,
                run=0., end=1.9, direction=1., trip=0, port=1, hand=1, take=0, blast=99.)


def paint(rgb,i,col,a):
    j = np.flatnonzero(a>.01)
    p, level = i[j],a[j].astype('f')
    for k in range(3):
        rgb[p,k] += col[k]*level


def render(f,rgb):
    v,c = f.state,f.colour
    if f.discontinuity:
        v.update(t=0., hit=9., kick=9., snap=9., start=0, calls=0, run=0., end=1.9,
                 direction=1., trip=0, port=1, hand=1, take=0, blast=99., hero=Hero("lead",330,820))
        v["fire"].fill(99.)
    h = v["hero"]
    s = v["score"].follow(f,h)
    e, b = s.ear, f.dt/s.span
    for field in ("t","hit","kick","snap","blast"):
        v[field] += b
    fire = v["fire"]
    fire += b
    if s.drop or f.pad["salvo"].pressed:
        v.update(blast=0.,start=e.beats,take=s.drops,kick=0.,snap=0.)
        if f.track and f.track.phrase:
            ps = f.track.phrases
            v["take"] = max(s.drops,sum(p.kind=="chorus" and (not j or ps[j-1].kind!="chorus")
                         for j,p in enumerate(ps) if p.time<=(f.track.elapsed or 0)+.3*s.span))
    t, a, take = v["t"],v["blast"],v["take"]
    n = e.beats-v["start"]
    storm = min(1.,max(0.,(10-a)/2))
    go = max(storm,s.drive)
    if e.kick:
        v["kick"] = 0.
    if e.snap:
        v["snap"] = 0.
    if h.note or f.pad["lantern"].pressed:
        v.update(hit=0.,port=min(3,int(4*h.pitch)), calls=v["calls"]+1)
    note = np.exp(-v["hit"]/.5)
    # A handoff and an empty return are different journeys. Choose a
    # new ladder and destination only at the hatch, never mid-stride.
    speed = (.46+.46*go+.22*note+.05*(v["trip"]%5))*f.knob["stride"]
    v["run"] += b*speed*v["direction"]
    if v["run"]>v["end"]:
        v.update(run=v["end"],direction=-1.)
        fire[v["port"]+4*int(v["hand"]>0)] = 0.
    elif v["run"]<0:
        v.update(run=0.,direction=1.,trip=v["trip"]+1,hand=-v["hand"],end=1.41+.38*v["port"])
    # A rolling salute across the two gun decks, then back to individual
    # calls. The bass opens every lid but only the selected gun fires.
    if a<8:
        guns = np.arange(16)
        order = guns%4
        if take==2:
            order = np.where(guns%8<4,order,3-order)
        elif take>=3:
            order = abs(order-1.5)-.5+2*(guns%8>=4)
        delay = .36*order+.88*(guns//8)
        fire[:] = a-delay-2.65*np.floor(np.maximum(0.,a-delay)/2.65)
    elif go>.32:
        if e.kick:
            k = (v["calls"]+n//2)%4
            side = 4*(n//8%2)
            fire[[side+k,side+8+(3-k)]] = 0.
        if e.snap:
            side = 4*(1-n//8%2)
            fire[side:side+4] = -.14*np.arange(4)[::1 if n//16%2 else -1]
        if h.note:
            k = v["port"] + 4*(v["calls"]%2)
            fire[k] = 0.
            if n//32%2:
                fire[15-k] = -.12

    # The port is black in the middle. An oxblood shutter swings up,
    # the hot tongue shoots through, then a ragged grey eddy rolls away.
    i, slot = v["bank"], v["slot"]
    age = fire[v["gun"]]
    exposed = v["exposure"]
    live = (age>=0)&(age<2.38)
    lift = np.maximum(.56*e.rumble+.18*h.level,live*np.clip(1.44-age*.68,0,1))
    gap = slot-.23-.49*lift
    rim = (abs(gap)<.124)|((abs(slot-.13)<.032)&(exposed>.5))
    paint(rgb,i,c["oak"],rim*exposed*(.61+.43*go))
    paint(rgb,i,c["flash"],(abs(gap)<.047)*exposed*(.39+.55*e.rumble))
    muzzle = np.clip(1.16-age*1.32,0,1)*live
    tongue = (slot<.12+.8*muzzle)&(slot>.095)
    paint(rgb,i,c["flash"],tongue*muzzle*exposed*(.72+.38*go))
    paint(rgb,i,c["wick"],(abs(slot-.31)<.11)*muzzle**2*exposed*.54)
    puff = np.clip(1-abs(age-1.06)*.94,0,1)
    smoke = abs(slot-.16-.31*puff-.19*np.sin(t*2.5+v["gun"]))<.21
    paint(rgb,i,c["smoke"],smoke*puff*exposed*.57)

    # Kick heaves the planking inwards. Snare tears the smoke from
    # the rafters. The broadside kicks all four corner braces back.
    i,x,y = v["deck"],v["x"],v["y"]
    near = v["near"]
    kick = max(0.,1-v["kick"]/1.25)**2
    recoil = (.38*kick+.16*storm)*f.knob["recoil"]
    off = abs(x)+recoil+.05*np.sin(1.8*t)
    plank = (off<1.04)&(off>.41)&(y<0)
    paint(rgb,i,c["oak"],plank*near*(.51+.42*go))
    paint(rgb,i,c["flash"],(abs(off-.8)<.115)*(y<0)*near*(.24+.42*go))
    drift = x*(1 if n//8%2 else -1)+1.21-1.64*v["snap"]+.38*v["lane"]
    wake = np.clip(1.22-abs(drift)*1.8,0,1)
    paint(rgb,i,c["smoke"],wake*(y>0)*near*(.37+.47*go)*(.5+.5*v["grain"]))
    brace = (abs(x)>.79)&v["lacing"]
    paint(rgb,i,c["flash"],brace*near*(.12+.38*e.thump+.48*storm))
    if storm:
        fuse = abs(x-.57*np.sin(2.45*a))<.39 if take<2 else abs(abs(x)-.74*abs(np.cos(1.41*a)))<.19
        paint(rgb,i,c["flash"],fuse*near*(y>0)*storm)
        paint(rgb,i,c["smoke"],(v["grain"]>.56)*near*storm*.49)
    rgb *= s.light*(.21+.79*min(1.,max(0.,s.togo/8)))
    # Lantern and bag. Leave a pocket of black around the boy even in
    # the smoke, and make the wick flare on every pitched call.
    i = v["front"]
    d = (v["run"]-v["path"]*v["hand"])*v["direction"]
    flame = abs(d)<.12+.107*note+.028*h.level
    bag = (d>.315)&(d<.43)&(v["direction"]>0)
    rgb[i[(abs(d)<.31)|bag]] *= .09
    paint(rgb,i,c["tallow"],flame*s.hero_light)
    paint(rgb,i,c["wick"],(abs(d)<.069)*(.52+.46*note)*s.hero_light)
    paint(rgb,i,c["smoke"],bag*.46*s.hero_light)
    paint(rgb,i,c["tallow"],(d>.31)*np.clip(.69-d,0,1)*s.hero_light)
    rgb *= min(1.,.24+3*f.energy)
