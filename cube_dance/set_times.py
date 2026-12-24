"""Shared geometry and artwork for the freestanding Set Times pinboard."""

import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .scenery import _box
from .truss import cylinder

FILE = Path(__file__).with_name("assets") / "set-times.json"
DATES = ("WED   30 DEC", "THU   31 DEC", "FRI   01 JAN")
PAPERS = ("#8ad9c1", "#ff9773", "#f3cf78")
W, H = 1800, 1080


def unlock(password, path=FILE):
    """Decrypt on explicit request only. No schedule text is saved to disk."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    data = json.loads(path.read_text(encoding="utf-8"))
    salt, iv, encrypted = [base64.b64decode(data[k]) for k in ("salt", "iv", "ciphertext")]
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 600000, 32)
    try:
        raw = AESGCM(key).decrypt(iv, encrypted, b"cube-set-times-v1")
    except InvalidTag:
        raise ValueError("Incorrect passphrase or damaged lineup") from None
    return tuple(tuple(tuple(row) for row in day) for day in json.loads(raw))


def placement(stage):
    x, z = stage.board["position"]
    fx, fz = stage.board["faces"]
    return dict(x=x, y=float(stage.hill.height(x, z)), z=z, yaw=math.atan2(fx-x, fz-z),
                width=2.64, height=1.584, centre=1.47)


def structure(stage):
    """Stained timber, pegged braces, rope lashings and two runs of festoon."""
    b = placement(stage)
    x, y, z, a = b["x"], b["y"], b["z"], b["yaw"]
    c, s = math.cos(a), math.sin(a)
    rot = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    origin = np.array([x, y, z])
    oak, cane, rope = (.47,.25,.12), (.7,.4,.19), (.76,.53,.28)
    mesh = []

    def put(pair, colour):
        p, n = pair
        mesh.append(np.column_stack([p @ rot.T + origin, n @ rot.T, np.broadcast_to(colour,p.shape)]))

    def rod(p, q, r, colour):
        put(cylinder(p, q, r, 8), colour)

    def plank(p, size, colour):
        put(_box(np.array(p), np.array(size)), colour)

    def soil(u, v):
        dx, _, dz = rot @ [u,0,v]
        return stage.hill.height(x+dx,z+dz) - y

    plank([0,1.47,-.058],[2.75,1.7,.11],oak)
    for k in [-1,1]:
        u = 1.23*k
        base = soil(u,-.14)
        plank([u,(2.53+base)/2,-.14],[.12,2.65-base,.12],oak)
        rod([u,1.56,-.18],[u,soil(u,-.84)-.05,-.84],.052,oak)
        rod([u,.38,-.14],[u,.17,-.69],.036,cane)
        plank([1.365*k,1.47,.024],[.09,1.81,.084],cane)
        plank([0,1.47+.837*k,.025],[2.94,.09,.085],cane)
        for h in [.635,2.305]:
            for j in range(5):
                rod([1.304*k,h-.064+j*.022,.077],[1.416*k,h-.032+j*.022,.077],.01,rope)
        # Crown with two swept, lashed poles and amber marker lights.
        rod([1.39*k,2.33,-.075],[0,2.73,-.075],.029,oak)
        for j in range(1,13):
            t=j/12
            u=1.40*k*t
            v=2.75-.32*t-.125*math.sin(t*math.pi)
            prev=(j-1)/12
            rod([1.40*k*prev,2.75-.32*prev-.125*math.sin(prev*math.pi),.056],[u,v,.056],.006,oak)
            if j%2==0:
                rod([u,v,.056],[u,v-.055,.056],.009,oak)
                plank([u,v-.068,.056],[.032,.042,.032],(1.8,.96,.32) if j%4 else (1.45,.38,.19))
    for j in range(16):
        theta = j*math.pi/8
        def point(r):
            return [r*math.cos(theta),2.70+r*math.sin(theta),.06]
        rod(point(.105),point(.245 if j%2==0 else .167),.009,(1.22,.59,.16))
        rod(point(.098),[.098*math.cos(theta+math.pi/8),2.7+.098*math.sin(theta+math.pi/8),.06],
            .012,(1.52,.71,.24))
    # The notice surface sits slightly in front of the backing.
    uv = np.array([[0,1],[1,1],[1,0],[0,1],[1,0],[0,0]])
    face = np.column_stack([(uv[:,0]-.5)*b["width"], (.5-uv[:,1])*b["height"]+b["centre"],
                            np.full(6,.006)])
    return np.vstack(mesh).astype("f4"), np.column_stack([face @ rot.T + origin,uv]).astype("f4")


def art(days=None):
    """Drawing instructions in poster pixels. Both renderers use the same design."""
    ops = []
    rng = np.random.default_rng(113)
    ink, cream = "#241a21", "#ffe6a8"

    def rect(x,y,w,h,tint):
        ops.append(["rect",tint,x,y,w,h])

    def circle(x,y,r,tint):
        ops.append(["circle",tint,x,y,r])

    def line(x,y,u,v,width,tint):
        ops.append(["line",tint,x,y,u,v,width])

    def text(x,y,size,label,tint,width):
        ops.append(["text",tint,x,y,size,label,width])

    def flare(x,y,r,tint,spokes=16):
        for i in range(spokes):
            a = math.tau*i/spokes
            dx,dy = math.cos(a),math.sin(a)
            length=r*(.78 if i%2 else 1)
            line(x+dx*r*.52,y+dy*r*.52,x+dx*length,y+dy*length,6,tint)
        circle(x,y,r*.39,tint)

    def poly(points, tint):
        ops.append(["poly", tint, *[v for point in points for v in point]])

    def torn_paper(x, y, w, h, tint, curl):
        # Follow each edge with short fibres, occasional deep tears and
        # longer curls. Repeat the silhouette for the shadow and scuffed rim.
        outline = []
        for px,py,dx,dy,n in [(0,0,1,0,w),(w,0,0,1,h),(w,h,-1,0,w),(0,h,0,-1,h)]:
            for u in range(0,n,8):
                d = float(rng.uniform(-4,5)) + 4*math.sin(.047*u)
                if rng.random() < .055:
                    d += float(rng.uniform(6,20))
                outline.append((x+px+u*dx-d*dy,y+py+u*dy+d*dx))
        poly([(a+9,b+15) for a,b in outline], "#1d1215")
        poly(outline, "#b07b4f")
        poly([(x+5+(a-x)*.982,y+5+(b-y)*.987) for a,b in outline], tint)
        # Worn fold across the sheet, dirt, fibres and old tack holes.
        # Broken rain rings at the margins.
        for cx,cy,r in [(x+18,y+166,44),(x+w-16,y+h-152,55)]:
            for j in range(54):
                if rng.random() < .24:
                    continue
                angle = j*math.tau/54
                a,b = cx+r*math.cos(angle), cy+r*math.sin(angle)
                if x+5 < a < x+w-5:
                    line(a,b,a-5*math.sin(angle),b+5*math.cos(angle),2,"#b68553")
        for _ in range(68):
            a,b = x+float(rng.uniform(6,w-6)),y+float(rng.uniform(6,h-6))
            line(a,b,a+float(rng.uniform(1,8)),b-1,2,cream if rng.random()<.5 else "#a07d58")
        for u in [x+55,x+w-79,x+w-60]:
            circle(u,y+24,4,cream)
            circle(u,y+26,3,ink)
        for d,colour in [(0,"#ae845c"),(3,cream)]:
            line(x+10,y+h*.55+d,x+w-9,y+h*.52+d,2,colour)
        a,b = x+w,y+h
        poly([(a-curl,b-2),(a+1,b-curl),(a+5,b+4)],"#392321")
        poly([(a-curl,b-2),(a+1,b-curl),(a-curl*.82,b-curl*.76)],"#a97549")
        poly([(a-curl,b-2),(a+1,b-curl),(a-curl*.78,b-curl*.88)],cream)

    # Sawn, uneven slats under the three pin-ups.
    for i in range(12):
        rect(0,90*i,W,90,("#44251e","#542e21","#3a2223")[i%3])
        rect(0,90*i,W,5,"#20121a")
        for _ in range(20):
            j=int(rng.integers(0,W))
            line(j,90*i+int(rng.integers(6,88)),j+int(rng.integers(25,260)),90*i+45,2,"#693925")
    rect(0,0,W,204,"#201923")
    for i in [-1,1]:
        for j in range(4):
            x=900+i*(525+j*50)
            line(x,53,x-i*40,104,11,cream)
            line(x-i*40,104,x,155,11,cream)
        flare(900+i*790,102,66,"#ff9b49")
    text(900,106,152,"SET TIMES",cream,876)
    for i,(date,tint) in enumerate(zip(DATES,PAPERS)):
        x=50+i*574
        y=230+(0,10,-4)[i]
        if days:
            # Pin every slip directly to the timber. Stagger the corners and
            # leave a band of bare wood visible even on the busiest night.
            ops.append(["tilt","",x+274,y+24,(-1.7,1.4,-.8)[i]])
            rect(x+9,y+8,548,86,"#1d1215")
            rect(x,y,548,86,tint)
            text(x+274,y+44,49,date,ink,432)
            for u in (x+24,x+524):
                circle(u+3,y+23,11,"#754531")
                circle(u,y+19,10,"#bb3827")
                circle(u-3,y+16,3,cream)
            ops.append(["untilt","",0,0])
            day=days[i]
            pitch=min(75,653/max(1,len(day)))
            for j,(slot,artist) in enumerate(day):
                left=x+int(rng.integers(0,21))
                top=y+108+j*pitch
                width=520+int(rng.integers(-10,13))
                h=pitch*.79
                # Each ticket is a small local layer for the native renderer.
                ops.append(["tilt","",left,top,float(rng.uniform(-.42,.42)),width,h])
                paper=("#ffebc4","#f3d49b","#ffe8b2","#fff1d4")[j%4]
                edge=[(left,top+1),(left+width*.4,top),(left+width,top+1),
                      (left+width-3,top+h*.38),(left+width,top+h-10),
                      (left+width-12,top+h),(left+13,top+h-1),(left+7,top+h-4),
                      (left,top+h),(left+2,top+h*.63)]
                poly([(a+5,b+5) for a,b in edge],"#1d1215")
                poly(edge,paper)
                poly([(left+width-12,top+h),(left+width,top+h-10),
                      (left+width-14,top+h-12)],"#c49163")
                rect(left+4,top+2,28,h-5,tint)
                v=top+h*.49
                circle(left+20,v+3,8,"#8b4933")
                circle(left+18,v,7,"#bf3720")
                circle(left+16,v-2,2,cream)
                text(left+133,v,min(29,h*.74),slot,"#62392c",180)
                line(left+230,top+4,left+230,top+h-5,2,"#c99869")
                text(left+(width+225)/2,v,min(36,h*.8),artist,ink,width-261)
                ops.append(["untilt","",0,0])
            continue
        start = len(ops)
        torn_paper(x,y,548,784,tint, (52,83,63)[i])
        text(x+274,y+79,59,date,ink,470)
        line(x+33,y+125,x+515,y+125,6,ink)
        cx,cy=x+274,y+375
        if i==0:
            circle(cx,cy,133,ink)
            circle(cx+53,cy-40,118,tint)
            flare(cx+68,cy-16,54,ink,8)
        elif i==1:
            flare(cx,cy,182,ink,24)
            circle(cx,cy,52,tint)
            circle(cx,cy,34,ink)
        else:
            flare(cx,cy+50,180,ink,24)
            rect(cx-204,cy+50,408,200,tint)
            for j in range(5):
                w=380-j*58
                line(cx-w/2,cy+50+j*22,cx+w/2,cy+50+j*22,10,ink)
        for k in [-1,1]:
            flare(cx+157*k,cy-135,23,ink,8)
        text(cx,y+641,42,("NIGHT ONE","NEW YEAR’S EVE","NEW YEAR’S DAY")[i],ink,453)
        text(cx,y+709,26,("30 . 12 . 26","31 . 12 . 26","01 . 01 . 27")[i],ink,415)
        # Metal pin heads with cast shadows.
        for u in [x+35,x+507]:
            circle(u+4,y+34,13,"#63372b")
            circle(u,y+28,12,"#cb4727")
            circle(u-4,y+23,4,cream)
        # Rotate the paper and its printed ink together about the top pins.
        ops.insert(start, ["tilt", "", x+274, y+28, (-1.7,1.4,-.8)[i]])
        ops.append(["untilt", "", 0, 0])
    text(900,1049,32,"S T U M P Y     /     N Y E     2 0 2 6",cream,1400)
    return ops


def raster(days=None):
    """Draw the native sign once on scene load, never in the frame loop."""
    from functools import lru_cache
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (W,H))
    pen = ImageDraw.Draw(img)

    @lru_cache
    def font(size):
        for path in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "DejaVuSans-Bold.ttf",
                     "arialbd.ttf"):
            try:
                return ImageFont.truetype(path,size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)

    origin = (0,0)
    for kind,colour,x,y,*args in art(days):
        ox, oy = origin
        x,y = x-ox,y-oy
        if kind == "tilt":
            pivot, angle = (x,y), args[0]
            size = img.size
            if len(args) == 3:
                origin = (round(x)-16, round(y)-16)
                pivot = (x-origin[0],y-origin[1])
                size = (round(args[1])+36, round(args[2])+36)
            paper = Image.new("RGBA", size)
            pen = ImageDraw.Draw(paper)
        elif kind == "untilt":
            rotated = paper.rotate(-angle, center=pivot, resample=Image.Resampling.BICUBIC)
            img.paste(rotated, origin, rotated)
            origin = (0,0)
            pen = ImageDraw.Draw(img)
        elif kind == "poly":
            pen.polygon([(x,y), *((a-ox,b-oy) for a,b in zip(args[::2],args[1::2]))], fill=colour)
        elif kind == "line":
            u,v,w = args
            pen.line((x,y,u-ox,v-oy),fill=colour,width=w)
        elif kind == "rect":
            w,h = args
            pen.rectangle((x,y,x+w,y+h),fill=colour)
        elif kind == "circle":
            r = args[0]
            pen.ellipse((x-r,y-r,x+r,y+r),fill=colour)
        elif kind == "text":
            size,label,width = args
            f = font(round(size))
            if f.getlength(label)>width:
                f = font(max(8,int(size*width/f.getlength(label))))
            pen.text((x,y),label,fill=colour,font=f,anchor="mm")
    return np.asarray(img)
