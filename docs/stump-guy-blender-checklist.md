# Stumpy: Blender modelling checklist

Stumpy, a painted tree stump with a face, standing on the dancefloor near the cube. This is
everything visible in the one reference photo, for an agent modelling it in Blender.

**Source:** one front-on photo, 2000 x 1506 px. It has people in it, so it is not in this
public repo; ask Evan for it. Web, image and map searches on 2026-12-23 found no other photos
or measurements of it. **Do not model the two people.**

Each item is marked **[Evan]** (he said so), **[seen]** (clear in the photo), **[est]** (measured from pixels, so
only as good as the scale) or **[guess]** (not visible).

## 1. Scale and axes: read first

- Evan's one real measurement: the stump is **about 1.9 m across**.
- Evan also says it is **about as deep as it is wide**: make it roughly 1.9 m front to back at
  the roots, and the upper trunk roughly round (about 1.0 m each way). Not a flat front.
- I applied it to the **root flare at the ground** (503 px), which gives **3.78 mm per
  pixel**. It cannot be the upper trunk: at that scale the adults beside it would be over
  2.7 m tall.
- The adults suggest the true scale may be up to about 12% larger. **Parent everything to
  one empty and scale that**, so one site measurement can correct the lot.
- Origin: ground level, centre of the trunk. **X** = viewer's right, **Z** = up, **-Y** =
  toward the viewer (Blender front view). "Left" and "right" always mean the viewer's.
- Pixel to metres: `X = (px - 995) * 0.00378`, `Z = (1050 - py) * 0.00378`.
- No lens correction has been made. The camera is a little right of the face's
  centre-line or the face is turned slightly: the right-hand eyes are narrower than the
  left ones because they wrap around the trunk. Model each pair the same size and let the
  curve foreshorten them, using the **left** eye's size.

## 2. Placement at the site

- [ ] The speakers face **downhill**. The ground undulates, averaging a **4-7% grade**.
- [ ] Read as: **5 m in front of the speakers, 10 m to stage left**. Stage left is the
      performer's left, so the crowd's **right**. **Confirm with Evan.**
- [ ] In cube coordinates (metres, +x crowd's right, +y up, +z toward the crowd, origin at
      the cube's centre): **x = +10, z = +7.25** (speaker fronts are at z = 2.25).
- [ ] Ground at the stump is 0.20 to 0.35 m below the stage's ground (y = -1.35). Use
      **y = -1.63** (5.5%) until surveyed. Sideways slope is unknown: **[guess]** level.
- [ ] Cube to Blender axes: `(x, y, z)` becomes `(x, -z, y)`.
- [ ] Which way the face points is unknown. **[guess]** toward the centre of the
      dancefloor. Keep it as one rotation on the parent empty.

## 3. Trunk

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| trunk just under the canopy | 864-1128, 430-430 | +0.00 | 2.34 | 1.00 x 0.00 |
| trunk at the green eyes | 862-1129, 500-500 | +0.00 | 2.08 | 1.01 x 0.00 |
| trunk at the eyebrows | 860-1133, 650-650 | +0.01 | 1.51 | 1.03 x 0.00 |
| trunk at the mouth | 850-1140, 800-800 | +0.00 | 0.94 | 1.10 x 0.00 |
| trunk above the maze panel | 828-1165, 880-880 | +0.01 | 0.64 | 1.27 x 0.00 |
| root flare at the ground | 742-1245, 1050-1050 | -0.01 | 0.00 | 1.90 x 0.00 |
| whole trunk, ground to splinter tips | 742-1245, 393-1050 | -0.01 | 1.24 | 1.90 x 2.48 |
| canopy, overall | 727-1226, 307-500 | -0.07 | 2.44 | 1.88 x 0.73 |

- [ ] **[seen]** A real, very old tree stump. The upper two thirds is nearly a cylinder,
      tapering slightly toward the top, then it flares into buttress roots.
- [ ] **[seen]** Top edge is broken and splintered: vertical slats of weathered wood at
      uneven heights, tallest around x 915-925 px and at the right edge (1090-1125 px),
      with a low gap between about 1020 and 1085 px.
- [ ] **[seen]** In that gap, flat reddish-brown **boards** patch the front of the trunk,
      running from the canopy down the centre of the face. Seams are straight, vertical
      and dark, 15-22 px (6-8 cm) apart. One post (1030-1050 px) runs up to the canopy.
- [ ] **[Evan]** Full depth: about 1.9 m front to back at the root flare.
- [ ] **[seen]** Deep vertical grain and cracks on the natural wood; the boards are flat.
- [ ] **[seen]** A thin blue-green edge runs up the far left side of the upper trunk.
- [ ] **[seen]** Left root: long, sweeps out to the ground at about 742 px.
- [ ] **[seen]** Right front root: thick, forms the arch in section 7. Another long thin
      root runs from the arch down and right to about (1245, 1090) px.
- [ ] **[guess]** Back and sides: carry on the bark, roots and streaks, no face parts.

## 4. Canopy

- [ ] **[seen]** A flat, wide umbrella roof, wider than the upper trunk by about 0.5 m on
      the left and 0.35 m on the right. An irregular polygon, probably 7 or 8 sides.
- [ ] Front rim corners (X, Z): (-1.01, 2.46) → (-0.34, 2.80) → (+0.43, 2.77) → (+0.87, 2.56).
- [ ] Lower back rim (X, Z): (-0.97, 2.24) → (-0.51, 2.09) on the left,
      (+0.50, 2.27) → (+0.67, 2.22) → (+0.87, 2.53) on the right.
- [ ] **[seen]** The front rim is higher than the back, so the underside shows.
- [ ] **[seen]** Rim: a round tube or pole wrapped in fabric, grey-white, with turquoise
      paint or cloth along the top front edge.
- [ ] **[seen]** Skin: dirty cream translucent cloth, stretched in triangles between the
      ribs, sagging and torn. Light shows through it.
- [ ] **[seen]** Tears: a ragged dark hole at (770, 415) px; the right rear edge is torn;
      a loose triangular flap hangs at front centre, its point at
      (+0.23, 2.49).
- [ ] **[seen]** Frame: dark brown timber battens radiating from the centre. Underside is
      in deep shadow, with a dark green patch left of centre.

### Hanging floats

Eleven short, soft-edged cylinders (like pool-noodle offcuts or net floats), about 6 cm
each way, matte, on thin pale cords from the rim. F8 and F9 hang from the back rim.

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| F1 pink | 808-824, 378-395 | -0.68 | 2.51 | 0.06 x 0.06 |
| F2 orange | 897-914, 352-369 | -0.34 | 2.60 | 0.06 x 0.06 |
| F3 light orange | 1002-1019, 346-362 | +0.06 | 2.63 | 0.06 x 0.06 |
| F4 pink | 1104-1121, 360-377 | +0.44 | 2.57 | 0.06 x 0.06 |
| F5 orange | 1172-1188, 380-395 | +0.70 | 2.50 | 0.06 x 0.06 |
| F6 pale mint-white | 1219-1234, 411-426 | +0.87 | 2.39 | 0.06 x 0.06 |
| F7 hot pink | 1194-1209, 452-466 | +0.78 | 2.23 | 0.06 x 0.05 |
| F8 cream | 1173-1186, 482-494 | +0.70 | 2.12 | 0.05 x 0.05 |
| F9 yellow-green | 805-820, 502-517 | -0.69 | 2.04 | 0.06 x 0.06 |
| F10 pale lime | 721-737, 463-476 | -1.00 | 2.19 | 0.06 x 0.05 |
| F11 pale mint (same cord, below F10) | 724-738, 485-498 | -1.00 | 2.11 | 0.05 x 0.05 |

## 5. Eyes and eyebrows

Five **pairs**, stacked, each a flat cut-out board with a dark edge, standing off the trunk
enough to cast a shadow (**[guess]** 15-20 mm thick, 10-30 mm proud). Two black eyebrows
sit **below** the eyes.

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| E1 left | 906-994, 436-474 | -0.17 | 2.25 | 0.33 x 0.14 |
| E1 right | 1062-1131, 446-486 | +0.38 | 2.21 | 0.26 x 0.15 |
| E2 left | 911-984, 480-512 | -0.18 | 2.09 | 0.28 x 0.12 |
| E2 right | 1068-1126, 487-525 | +0.39 | 2.05 | 0.22 x 0.14 |
| E3 left | 915-979, 520-544 | -0.18 | 1.96 | 0.24 x 0.09 |
| E3 right | 1071-1123, 523-551 | +0.39 | 1.94 | 0.20 x 0.11 |
| E4 left | 918-979, 551-577 | -0.18 | 1.84 | 0.23 x 0.10 |
| E4 right | 1073-1118, 555-587 | +0.38 | 1.81 | 0.17 x 0.12 |
| E5 left | 907-984, 580-620 | -0.19 | 1.70 | 0.29 x 0.15 |
| E5 right | 1067-1125, 591-628 | +0.38 | 1.66 | 0.22 x 0.14 |
| eyebrow left | 901-993, 621-669 | -0.18 | 1.53 | 0.35 x 0.18 |
| eyebrow right | 1065-1134, 626-681 | +0.39 | 1.50 | 0.26 x 0.21 |

- [ ] **E1, sunflower eyes [seen].** Pointed almond, the outer tips striped with fine
      black-and-white lines. White eyeball. Iris is a flower: ragged yellow-green outer
      petals, orange inner petals, dark centre with a white dot. The left one's dark
      centre is a wide slit; the right one's is round.
- [ ] **E2, green eyes [seen].** Half-dome, flat along the bottom. Hot pink upper lid. Large
      dark green half-circle iris hanging from the lid, a lighter green band inside. White
      eyeball, no pupil.
- [ ] **E3, sleepy eyes [seen].** Low, narrow, half shut. Lid runs dusty pink to mustard.
      Mustard-and-black ringed iris looking **inward**: at the right end of the left eye and
      the left end of the right eye. White elsewhere.
- [ ] **E4, triple-iris eyes [seen].** Arched bean, thick black outline, white ends. Three
      overlapping round irises side by side: grey-purple, teal with rings, grey-purple.
- [ ] **E5, red star eyes [seen].** Wide crescent, ends curving down, thick black outline,
      white with a faint mint tint. Red-coral round iris at the top centre holding a pale
      four-pointed star, with short dark lines dropping to it from above.
- [ ] **Eyebrows [seen].** Thick black downward-curving arcs, about 0.07 m thick, soft and
      matte like rubber or foam. The right one's outer end wraps around the trunk.

## 6. Nose, mouth and trimmings

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| plaque between the eyes | 1001-1042, 654-692 | +0.10 | 1.42 | 0.15 x 0.14 |
| purple flower | 925-962, 676-708 | -0.19 | 1.35 | 0.14 x 0.12 |
| cone, overall | 928-1029, 682-753 | -0.06 | 1.26 | 0.38 x 0.27 |
| red ribbon | 902-946, 742-824 | -0.27 | 1.01 | 0.17 x 0.31 |
| mouth, overall | 928-1110, 758-823 | +0.09 | 0.98 | 0.69 x 0.25 |

- [ ] **Nose [seen]:** a real **traffic cone** on its side, wide end on the trunk, sticking
      out toward the viewer and to the **left**, slightly down. Tip at
      (-0.24, 1.22); wide end centred near (+0.04, 1.26).
      Faded salmon pink, one broad white band, pink again, then a small **yellow-orange
      tip**. Dark gap or black base behind the wide end, lower right.
- [ ] The cone is foreshortened. Wide end is about 0.27 m across; **[guess]** real length
      0.45-0.5 m. Match its outline in the photo to set the angle.
- [ ] **Ribbon [seen]:** crimson-magenta satin, tied in a small bow at the cone's tip, one
      long tail hanging down and left to a point at (-0.35, 0.85).
- [ ] **Flower [seen]:** purple and white fabric flower or bow, left of the cone.
- [ ] **Plaque [seen]:** black trapezoid, wider at the top, on the bridge of the nose. Three
      white paw- or skull-like blobs (top right, left, lower right) around a brown centre.
      What the blobs are is unclear: check the photo.
- [ ] **Mouth [seen]:** a wide curved smile, left end higher and partly behind the ribbon.
      Centre-line (X, Z):
      (-0.24, 1.09) → (-0.17, 1.00) → (-0.09, 0.94) → (+0.00, 0.90) → (+0.11, 0.90) → (+0.23, 0.91) → (+0.32, 0.97) → (+0.43, 1.08).
- [ ] **Teeth [seen]:** about 9 blocky, uneven grey-white tiles or stones with dark gaps, each
      about 6 x 5 cm; the third from the left is **yellow-ochre**. Dark rubbery lower lip.
- [ ] **Branch "cigarette" [seen]:** a real dark brown branch, forked at the mouth, running
      down and right to the ground. Path (X, Z):
      (+0.05, 0.90) → (+0.17, 0.86) → (+0.32, 0.81) → (+0.43, 0.72) → (+0.55, 0.60) → (+0.68, 0.43) → (+0.82, 0.25).
      About 5 cm thick, tapering. Mint paint on its lower right side.

## 7. Lower trunk and ground props

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| maze panel | 900-1065, 884-1003 | -0.05 | 0.40 | 0.62 x 0.45 |
| bark arch around the hollow | 1078-1160, 900-1060 | +0.47 | 0.26 | 0.31 x 0.60 |
| hollow opening | 1083-1108, 965-1055 | +0.38 | 0.15 | 0.09 x 0.34 |
| white card face | 993-1019, 1016-1046 | +0.04 | 0.07 | 0.10 x 0.11 |
| pink object | 1130-1150, 1047-1068 | +0.55 | -0.03 | 0.08 x 0.08 |
| white swirl painted on root | 1150-1205, 1078-1100 | +0.69 | -0.15 | 0.21 x 0.08 |
| small cut stump in front | 972-1040, 1088-1142 | +0.04 | -0.25 | 0.26 x 0.20 |
| flat rock pile | 842-955, 1024-1070 | -0.36 | 0.01 | 0.43 x 0.17 |

- [ ] **Maze panel [seen]:** vertical planks (about 7) forming a door-like board that hangs
      clear of the trunk and casts a shadow. Green background, darker green at the bottom.
      Covered in interlocking **sky-blue maze or graffiti letter shapes**, outlined in black
      with yellow-green inside lines. The outline is stepped: the left part starts lower
      and the right edge is cut away by the root. May spell something: check the photo.
- [ ] **Hollow [seen]:** tall narrow opening in the right root, dark, with an orange-ochre
      inner wall and small red and yellow objects at the bottom.
- [ ] **Card face [seen]:** small white upright rectangle with three black dots, two eyes and
      a mouth, leaning against the base.
- [ ] **Pink object [seen]:** small flesh-pink lump or toy by the hollow. Unclear.
- [ ] **Rocks [seen]:** a pile of flat reddish-brown slabs, front left of centre, one large
      slab on top, plus smaller stones around it.
- [ ] **Small cut stump [seen]:** short dark grey stump standing in front, paler flat top.
- [ ] **Mossy stump [seen]:** separate, behind and to the right, at (1235-1335, 812-880) px.
      Further away, so its size can't be read from this scale.

## 8. Paint, by zone

- [ ] Overall: many flowing, wavy, hand-painted lines 1-3 cm wide, psychedelic, following
      the wood grain. Matte, weathered, bare wood showing through. Not glossy.
- [ ] **Top 0.3 m:** mostly bare wood, faded mauve, dusty pink and blue-violet slats.
- [ ] **Forehead, centre:** wavy vertical flames in white, pale yellow, pink and mint over
      red-brown boards.
- [ ] **Around the eyes, left:** blue streaks up high, then pink and white, then an orange,
      coral and **neon yellow** glow around E4 and E5. Right outer edge: neon yellow, orange.
- [ ] **Between E5 and the nose:** pink-white ripples turning sideways, then pale blue.
- [ ] **Cheeks:** sky-blue and turquoise spirals outlined in black. A clear spiral to the
      right of the cone at (1045, 720) px, another at (1095, 700) px, and a hooked one to
      the left of the ribbon at (905, 768) px.
- [ ] **Left cheek edge:** stacked black and pale blue arches at (880, 800) px.
- [ ] **Around the mouth:** concentric teal and green curves following the smile.
- [ ] **Chin:** green, with feathery sky-blue strokes sweeping up from the maze panel.
- [ ] **Left root:** coral and pink streaks high up; at the foot, turquoise and **yellow maze
      lines** matching the panel.
- [ ] **Right root:** pale grey-white arch, bright **mint green** lines running down to the
      ground, faint pink. Dark bare wood near the soil.

| colour | rough hex | used for |
|---|---|---|
| sky blue | #6FC3DC | maze, spirals |
| turquoise / mint | #4FD0B5 | root lines, canopy rim |
| leaf green | #6FA03C | maze panel background |
| dark green | #14614F | E2 iris |
| neon yellow | #D8E84A | glow by E5 |
| coral orange | #F0705A | glow, root streaks |
| hot pink | #D93C86 | E2 lids |
| crimson | #C8104E | ribbon |
| faded salmon | #D98A8E | cone |
| cone tip | #F2B25C | cone tip |
| dusty mauve wood | #8A6A72 | top slats |
| red-brown board | #6E4A42 | centre boards |

Colours are judged by eye from an overcast photo with processing: sample the photo itself.

## 9. Flagpole and leaning branch (left of the stump)

- [ ] **[seen]** A crooked natural pole standing clear of the stump. Base at
      (-1.77, -0.19), slightly closer to the camera than the stump. It leaves
      the top of the frame, so it is **over 4 m tall**. About 7 cm thick.
- [ ] **[seen]** Bark brown with rough knots; mint green paint patches on the lower half.
- [ ] **[seen]** A second branch leans from the pole to behind the left root. Path (X, Z):
      (-1.76, 1.40) → (-1.59, 1.13) → (-1.49, 0.87) → (-1.34, 0.64) → (-1.06, 0.49) → (-0.83, 0.15). The middle is
      pale bare wood; the lower end is dark.
- [ ] Triangular cloth pennants, tied by one edge, hanging limp, dark printed patterns:

| item | photo px (x, y) | X m | Z m | W x H m |
|---|---|---|---|---|
| P1 white, cut off by the frame | 505-532, 0-38 | -1.80 | 3.89 | 0.10 x 0.14 |
| P2 mustard yellow | 500-552, 208-288 | -1.77 | 3.03 | 0.20 x 0.30 |
| P3 lime green | 496-526, 282-360 | -1.83 | 2.75 | 0.11 x 0.29 |
| P4 orange-red | 493-512, 355-421 | -1.86 | 2.50 | 0.07 x 0.25 |
| P5 coral pink | 492-526, 457-527 | -1.84 | 2.11 | 0.13 x 0.26 |
| P6 small grey scrap | 512-526, 528-570 | -1.80 | 1.89 | 0.05 x 0.16 |
| P7 large silver-white | 450-528, 602-715 | -1.91 | 1.48 | 0.29 x 0.43 |
| P8 white rag, on the leaning branch | 560-600, 745-785 | -1.57 | 1.08 | 0.15 x 0.15 |

- [ ] P2 to P5 have black block-printed motifs. P7 is the biggest, grey and white print with a
      dark back.

## 10. Setting (only if asked)

- [ ] Clearing of pale sandy soil under red-brown leaf litter, exposed roots; tall straight
      reddish-brown trunks; dense dark green understorey. Soft overcast light, no hard shadows.

## 11. Build and hand-over

- [ ] Real metres, Z up, transforms applied, origin at ground centre.
- [ ] Separate named objects: `trunk`, `boards`, `canopy_frame`, `canopy_cloth`, `float_01..11`,
      `eye_1L..eye_5R`, `brow_L/R`, `cone`, `ribbon`, `flower`, `plaque`, `mouth`, `tooth_01..`,
      `branch`, `maze_panel`, `card_face`, `rocks`, `small_stump`, `flagpole`, `pennant_01..08`.
- [ ] Paint as image textures (UV-unwrapped). Project the photo for reference, then **paint
      over the people's hands, heads and bodies**; they cover both sides of the trunk.
- [ ] Target: GLB with textures packed, **[guess]** under 150k triangles and 2 x 4K textures,
      since the desktop app will need to load it.
- [ ] Note: the desktop app's ground is flat and only reaches 8 m from the cube, and it has no
      mesh loader yet. Both need work before this can be placed.

## 12. Acceptance checks

- [ ] Render from the photo's viewpoint and overlay it at 50%: outlines within 10 px (4 cm).
- [ ] Root flare measures 1.90 m, or the newer measurement if Evan supplies one.
- [ ] 10 eyes in 5 matching pairs, 2 eyebrows **below** them, 1 cone, 11 floats, 8 pennants.
- [ ] The cone points to the viewer's **left**. The branch runs to the viewer's **right**.
- [ ] No people, and no traces of them in the textures.

## 13. Questions for Evan

1. Where was the 1.9 m measured: at the ground, or higher up?
2. One more measurement (total height, or trunk width at the green eyes) would fix the scale.
3. Is it 5 m forward of the speakers **and** 10 m to stage left?
4. Which way does the face point?
5. Photos of the back, both sides and the maze panel straight on would replace every **[guess]**.
