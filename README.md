# Task 2: find a new product without an object detector

A one-shot product finder for a fixed CCTV camera. Classical computer vision only: no training, no learned weights, no pre-trained detector of any kind.

A new product is set up from **one reference photo**: one example box per product, or one per look if the product comes in several (a green orange and a yellow orange). Everything the method knows about a product comes from those examples: its colours, its size on screen, and how light falls on it.

![Scene B of the real photos: 4 apples, 4 oranges and 2 pomegranates, all found and labelled](results/7_result_scene_B.jpg)

## How it works

**Setup, once per camera**

- An empty frame of the line.
- A reference photo with one example of each product (one per look, if a product varies), and a box around each example.

**Every frame**

1. **Colour lock.** The grey belt and rails act as a colour chart. Per-channel gains bring them back to their setup look, which cancels white-balance drift and coloured light.
2. **Search.** The empty frame is first shifted onto the scene by phase correlation, so a camera nudged by a few pixels does not make every background edge look new. Only pixels that changed against it may count, so props that never move drop out (darker but the same colour counts as shadow). Each remaining pixel is scored by how common its colour is in a product's hue/saturation fingerprint (back-projection), then thresholded and cleaned up.
3. **Split.** Hough voting: the visible arcs of each object's outline vote for its centre. The expected object size per image row is measured from lone round blobs in the same frame and from the setup examples. Leftover blobs bigger than two objects are piles: they are cut at their bright-dome peaks (a difference of Gaussians on brightness, sized to the object). Smaller leftovers are split at their narrow necks.
4. **Describe.** Each region gets its own colour fingerprint, its area, and a dome score: does it get darker from the middle to the rim, like a lit ball?
5. **Decide.** Nearest fingerprint by Bhattacharyya distance. With several examples of a product, each example is a look of its own: the region is compared with every example and with their sum, and the closest counts. A region is accepted only if close enough (at most 0.50), of a plausible size (0.25 to 4 times the example's area), and on a blob at least 80% as dome-lit as the example (with several examples, as its least dome-lit one). Everything else is reported as `unknown`, never force-labelled. A label is marked as a close call ("apple or pomegranate?") when a second product is within 0.10 of the first. A small rejected piece that touches an accepted region (a sliver outside the circle, a stem) joins that region.
6. **Colour check on the split.** The split works on outlines, so an object with neighbours on every side has no outline of its own and is shared out among them. Products that colour can tell apart (further than 0.50) form different colour families. An object-sized piece of one family lying inside accepted regions of another is cut out and judged on its own. The cut is kept only if the piece passes as a product and every region that passed before still passes.

The stages on one real photo (scene B):

![The stages on scene B: input, search, mask, centres, regions, result](results/8_stages_scene_B.jpg)

## Run it

```
pip install opencv-python numpy
```

Take three photos with the camera in one fixed position: the empty surface, the reference (one example of each product, apart), and the scene to search. Then mark each example with a box:

```
python pick_boxes.py reference.jpg apple orange
```

It prints the `--ref` arguments for the next command (it opens a window, so it needs a screen). Then:

```
python detect.py --image scene.jpg --empty empty.jpg \
    --ref apple=reference.jpg:410,520,160,150 --ref orange=reference.jpg:700,515,165,160 \
    --out result.jpg --stages stages.jpg --json result.json
```

- `result.jpg`: boxes, labels and counts; rejected regions in grey as `unknown`.
- `stages.jpg`: six panels, one per stage.
- `result.json`: every detection with its distances, dome score and the reason for any rejection.
- The command also prints the median time per frame over 20 runs on one thread (`--repeat 50` for more).
- With two or more products it prints a setup report: how far apart each pair of products is in colour (the same distance the match step uses), in texture and in example size. A pair closer than 0.50 in colour will be mixed up, so the operator learns at setup, before any frame is searched, whether a new product can be told from the ones already enrolled.

Any number of products can be enrolled: name them all in `pick_boxes.py` (repeat a name for a second example) and pass one `--ref` per box.

Options:

| Option | Effect |
| --- | --- |
| Repeat `--ref apple=...` | More than one example of a product |
| `--split disks` | Greedy disk explaining-away instead of Hough voting |
| `--split neck --no-dome --no-lock --no-gate` | Version 1 |
| `--ignore x,y,w,h` | Ignore a camera's on-screen timestamp |
| `--no-size-check` | When the examples were not taken by the same camera view |
| `--texture` | Also reject regions whose fine texture (local binary patterns) differs from the example's: removes most of a glove or cloth of the product's colour. Use only when the examples come from the same camera at the same distance |
| `--loose` | Ratio test: also accept a colour distance up to 0.60 when that product is clearly the closest (at most 0.7x the next). Finds more two-coloured apples; pair it with `--texture`, which removes the extra distractors |
| `--no-pile-split`, `--no-align` | Switch off the 12 Dec additions |
| `--blend-examples`, `--no-colour-check` | Switch off the 13 Dec additions: one averaged fingerprint per product, and no colour check on the split |

To run a whole folder of photos at once (empty.jpg, reference.jpg and any number of scenes), with one result, stage figure and JSON per photo plus a contact sheet:

```
python run_photos.py myphotos --ref apple=myphotos/reference.jpg:x,y,w,h --ref orange=myphotos/reference.jpg:x,y,w,h --texture --loose
```

For phone photos of products on a dark surface, `real_set.py` wraps the same method. It limits the search to the surface, checks that every photo shares the empty photo's view (if not, it runs without the empty-frame check and colour lock), and switches the colour lock off if the camera lowered its exposure when the products came in. `--roi` cuts every photo to the part of the frame where products can be, as a belt region is marked once at setup. The real-photo results below come from the second command:

```
python real_set.py real_photos --blobs reference.jpg        # lists candidate example boxes
python real_set.py real_photos --roi 0,1220,1512,796 \
    --ref pomegranate=135,1485,262,200 --ref apple=382,1392,276,268 --ref pomegranate=817,1310,255,262 \
    --ref apple=614,1532,284,266 --ref orange=880,1612,263,272 --ref orange=210,1674,295,292 --ref apple=624,1780,328,236
```

## Files

The ten files uploaded with the form:

| File | What it does |
| --- | --- |
| `README.md` | This file |
| `detect.py` | The method and its command line |
| `real_set.py` | Runs a set of real photos on a dark work surface: finds the surface, checks whether the camera stayed fixed and kept its exposure, lists candidate example boxes, and writes results. It made the real-photo results below |
| `pick_boxes.py` | Draw a box around each example; prints the `--ref` arguments |
| `make_synthetic_scene.py` | Flat synthetic conveyor scenes with known answers |
| `stress_test.py` | Scores a method on hundreds of synthetic scenes |
| `methods.py` | Switches for the experiments, and Discovery, a mode that needs no reference at all |
| `eval_real.py` | Scores every variant on the Blender frames |
| `eval_fsc147.py` | Scores the method on 328 FSC-147 internet photos |
| `eval_kitchen.py` | Edge-case test on real kitchen photos with look-alike fruit and vegetables |

The rest of the project folder:

| File | What it does |
| --- | --- |
| `run_photos.py` | Runs the plain command line on every photo in a folder and saves results, stage figures, JSON and a contact sheet |
| `blender/blender_scenes.py` | Photorealistic CCTV-style scenes in Blender, with exact instance masks |
| `blender/cctv_data.py` | Turns renders into CCTV-like frames: distortion, noise, auto white balance, timestamp, JPEG |
| `make_figures.py`, `miss_reasons.py` | Figures, and why each missed fruit was missed |
| `fsc147_subset.txt`, `fsc_diagnose.py` | The FSC-147 photos used, and the stage where each missed object was lost |
| `eval_three_products.py` | Kitchen photos again: what changes when a same-colour look-alike (tomato) is enrolled as its own, third product, and how often the close-call mark catches a swapped label |
| `cloth_test.py` | Surface check before shooting: drawn fruit on a photo of a candidate surface, with the surface shifted a little between the empty frame and the scene |
| `dev_eval.py` | Scores any set of options on fixed design and held-out splits of every test set; logs to `dev_log.jsonl` |
| `shake_test.py` | Camera shake: shifts each empty frame by a few pixels, with and without alignment |
| `feature_dump.py` | Shape and texture numbers of every accepted region, used to choose the texture threshold |
| `real_photos/` | The four photos of the final real set |

## Results

| Test | Version 1 | Final method |
| --- | --- | --- |
| Synthetic scenes: 300 scenes, 3,000 fruit, about half touching | 99.3% found, 9 extra detections | 99.8% found, no extra detections |
| Blender CCTV frames: 60 frames, 523 fruit, props, piles, 3 lights, 2 cameras | 52.4% found, 11.6 false hits per frame | 78.6% found, 0.35 false hits per frame |
| Blender frames with the empty frame shifted by 4 pixels (camera shake) | not run | 79.0% found, 0.38 false hits per frame (2.07 without alignment) |
| Time per 960 x 540 frame, one thread of a server CPU | about 20 ms (measured 11 Dec) | about 70 ms |

"Found" means found and correctly labelled. Each product has one example in these tests. With `--texture`, false hits on the Blender frames drop to 0.10 per frame (mostly the glove goes), for 1 fruit lost in 523. With `--texture --loose`, 79.5% are found at 0.10 false hits per frame (synthetic 99.7%). With two more examples per camera (fruit the first run got wrong on setup frames, clicked once; those frames are not scored), the Blender score rises to 88.5% at 0.65 false hits per frame. Extra examples count for more now that each is compared on its own: the same step with `--split disks` gave 81.3% before 13 Dec and gives 85.9% now.

Internet photos, with no empty frame (so the colour lock and the gate are off) and nothing retuned for them. The held-out rows were not used to design the additions of 12 and 13 Dec:

| Test | Final method, 11 Dec | 12 Dec | Final (13 Dec) |
| --- | --- | --- | --- |
| FSC-147: 280 photos, 8 to 60 objects, 11 product-like classes, 3 examples each (a blind guess of the class's average count errs by 11.6 per photo) | count error 17.6 per photo, 30% found | 13.7, 45% found | 11.9, 52% found |
| FSC-147, 104 held-out test photos (blind guess 11.4) | 16.7, 30% found | 12.5, 50% found | 10.9, 57% found (10.1 with `--texture --loose`) |
| Kitchen photos with look-alikes: 115 photos, apples and oranges enrolled from one photo per location | 45% of apples, 57% of oranges, 0.65 wrong hits per photo | 55%, 61%, 0.87 | 55%, 61%, 0.87 (0.64 with `--texture`) |

Comparing a region with each example on its own accepts more regions: on the 280 FSC-147 photos, precision fell from 0.83 to 0.76 while the share found rose from 49% to 52%. Both test sets still fall short of a fixed camera with an empty frame: without one, product-coloured backgrounds join the search, and same-colour look-alikes (a tomato for a red apple) pass the colour match.

Enrolling the look-alike as its own product helps (`eval_three_products.py`, same kitchen photos, one reference photo per location holding all three): with only apple and orange enrolled, 22 of 43 tomatoes were called apple; with tomato enrolled as a third product, 8 were, 25 were labelled tomato, and 3 of 48 apples were called tomato. The close-call mark catches most of what is left: 7 of the 12 swapped labels carried it, against 5 of the 83 right ones.

### Real photos (13 Dec)

A phone resting on a support, the black seat of an office chair by a window, and three fruit: apples in three looks (streaky red and yellow, dark red, pink-red), oranges from green to yellow, and pomegranates as the look-alike. Four photos: the empty seat, a reference photo, scene A (4 apples, 4 oranges) and scene B (the same plus 2 pomegranates). Setup was seven boxes on the reference photo (3 apples, 2 oranges, 2 pomegranates) and the seat as the region to search. No threshold was set on these photos.

| Method | Scene A: 8 fruit | Scene B: 10 fruit |
| --- | --- | --- |
| Final | 8 of 8 right | 10 of 10 right |
| Without the colour check on the split | 8 of 8 right | 8 right, 1 wrong, 1 missed |
| Also with the examples blended into one fingerprint per product (the method as it stood that morning) | 5 right, 3 wrong | 5 right, 4 wrong, 1 missed |

![The seven example boxes on the reference photo](results/5_setup_examples.jpg)

![Scene A: 4 apples and 4 oranges, all found and labelled](results/6_result_scene_A.jpg)

![Scene B under the three versions of the method](results/9_scene_B_step_by_step.jpg)

- The setup report said, before any search, that pomegranate and apple are close (colour distance 0.12, "expect mix-ups") and both far from orange (0.84 and 0.91). Five labels in the two scenes carry the close-call mark "apple or pomegranate?"; all five are right.
- In scene B a green orange sits enclosed by four red fruit. The split shared it out among them, which also spoiled the fingerprint of the pomegranate next to it. The colour check cut it out again.
- The phone slipped by 6 to 8 pixels between the empty photo and the other three; the alignment step took that out. It also lowered its exposure when the fruit came in (the seat became about half as bright), so the colour lock was off.
- Time: about 100 to 120 ms per 960 x 505 frame on one thread. The fruit are about 170 pixels wide, four times their size in the CCTV frames. The whole frame without a region of interest gives the same labels in 220 to 270 ms, and so does a run without the empty photo.

These photos are not a blind test of the two 13 Dec additions: both were written that afternoon with the day's photos on screen (the separate looks after an earlier set, the colour check after scene B of this one). The blind evidence for them is in the tables above. On held-out data the separate looks lowered the count error and found more objects but cost precision (0.80 to 0.74 on the FSC-147 test photos); the colour check found 2 more fruit with fewer false hits on the 33 held-out Blender frames (0.52 to 0.48 per frame).

Two earlier sets from the same day, run with the final method:

| Set | Examples | Result |
| --- | --- | --- |
| Shot by hand, so views differ and there is no empty-frame check | 4 from its reference photo | higher view: 8 right, 2 rejected (a yellow orange with only a green example, a pomegranate at the dome check) |
| | plus 4 from scene A | low view: 9 of 10 (two oranges, one half behind the other, came out as one region); higher view: 10 of 10 |
| Fixed, but the reference photo showed 4 of the 7 looks and the frame edge cut 3 fruit | 4 from its reference photo | scene A: 6 right, 1 wrong, 1 rejected; scene B: 5 right, 2 wrong, 2 rejected. All 3 wrong labels carried the close-call mark |
| | plus 3 from scene A | scene B: 8 of 9 right, the wrong one marked as a close call |

## Limits

- Examples must cover every look of a product. One example cannot stand for a product that varies: on 11 Dec, 69 of the 116 misses and wrong labels on the Blender frames were bi-coloured apples too far from the one reference. On the real photos a green orange as the only example rejected the yellow oranges.
- Colour alone barely separates an apple from a pomegranate (0.12 apart; a match needs 0.50 or less). The labels were right on the final set, but by small margins, which is what the close-call mark says. A cue beyond colour (surface texture at higher resolution, the crown) would be needed to be sure.
- The colour check on the split only works across colour families. An apple enclosed by pomegranates, or any object enclosed by its own kind, is still shared out among its neighbours.
- The colour lock assumes the camera keeps its exposure. A phone lowers it when bright products come into view (the seat became 0.5 to 0.7 times as bright), and brightening the photo back pushes the products past the top of the range: 6 right and 3 wrong labels with the lock on an earlier photo, 7 and 1 without. `real_set.py` switches the lock off when it measures this. A lock that brightens only while the frame has headroom fixed that photo but lost 8 points on the Blender design frames, so it is not in. A real camera should have its exposure fixed at setup.
- Fruit-coloured objects that are not fruit (an orange glove) still pass now and then: 16 false hits in the 33 Blender frames that hold a glove and a tape roll, 3 with `--texture`.
- Strongly coloured light beats one colour correction for the whole frame: 72% found under a warm side light.
- Colourless products (white, black, clear) have no hue to fingerprint.
- Boxy products standing flush against each other leave no arcs or necks to split at.
- The settings were tuned on drawn and rendered scenes; the real photos confirmed them on one surface and one camera only.
- Without an empty frame, backgrounds with the product's colours join the search (FSC-147 above). Piles that fill the frame are cut at their bright domes, but the cuts are rough.
- A camera that turns between the empty frame and the scene is only half corrected: alignment undoes shifts of up to 16 pixels, not turns.
- Look-alikes of the same colour pass unless they are enrolled too: with a red apple as the example, tomatoes, strawberries and red onions get called apples (kitchen photos above).
- Large objects are slow: 100 to 120 ms per frame with fruit 170 pixels wide, against about 70 ms for the CCTV frames.

## Reproduce the experiments

```
pip install bpy        # Blender 5.x as a Python module (Python 3.13)
python blender/blender_scenes.py --out blender/renders --plan full      # 55 renders, about 26 minutes on 2 cores
python blender/cctv_data.py --renders blender/renders --out blender/data
python eval_real.py --data blender/data --out blender/results
python stress_test.py --scenes 300 --with-empty                         # final method
python stress_test.py --scenes 300 --v1                                 # version 1

# FSC-147: annotations from github.com/cvlab-stonybrook/LearningToCountEverything,
# the 384-px images (images_384_VarV2) from the dataset's own download
python eval_fsc147.py --images images_384_VarV2 --ann fsc147_ann --list fsc147_subset.txt --out fsc_results
python fsc_diagnose.py images_384_VarV2 fsc147_ann fsc147_subset.txt final

# Kitchen Fruit & Vegetable Detection (CC BY 4.0), huggingface.co/datasets/omorros/kitchen-fruit-vegetable-detection
python eval_kitchen.py --images data/test --meta data/test/metadata.jsonl --out kitchen_results
python eval_three_products.py --images data/test --meta data/test/metadata.jsonl

# 12 and 13 Dec experiments: an option on the design splits, then once on the held-out splits
python dev_eval.py --name texture --opts '{"texture_check": true}' --sets blender:design,fsc:dev,kitchen:dev,synth
python dev_eval.py --name texture --opts '{"texture_check": true}' --sets blender:check,fsc:test,kitchen:test
python shake_test.py --shifts 0,2,4
```
(`dev_eval.py` expects the FSC-147 and kitchen folders under `data/`, at the paths set at its top.)

## Data credits

- FSC-147: Viresh Ranjan, Udbhav Sharma, Thu Nguyen and Minh Hoai, "Learning To Count Everything", CVPR 2021.
- Kitchen Fruit & Vegetable Detection by Oriol Morros Vilaseca, CC BY 4.0, huggingface.co/datasets/omorros/kitchen-fruit-vegetable-detection.
- Both were used for testing only; none of their photos is part of this submission. The Blender scenes were made for this task.

## How this was made

The code and this README were written with an AI assistant (Claude). The author set the direction, chose what to test and shot the real photos.
