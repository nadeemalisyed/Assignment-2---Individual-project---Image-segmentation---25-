# How sensitive is five-class segmentation to coarse annotation boundaries?

Syed Nadeem Ali (24065385). Semantic segmentation of a mixed ADE20K and COCO sample into five classes: 0 background, 1 person, 2 car, 3 chair, 4 clock.

## The question and the arms

`Syed-label-noise.ipynb` asks how much test quality is lost when the outlines in the training masks are drawn coarsely, and where in the image the loss appears. The only factor that changes is the training masks. Every target instance in a training mask is eroded or dilated by a random radius before training; validation and test masks are never touched.

| Arm | Training masks | Radius per instance | Seeds |
|---|---|---|---|
| clean | as annotated | none | 3301, 3302, 3303 |
| mild | each instance eroded or dilated | 1 to 2 px | 3301, 3302, 3303 |
| strong | each instance eroded or dilated | 3 to 6 px | 3301, 3302, 3303 |

The noise is drawn per instance from a generator seeded by seed, image and instance, so it is fixed per image and seed, and the mild and strong arms of a seed share the direction of every change. Held fixed in all nine runs: EfficientNet-B1 encoder (ImageNet weights) with a light UNet++ style nested-skip decoder, AdamW with ReduceLROnPlateau on validation fg4, cross-entropy with class weights proportional to frequency to the power minus 0.75 (fitted once on the clean training pixels, background 1, every weight capped at 25 so that the rare clock class cannot dominate the loss), the number of updates, and the exact sequence of 288 px training crops for a given seed. The split (seed 3390) deals duplicate groups into 20 multilabel stratified folds and groups them 14, 3 and 3. A pretrained SegFormer-B3 (ADE20K) is scored on the same test images as an outside reference.

## Files

| File | Purpose |
|---|---|
| `Syed-label-noise.ipynb` | the whole study in one notebook |
| `requirements.txt` | packages the notebook imports |
| `README.md` | this file |

## Where the data go

Put `RMDS_segmentation_dataset_semA_2026.zip` in the working folder (on Colab, `/content`). An extracted folder holding `annotations.json` and `images/` also works. Put the Gemini images in a folder `gemini/` (files `01.png` to `10.png` and `prompts.txt`) or zip them flat as `Gemini-images.zip` beside the dataset.

## Running on Colab

1. Open the notebook in Colab and choose Runtime, Change runtime type, T4 GPU.
2. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` with the Files pane. If either is missing, the input cell of section [01] opens an upload box for it (for the Gemini zip you may cancel; section [19] then prints a message and the rest of the run completes).
3. Runtime, Run all.
4. Read the timing pilot in section [10]. If the projected total is above the session budget, the cell names the setting to lower (`epochs`, default 20, or `steps`, default 120, in the settings cell) and the value that would fit; change it and Run all again.
5. When the last cell finishes, `syed_evidence.zip` downloads by itself. Keep it, and also save the executed notebook (File, Download, .ipynb). An idle Colab runtime loses `/content`.

`FRESH_START` in the first code cell is `True` by default and removes `syed_evidence/` and `syed_work/` left by an earlier session. After a disconnection, set it to `False` and Run all again: finished runs are reused when their run key (a hash of every training setting and of the split manifest) matches.

Every setting can be overridden from the environment as `SA_` plus the field name in capitals, for example `SA_EPOCHS=2`; this is meant for a short check on a laptop, not for the reported run.

## Run order

| Section | What it does |
|---|---|
| [01] | decision rule, start-clean switch, installs, settings dataclass, figure style, results database, inputs |
| [02] | five-class label maps: polygons and both RLE formats decoded at original size, same-class union, painting order person, car, chair, clock, crowd regions to ignore; decoding check figure |
| [03] | near-duplicate screen (Canny edge-density signature, Hamming distance, confirmed by density correlation and grey thumbnails), multilabel stratified folds grouped 14, 3 and 3, per-split class table |
| [04] | training split exploration: pixel budget, instance sizes, co-occurrence, share of each class near its outline, instance thickness, outline contact between classes, and the design choices they drive |
| [05] | the perturbation generator (crowd and ignore pixels left as they are) and the measured label disagreement per class and arm, with an example |
| [06] | capped class weights, the per-seed crop plan shared by all arms, the share of the weighted loss per class in the planned crops, the data feed |
| [07] | EfficientNet-B1 encoder and nested-skip decoder |
| [08] | scoring at original resolution with distance bands, metric and band checks on hand-worked examples |
| [09] | one training run, the disputed-pixel monitor and the run cache |
| [10] | timing pilot and projected run time |
| [11] | the nine runs and training curves |
| [12] | selection on validation only |
| [13] | test scores per run, per arm and per class, paired per-class drop against outline exposure |
| [14] | test errors by distance to the true outline |
| [15] | paired image-level bootstrap and the decision |
| [16] | example test images chosen by rule |
| [17] | pretrained comparator (SegFormer-B3, ADE20K) |
| [18] | deployed checkpoint reloaded and checked, `segment_image` for any image |
| [19] | Gemini images through the deployed model |
| [20] | settings record and the evidence zip |

## How long it takes

The reported run used a Colab Tesla T4. The timing pilot of section [10] measured 0.097 s per update and 12.8 s per validation pass and projected about 89 min in total (budget 110 min), so no setting was changed. The actual run took 50.0 min from the first code cell to the archive, with each of the nine training runs taking about 5.1 min.

## What the run writes

Everything is under `syed_evidence/`, zipped as `syed_evidence.zip`.

| Path | Content |
|---|---|
| `results.sqlite` | every result row: runs, epochs, per-class scores, band errors, label disagreement, split statistics, instances, comparator and Gemini shares |
| `tables/*.csv` | each summary table exactly as printed, produced by SQL over `results.sqlite` |
| `figures/*.png` | every figure in the notebook |
| `confusion/*.npz` | per-image 5 by 5 confusion counts for validation and test of every run, also split by distance band; the comparator's test counts |
| `split_manifest.csv` | image id, file name, split, fold and duplicate group |
| `decision.json` | the bootstrap contrasts and verdicts |
| `settings.json` | all settings, run key, split digest, device, projected minutes |
| `deployed_weights_fp16.pt` | weights of the deployed run in half precision |
| `segment_any/`, `gemini_out/` | label maps (PNG, values 0 to 4) and overlays written by `segment_image` |

The checkpoints of all nine runs stay in `syed_work/checkpoints/` and are not zipped.

## Segmenting a new image

After the notebook has run (or after reloading the deployed weights into `OutlineNet(pretrained=False)`):

```python
labels = segment_image("my_photo.jpg", save_as="segment_any/my_photo")
```

`labels` is an array at the original image size with values 0 to 4; with `save_as` the label PNG and an overlay with a class legend are written to `syed_evidence/segment_any/`.

## Reproducibility

The split, the noise, the crop plans and the bootstrap draws come from seeded NumPy generators, and each run seeds Python, NumPy and torch before building its network. cuDNN autotuning and mixed precision are on for speed, so a rerun on another GPU can differ in the last digits of a score; the reload check in section [18] reports whether the saved weights reproduce the stored counts exactly.
