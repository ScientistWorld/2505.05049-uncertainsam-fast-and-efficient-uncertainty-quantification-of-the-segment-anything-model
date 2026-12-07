# Problem

Segment Anything (SAM2.1 with the Large backbone, frozen) takes an image and a point
prompt and returns three candidate masks: SAM2's multimask output, in its fixed order.
Interactive tools and downstream pipelines need to know which predictions are
unreliable. They can then ask for a correction, or for a better prompt, where it pays
most, instead of spending effort uniformly.

## Benchmark objects

The objects are listed in `data/coco_val_tasks.jsonl`: 21,071 objects on 4,844 COCO
val2017 images. These are every non-crowd instance with an area of at least 1024
pixels. Each record gives:
- the image: `data/downloads/coco/val2017/<file_name>`;
- the object id;
- one positive point prompt. This is the foreground pixel nearest the centroid of the
  object's mask after a 5×5 erosion. If the erosion leaves nothing, the un-eroded mask
  is used.
- the split. `dev` covers about one third of the images, and their labels are available.
  `test` covers the other two thirds, and their labels are hidden.

## What a method must produce

Run SAM2.1-L once with this point (multimask output) and give each of the three
candidate masks two scores:
1. **Segmentation uncertainty.** Higher means the candidate is more likely to be a poor
   mask of the intended object, i.e. a low IoU with its ground-truth mask.
2. **Prompt uncertainty.** Higher means the prediction would improve more if the user
   gave a refined prompt: eight positive points spread over the object instead of one.

## What is available, and what is not

Available for building a method:
- COCO train2017 images and instance labels;
- the val2017 labels of the dev images;
- the SAM2.1-L checkpoint and its code.

Not available: the labels of the test images, and anything derived from them.

## What counts

- **Ranking quality on the hidden test objects.** See `evaluation.md`.
- **What the method adds on top of the frozen SAM2.1-L.** Its learned parameters are
  counted and capped at 22.44M, which is 10% of the backbone.
- **Fixed backbone and inputs.** The backbone, the prompt, the object set and the
  correction targets are fixed. They are not part of what a method can change.
