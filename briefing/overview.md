# Overview

The paper studies fast uncertainty quantification for the Segment Anything
Model (SAM2). This gym uses its COCO / SAM2.1-Large setting. A frozen SAM2.1-Large
turns an image and one point into three candidate masks. A method scores each
candidate twice:
- **segmentation uncertainty:** how likely the mask is wrong;
- **prompt uncertainty:** how much a richer prompt would help.

Correction effort or prompt refinement can then go to the predictions that gain
most from it.

Scoring uses a hidden split of COCO val2017, about two thirds of its images. The
visible dev split (the other third) and COCO train2017 are available for building
and checking a method. The benefit side is the ranking quality. The constraint side
is that the backbone stays frozen and the parameters the method adds are counted
and capped.
