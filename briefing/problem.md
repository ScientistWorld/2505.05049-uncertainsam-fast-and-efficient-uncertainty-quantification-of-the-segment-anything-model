# Problem

The task is to estimate uncertainty for object masks produced by Segment
Anything on natural images. Given an image and a point prompt for an object,
the system returns one or more candidate masks. A useful uncertainty score
should rank failed or low-IoU masks above reliable masks so that a downstream
system can spend correction effort on the most problematic predictions.

The benchmark uses COCO validation images and instance masks. For each selected
object, the prompt is a single positive point at the foreground pixel nearest
the ground-truth mask centroid. The method artifact is a JSONL file containing
one record per prompted object: candidate mask RLEs, uncertainty scores, and
refined-prompt candidate masks.

Success is measured by selective correction. Predictions are sorted by
uncertainty, the most uncertain fraction is replaced by a perfect correction,
and mean IoU is integrated over all correction fractions. Better uncertainty
rankings produce higher area under this curve.

A second target measures prompt refinement: the most uncertain single-point
prompt predictions are replaced by predictions from a deterministic refined
multi-point prompt, and the same normalized AUC is computed.
