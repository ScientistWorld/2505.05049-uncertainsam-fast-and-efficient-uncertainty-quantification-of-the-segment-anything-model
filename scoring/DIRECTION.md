# Direction

Work within the uncertainty-estimation setting for promptable segmentation.
Valid improvements should estimate mask reliability from SAM/SAM2 internals,
mask logits, prompt behavior, or similarly available inference-time signals.

Do not switch the task to training a new segmenter, changing the prompt source,
or using extra labels at evaluation time. The goal is better uncertainty
ranking for masks produced by the same segmentation pipeline.
