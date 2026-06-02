# Overview

The paper studies fast uncertainty quantification for Segment Anything. Its
method, UncertainSAM, reads SAM2 mask-decoder token embeddings and applies
small MLP heads to estimate expected IoU or uncertainty gaps without repeated
sampling. The reproduction focuses on the main COCO result for SAM2.1 Large:
ranking mask predictions by UncertainSAM uncertainty should improve selective
correction AUC over SAM's own quality score and mask entropy.
