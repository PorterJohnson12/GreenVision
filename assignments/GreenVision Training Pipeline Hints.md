Common issues and fixes:
Symptom 	Likely cause	Fix

Val accuracy stuck at ~2.6% after Phase 1	Model architecture broken or data loading failed	Check forward pass with dummy input — does it return [1, 38]?

Loss = NaN after a few batches	Learning rate too high	Reduce Phase 1 lr to 1e-4 or lower

Phase 2 worse than Phase 1	Learning rate on pre-trained layers too high	Use 1e-5 for features, 1e-4 for head

"Expected tensor on device cpu but got cuda"	Data and model on different devices	Add .to(device) to both data and model

Class names in wrong order at inference	Didn't save from ImageFolder or reconstructed manually	Load from the MLflow artifact, don't reconstruct

## On using your implementation guide: 
When stuck, check your guide first. The decision you documented 3 days ago is probably the answer to why your code isn't working now.

## On MLflow: 
Tag your runs descriptively — phase1_lr1e3_aug_v1 beats run_1. You'll have 5+ runs by the end — clear names make comparison possible.

## On context files: 
Test them: after committing copilot-instructions.md, open a new file and write a comment like # load the PlantVillage dataset and create train/val dataloaders — does Copilot suggest code that uses your constants and conventions? If not, your instructions need more specificity.
