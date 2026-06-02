# GreenVision Training Report

## Results

- **Final val accuracy: 99.26 %** (best epoch 99.30 %)
- Naive baseline (random): 2.6 % (1 / 39 classes)
- **Improvement over baseline: +96.7 percentage points**

Held-out **test** set (touched once, after training was frozen):

| Metric | Value |
|---|---|
| Test accuracy | **99.28 %** |
| Test macro-F1 | 0.991 |
| Test min-class F1 | 0.899 — `Corn___Cercospora/Gray_leaf_spot` (n=51), the only class under the 0.90 gate |
| Shipped phase (gate) | **Phase 2** (val 99.26 % vs Phase 1 95.35 %, +3.9 pp) |
| Test-vs-val gap | 0.02 pp → no leakage / no over-fit to the val split |

## Fine-tuning strategy

- **Approach used:** two-phase transfer learning with a **partial unfreeze**.
  *Phase 1* — freeze the whole EfficientNet-B0 backbone (BN in `.eval()`), train
  only the fresh `Linear(1280, 39)` head (head LR 1e-3, ≤5 epochs, stop on a
  val-accuracy plateau). *Phase 2* — unfreeze the later blocks `features[5:]`,
  keep the early edge/texture blocks `features[:5]` frozen + in `.eval()`,
  differential LRs (head 1e-4 / backbone 1e-5), `ReduceLROnPlateau` on val_loss,
  early-stop patience 5, cap 40. Boosters: `label_smoothing=0.1`, weight EMA
  (decay 0.999, shipped), tempered inverse-frequency class weights (train split
  only), bf16 autocast.

- **Why this strategy — alternatives considered + tradeoffs:**
  | Option | Tradeoff | Verdict |
  |---|---|---|
  | Feature-extraction (backbone frozen throughout) | Fastest, most overfit-resistant, but caps accuracy — backbone never adapts to leaf structure | Rejected: leaves accuracy on the table |
  | Full unfreeze (all backbone trainable in Phase 2) | Highest *lab-split* ceiling, but most prone to overfitting PlantVillage's uniform backgrounds → worse on real field photos; slowest | Rejected: optimizes the wrong distribution |
  | **Partial unfreeze (`features[5:]`)** — chosen | Adapts the class-discriminative later blocks while the generic early edge/texture layers stay frozen → regularizes and should generalize better to field conditions, at a tiny cost to the lab ceiling | **Chosen** |

  Phase 1 first lets the random head stop producing destabilizing gradients
  before the backbone is touched (avoids catastrophic forgetting); differential
  LRs keep Phase 2 strictly additive (backbone nudged at 1e-5, not shoved). For
  PlantVillage specifically — 55k controlled-background images — the deployment
  risk is a model that aces the lab split but fails on a farmer's phone photo, so
  the partial unfreeze trades a fraction of a point of lab accuracy for
  robustness.

- **Learning rate(s):** Phase 1 head 1e-3; Phase 2 head 1e-4, backbone 1e-5.
  Pre-trained layers get a 10× smaller LR than the freshly-initialized head.
  Optimizer: AdamW (betas (0.9, 0.999), eps 1e-8, weight_decay 1e-4).
- **Total epochs:** Phase 1 = 5, Phase 2 = 40 (ran to the cap — see surprise).
- **Training time:** ~53 minutes (RTX 4060 Laptop, cu118, bf16, batch 64).

## What changed during implementation

Revised from the Assignment 8 design, and why:

- **38 → 39 classes.** The delivered data is the Mendeley
  *Plant_leave_diseases_dataset* (`without_augmentation`), which adds a
  `Background_without_leaves` reject class. `NUM_CLASSES` is now derived at
  runtime and asserted to 39. (Bonus: the background class lets the W10 service
  reject non-leaf uploads instead of inventing a disease.)
- **Full unfreeze → partial unfreeze** (`features[5:]`), for field
  generalization over peak lab-split accuracy (see the table above).
- **Added** label smoothing (0.1), weight EMA, and proactive tempered
  inverse-frequency class weighting — the ~36× imbalance (152→5,507 imgs/class)
  would otherwise starve minority-class F1.
- **Early-stop patience 3 → 5** and **Phase 2 cap 25 → 40** to use the GPU
  headroom rather than stop on a noisy val dip.
- **Dataset discipline:** train from `without_augmentation` + augment on the
  fly; the pre-augmented variant is never split over (leakage).
- **MLflow pinned `< 3`** so the assignment's Production *stage* flow works
  (MLflow 3 removed stages); runs in a dedicated project venv.

## Most surprising finding

**Phase 2 never early-stopped — it ran the full 40-epoch cap.** With
`label_smoothing=0.1`, the validation *loss* kept decreasing monotonically to the
last epoch even though validation *accuracy* had plateaued at ~99.2 % by epoch
~24. The final ~16 epochs bought ~0.1 pp for ~20 minutes of compute. Lesson:
early-stopping on `val_loss` is largely ineffective once label smoothing is on
(the smoothed loss keeps creeping down after accuracy saturates) — early-stopping
on a val-accuracy / macro-F1 plateau, or a lower Phase 2 cap (~20), would roughly
halve training time at no real accuracy cost.

Secondary: the only sub-0.90 class is `Corn___Cercospora_leaf_spot Gray_leaf_spot`
(test F1 0.899, n=51), a textbook-hard case the model confuses with the other two
corn fungal diseases (Northern Leaf Blight, Common Rust) — visually genuine
look-alikes, not a pipeline bug.

## Ready for Assignment 10

- Model in Production: ✓ (`GreenVision` v1 @ Production, `mlflow.pytorch.load_model("models:/GreenVision/Production")` verified)
- Class names artifact saved: ✓ (`class_names.json` logged in the Production run)
- Shared `val_tf` for inference parity: ✓ (`from greenvision.transforms import val_tf`)
- Next: Build serving layer (FastAPI `/health` + `/predict`, Streamlit dashboard)

---

### MLflow screenshots to attach (deliverable)

Run `mlflow ui` in the venv, then capture:
1. The **val-accuracy curve** from the best run (the Phase 2 nested run).
2. The **`GreenVision` model @ Production** in the Model Registry.
