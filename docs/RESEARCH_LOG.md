# Research Log — GreenVision Plant Disease Classifier
---

## Session 1 — Transfer learning mechanics: what does "freezing" actually do?

- **Tool:** Claude + PyTorch documentation
- **Time spent:** About 50 min

### Question
When they say "freeze the base model and fine-tune the head," what is
actually happening in the code, and what happens during backpropagation to
the frozen layer?

### Prompts I ran
1. Explain what 'freezing layers' means in PyTorch transfer learning, as well as 
  what changes in the code and what changes during backprop.
2. Follow-up: If a layer is frozen, do gradients still flow through it to
   reach earlier unfrozen layers? Or does freezing stop the gradient entirely?
3. Follow-up: Whats the difference between setting `requires_grad = False`
   and putting the layer in `.eval()` mode, are those the same thing?

### What I learned
- Freezing a layer means setting `param.requires_grad = False` on its
  parameters. Autograd then does not compute or store gradients for those
  parameters, and the optimizer skips them because they are not in or
  ignored by the parameter group.
- **Key correction to my mental model:** gradients still flow through a frozen
  layer. `requires_grad = False` only stops the layer's own weights from being
  updated, it doesn't block the chain rule. If I freeze layer 5 but layer 3 is
  trainable, the gradient still passes backward through layer 5 to reach layer 3.
  Freezing doesn't equal a wall. It's "compute the passthrough gradient but don't bother
  updating my specific weights."

- `requires_grad = False` and `.eval()` are **different and orthogonal**:
  - `requires_grad = False` → controls *weight updates* (the learning).
  - `.eval()` → controls *layer behavior* for BatchNorm and Dropout (BatchNorm
    uses running stats instead of batch stats; Dropout stops dropping).
  - You can have a layer that is frozen but still in `.train()` mode — that's a
    real bug source, because a frozen BatchNorm in train mode will keep updating
    its running mean/variance even though its weights are frozen.
- Practical consequence for two-phase training: in Phase 1 I freeze the
  backbone, but I still need to think about whether the backbone's BatchNorm
  layers are in eval mode. Most tutorials don't mention this.

### What's still unclear
- For EfficientNet-B0 specifically, should the backbone BatchNorm layers stay
  in eval mode during Phase 1 even though the rest of the model is training?
  I think yes, but I want to confirm during
  implementation by checking val accuracy stability.
- Whether to use one optimizer with two parameter groups (different LRs) or to
  literally rebuild the optimizer between phases. Leaning toward two param
  groups.

---

## Session 2 — Fine-tuning vs. feature extraction vs. from scratch; learning rates

- **Tool:** Claude (chat) + the original EfficientNet paper (Tan & Le, 2019) abstract + a transfer-learning blog post
- **Time spent:** About 45 min

### Question
Which of the three strategies, train from scratch / feature extraction /
fine-tuning, is right for GreenVision, and why do pre-trained layers need a
lower learning rate than the new head?

### Prompts I ran
1. Compare training from scratch vs feature extraction vs fine-tuning for a
   38 class image classifier with ~54k images. Which fits best and why?
2. Follow-up: Explain in intuitive terms why the pre trained backbone needs a
   smaller learning rate than the freshly initialized classifier head.
3. Follow-up: Is 54,000 images a lot or a little for fine tuning a CNN?
   What's the general threshold where from scratch becomes viable?

### What I learned
- **From scratch:** only sensible with very large datasets and when the target
  domain is far from anything pretrained weights have seen. 54k images is
  moderate, and leaves are natural images — ImageNet features transfer well.
  Rejected.
- **Feature extraction** (freeze entire backbone, train only the head): fast,
  low overfitting risk, but caps accuracy because backbone features stay
  generic. Good as a *Phase 1*, not as the final model.
- **Fine-tuning** (unfreeze some/all backbone with a small LR): best final
  accuracy when you have enough data to avoid overfitting. 54k images is enough.
  **Decision: two-phase = feature extraction first, then fine-tuning.**
- **Why the backbone needs a smaller LR — the explanation that finally clicked:**
  The backbone weights are already near a good solution. The new head is
  randomly initialized and therefore far from a good solution. On the first
  few batches the head produces a large loss → a large gradient. If that large
  gradient is applied to the backbone with a high LR, it will "wreck" the
  carefully learned ImageNet features before the head has even stabilized, this
  is sometimes called catastrophic forgetting from what I saw. So, Phase 1 freezes the backbone
  entirely so the head can stabilize against fixed features; Phase 2 unfreezes
  the backbone but uses a much smaller LR (often 10× smaller) so the backbone is
  nudged, not shoved.
- Rough intuition I picked up: backbone LR ≈ head LR / 10 is a common starting
  ratio, not necessarily a law. I'd probably play with it if I don't love it.

### What's still unclear
- Exact LR values. I'm planning Phase 1 head LR ≈ 1e-3 and Phase 2 backbone LR
  ≈ 1e-4 / head LR ≈ 1e-4, but these are starting guesses to be tuned against
  the validation curve, not settled numbers.
- Whether to unfreeze the entire backbone in Phase 2 or just the last few
  blocks. Unfreezing everything is simpler; unfreezing partially is maybe safer
  against overfitting. Will test both if time allows.

---

## Session 3 — CNN feature extraction, pooling, and receptive field

- **Tool:** Claude (chat) + CS231n notes (Stanford) + a receptive-field visual explainer
- **Time spent:** Around 55 min

### Question
What do convolutional layers actually learn at different depths, what is
pooling for, and what does "receptive field" mean concretely?

### Prompts I ran
1. Explain how a convolutional layer extracts spatial features. What do early
   vs. late conv layers in a CNN typically learn?
2. Follow-up: What does pooling do and why is it placed between conv layers?
   What would break if I removed all pooling?
3. Follow-up: Define receptive field with a concrete numeric example, and
   explain why a deeper network sees bigger patterns.
4. Follow-up: Show me the formula for the output size after a conv layer and
   after a pooling layer.

### What I learned
- A conv layer slides small learned filters (kernels) across the image; each
  filter detects one pattern (an edge, a texture, a color blob) wherever it
  appears. The output is a stack of feature maps, one per filter.
- **Depth hierarchy:** early layers learn generic low-level features (edges,
  color gradients, simple textures). Middle layers combine those into motifs
  (corners, repeated textures, lesion-like blobs). Late layers learn
  class-discriminative, high-level structure. This is the whole justification
  for transfer learning, the early/middle layers of an ImageNet model are
  already good leaf-edge and texture detectors, so we keep them.
- **Pooling** (e.g. max pool 2×2) downsamples each feature map, halving spatial
  resolution. It (a) shrinks compute, (b) gives small translation invariance,
  a lesion shifted a few pixels still triggers the same response, and (c)
  rapidly grows the receptive field. Remove all pooling → huge feature maps,
  exploding compute, tiny receptive fields, much harder training.
- **Receptive field** = the region of the original input image that influences
  one value in a deep feature map. A single 3×3 conv → receptive field 3×3.
  Stack two 3×3 convs → 5×5. Add a 2×2 stride-2 pool → it roughly doubles. So
  by the late layers of EfficientNet, one feature-map cell "sees" most of the
  leaf, which is why deep layers can reason about whole-leaf disease patterns
  rather than single pixels.
- **Output-size formulas:**
  - Conv/pool: `out = floor((in + 2*padding - kernel) / stride) + 1`
  - Example: 224 input, 3×3 kernel, stride 2, padding 1 →
    `floor((224 + 2 - 3)/2) + 1 = floor(223/2)+1 = 111+1 = 112`.
  - EfficientNet-B0 takes 224×224 and the final feature map before pooling is
    7×7×1280 — confirmed against the PyTorch model printout.

### What's still unclear
- How squeeze and excitation blocks which EfficientNet uses change the feature
  story. Noted as interesting, not really required.

---

## Session 4 — Data augmentation, normalization, and the train/val transform split

- **Tool:** Claude (chat) + torchvision `transforms` documentation
- **Time spent:** ~50 min

### Question
Which augmentations are safe for leaf-disease images, why does normalization
matter, and why must train and validation transforms differ?

### Prompts I ran
1. For a leaf disease classifier, what data augmentations preserves the label
   and which ones could destroy it? Be specific about color and geometric
   transforms.
2. Follow-up: Explain why I normalize with ImageNet mean/std specifically,
   and what concretely breaks if I use the wrong normalization values.
3. Follow-up: Why must validation transforms NOT include random
   augmentation? What goes wrong if they do that?

### What I learned
- **Label-preserving (safe) augmentations for leaves:** horizontal flip,
  vertical flip (a leaf has no inherent up/down), small rotations, small
  brightness/contrast jitter, slight zoom/crop. A leaf is still the same disease
  after being flipped or rotated.
- **Label-destroying (risky) augmentations:** aggressive color jitter, disease
  diagnosis depends heavily on color (yellowing, brown lesions, rust-orange
  spots). Pushing hue/saturation too far can turn a healthy leaf "diseased-
  looking" or wash out a real symptom. Also risky: heavy Gaussian blur (hides
  fine lesion texture), extreme crops (may crop the lesion out of frame
  entirely, leaving a "healthy" looking patch with a disease label). This is
  the key domain-specific insight: standard ImageNet-style heavy color jitter is
  not automatically safe here.
- **Normalization:** EfficientNet-B0's ImageNet weights were trained on inputs
  normalized with `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
  The first conv layer's weights are tuned to expect inputs in that distribution
  (roughly zero-mean, unit-ish variance). Feed it un-normalized [0,1] or
  differently-normalized data and every pretrained filter sees an input shifted
  away from what it expects → transfer learning silently degrades. It won't
  crash; it'll just train worse, which is harder to debug.
- **Train vs. val transforms:** training transforms include random augmentation
  (the model should see varied versions). Validation transforms must be
  deterministic, resize, center crop, normalize, nothing random. If
  validation is randomly augmented, the val metric becomes noisy and
  non-comparable epoch to epoch, and you can't trust it for early stopping or
  for detecting overfitting. Validation must measure the same thing every
  time.

### What's still unclear
- Exact augmentation strength (rotation degrees, jitter magnitude). I'll start
  conservative, flips + small rotation + mild brightness, and only add more if
  I see overfitting. Strength is requiring tuning.
- Whether to use `RandomResizedCrop` (which can crop aggressively) or a gentler
  `Resize` + `RandomCrop`. Leaning gentle to avoid cropping out lesions.

---

## Session 5 — Overfitting, MLflow logging, and inference-time preprocessing

- **Tool:** Claude (chat) + MLflow documentation + FastAPI documentation
- **Time spent:** About an hour

### Question
How do I detect overfitting, what regularization knobs exist, how do I log a
CNN run to MLflow properly, and why is inference preprocessing such a common
source of bugs?

### Prompts I ran
1. How do I detect overfitting in a CNN from the training and validation
   curves? What's the signature pattern?
2. Follow-up: What do dropout and weight decay each do to fight overfitting,
   and how are they different?
3. How do I log a PyTorch CNN training run to MLflow, metrics per epoch plus
   the model artifact? And how do I save/load the model correctly?
4. Follow-up: Why is inference time image preprocessing a classic source of
   bugs in deployed models? What exactly has to match?

### What I learned
- **Overfitting signature:** The training accuracy keeps climbing while validation
  accuracy plateaus or drops, and the train/val gap widens. A small gap is
  normal, but a widening gap is the alarm. Validation loss turning back upward while
  training loss keeps falling is the cleanest signal.
- **Dropout vs. weight decay:**
  - Dropout randomly zeroes activations during training, forcing the network not
    to rely on any single feature → acts like training an ensemble. EfficientNet
    -B0's classifier already has a `Dropout(p=0.2)` layer.
  - Weight decay (L2 regularization) penalizes large weights, pushing the model
    toward smoother, simpler functions. It's an optimizer setting
    (`weight_decay=...` in Adam/AdamW).
  - Different mechanisms, same goal; they're complementary and commonly used
    together.
- **Batch size tradeoffs:** larger batch → faster per-epoch, more stable
  gradient estimate, but more GPU memory and sometimes slightly worse
  generalization. Smaller batch → noisier gradients (a mild regularizer),
  less memory. Plan: start at 32, drop to 16 if GPU memory complains.
- **When to stop:** early stopping — track validation loss, stop when it hasn't
  improved for N epochs (patience), keep the best checkpoint, not the last one.
- **MLflow logging:** use `mlflow.start_run()`, `mlflow.log_params(...)` once for
  config (LR, batch size, epochs, phase), `mlflow.log_metrics({...}, step=epoch)`
  each epoch for train/val loss and accuracy, and log the model artifact
  (`mlflow.pytorch.log_model` or log the checkpoint file). Log each phase as its
  own run, or as nested runs under one parent, so Phase 1 vs Phase 2 stay
  comparable.
- **Save/load:** save `model.state_dict()` (the weights), not the whole pickled
  model object — state_dict is portable and the recommended PyTorch practice.
  On load: rebuild the architecture, then `load_state_dict()`, then `.eval()`.
- **Inference preprocessing — the big one:** the model only ever saw
  validation-preprocessed tensors during evaluation. At inference, the uploaded
  image MUST go through the exact same steps: same resize, same center crop,
  same normalization mean/std, same channel order (RGB), same tensor layout.
  Any mismatch — even subtle, like forgetting normalization or using a different
  resize — shifts the input distribution and the model quietly returns wrong
  predictions. It does not error. This is why I will define ONE preprocessing
  function and import it in both the validation pipeline and the FastAPI service.

### What's still unclear
- `multipart/form-data` file upload vs. base64 JSON for the FastAPI endpoint.
  Leaning multipart (`UploadFile`) just because it's the natural fit for image files and
  lighter than base64. I'll confirm when scaffolding the endpoint.
- Exact early-stopping patience (3 vs. 5 epochs). Depends on how noisy the
  validation curve looks in practice.

---

## Summary — what I now know vs. what implementation will resolve

**Settled enough to design around:**
- Two-phase transfer learning (feature extraction → fine-tuning) is the right
  strategy for 54k images on an ImageNet-pretrained backbone.
- Backbone needs a much smaller LR than the head, and Phase 1 must stabilize
  the head before the backbone is unfrozen.
- ImageNet normalization constants are non-negotiable and must be identical in
  training, validation, and inference.
- Train transforms get augmentation; validation transforms must be deterministic.
- Augmentation must be domain-aware — heavy color jitter is risky for disease
  diagnosis.
- `ImageFolder` assigns class indices alphabetically; that mapping must be saved
  as an artifact and reused at inference.

**Left open for implementation (might change):**
- Phase 1 epoch count (3 vs. 5) and Phase 2 epoch count.
- Exact LR values for each phase (starting points chosen, to be tuned on the
  val curve).
- Whether Phase 2 unfreezes the whole backbone or only the last blocks.
- Augmentation strength.
- Early-stopping patience (3 vs. 5).
- FastAPI upload format (multipart probably preferred, to be confirmed).