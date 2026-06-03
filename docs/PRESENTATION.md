# GreenVision — Final Presentation (W10D3)

> 10 min talk + 2 min Q&A. Convert the slides below to your deck; the **Speaker
> notes** are what you say, the **Demo script** is the live walkthrough, and
> **Q&A prep** has tight answers to the likely questions. Suggested timing in
> brackets.
>
> **For the slide-maker (handoff):** turn each `### Slide N` into one slide — the
> bullets are slide content; **Speaker notes** go in the notes field, not on the
> slide. Target ~11 content slides + a title; keep them sparse (3–5 bullets each).
> Insert images where flagged: the architecture diagram (Slide 3 — the ASCII
> diagram in IMPLEMENTATION_GUIDE.md "Decision 9"), the MLflow val-accuracy curve
> and `GreenVision @ Production` view (Slide 5), `artifacts/confusion_matrix.png`
> (Slide 5), and a dashboard screenshot (Slide 6/7). Tone: clean,
> technical-but-accessible — this is a graded final. Every number you need is in
> this file.

---

### Slide 1 — Title + the problem  [0:45]
- **GreenVision — leaf-disease diagnosis for growers.**
- A farmer photographs a sick leaf and needs *which* disease, not "something's
  wrong" — because the treatment and urgency differ.

**Speaker notes:** Set the stakes: a confident *wrong* diagnosis is worse than
"I don't know" — it sends the grower to spray the wrong thing at the wrong rate.
Everything in the system is built to avoid that quiet failure.

### Slide 2 — Stakeholder & the decision  [1:00]
- User: grower / agronomist in the field, on a phone.
- Decision: which treatment to apply, and how urgently.
- Cost of error: wasted spray, crop loss, resistance — and lost trust.

**Speaker notes:** This frames why we report a specific `Crop___Disease`,
a confidence score, *and* a treatment with a source + disclaimer.

### Slide 3 — Architecture  [1:15]
- Diagram: data → training (EfficientNet-B0, two-phase) → **MLflow Registry @
  Production** → **FastAPI** `/predict` → **Streamlit** dashboard.
- One repo, clean layers: `greenvision` package (training **+ serving**) · `app/`
  dashboard · `artifacts/` contracts. (Show the repo map or the Decision-9 diagram.)

**Speaker notes:** Call out the two contracts that make it trustworthy: the
*shared* `val_tf` (training == serving preprocessing) and `class_names.json`
(saved at train, loaded at serve — never reconstructed).

### Slide 4 — Data & fine-tuning strategy  [1:30]
- 39 classes (38 PlantVillage + a `Background_without_leaves` reject class),
  ~55k images; stratified 80/10/10; ImageNet normalization.
- **Two-phase partial fine-tuning:** Phase 1 train head on a frozen backbone →
  Phase 2 unfreeze the *later* blocks (`features[5:]`) with differential LRs.
- Why partial, not full: keep generic early features → better field
  generalization for a fraction of a point of lab accuracy.

**Speaker notes:** This is the "justify your strategy" slide — name the
alternatives (feature-extraction caps accuracy; full unfreeze overfits the lab
backgrounds) and why partial wins for *this* deployment.

### Slide 5 — Training results  [1:30]
- **Test accuracy 99.28%**, macro-F1 0.991 — vs 2.6% random baseline (+96.7 pp).
- Phase 2 added +3.9 pp over Phase 1 (the gate shipped Phase 2).
- **MLflow screenshot:** val-accuracy curve + `GreenVision @ Production`.
- What the ~0.7% wrong is: intra-corn fungal look-alikes (Gray leaf spot ↔
  Northern leaf blight ↔ common rust) — the confusion matrix + top-5 pairs are
  **live in the dashboard's 📊 Model performance tab** (shown in the demo).

**Speaker notes:** Be honest that 99% is the *lab* number; the field number is
lower (see limitations) — that maturity scores well.

### Slide 6 — Serving layer  [1:15]
- FastAPI `/health` + `/predict` (multipart upload) → disease + 0–1 confidence +
  top-3 + treatment; loads the Production model once at startup.
- Streamlit dashboard calls the API over HTTP; formats names, shows a
  confidence tier, treatment, and an AI disclaimer.
- **Edge path:** ONNX export — **~6.8× faster on CPU**, runs with no Python; the
  catch is preprocessing must be replicated. Cloud API is the MVP; ONNX is the
  offline-rural production move.

### Slide 7 — Live demo  [2:00]  → see Demo script below

### Slide 8 — Reflection  [0:45]
- **What changed during implementation:** the dataset was 39 classes (not 38),
  and we switched full→partial unfreeze. Surprise: with label smoothing, val
  *loss* kept falling after val *accuracy* plateaued, so early-stopping never
  fired — Phase 2 ran the full cap.
- **Tested the field gap directly:** a real field photo (a leaf in a cluttered
  garden) read as "no leaf"; background-removal preprocessing didn't rescue it —
  confirming the gap is lighting/species/crop, not just background.
- **With more time:** field training data + proper out-of-distribution rejection
  beyond the Background class.

### Slide 9 — Limitations & risks  [0:45]
- **Lab ≠ field:** 99% is the lab number; field photos (light / background /
  species) are harder, and softmax is overconfident on true out-of-distribution input.
- **Leakage checked:** a perceptual-hash scan found ~1.3% near-duplicate
  train↔test images (a known PlantVillage trait) — sub-percent impact, so 99% is
  real but mildly optimistic.
- Treatment text is curated / illustrative (cited + disclaimer). It's a decision
  *aid*, not an authority.

---

## Demo script (~90s, rehearse it)
1. **Setup (before the talk):** `python scripts/make_samples.py`; two terminals —
   `python -m uvicorn greenvision.serve:app --port 8000` and
   `python -m streamlit run app/dashboard.py`. Dashboard open, API "connected" in
   the sidebar.
2. **Healthy:** upload `samples/healthy__*.jpg` → "Tomato — Healthy", high
   confidence, "no treatment needed." *(One sentence: same preprocessing as
   validation, so what it scored is what it serves.)*
3. **Diseased:** upload `samples/diseased_late_blight__*.jpg` → "Tomato — Late
   blight", high confidence, **treatment + high urgency + source**. *(This is the
   product: name → action.)*
4. **Edge case (pick one):**
   - Wrong file type: upload a `.txt` → clean error, no crash; **or**
   - Non-leaf: upload `samples/edge_non_leaf__*.jpg` (or any non-leaf) → "No leaf
     detected" / low confidence. *(Explain the Background class + the <40% rule.)*
5. **(Optional) resilience:** stop the API → dashboard shows a friendly "start
   the API" message, not a stack trace.
6. **Model performance tab:** switch to **📊 Model performance** — KPIs (99.28%
   test acc), the confusion matrix, per-class F1, and most-confused pairs, all live
   from the API. *(The visual answer to "what does it get wrong?")*

---

## Q&A prep (likely questions)
- **"Why this fine-tuning strategy vs. the alternatives?"** Feature-extraction
  caps accuracy (backbone never adapts); full unfreeze maxes the *lab* split but
  overfits PlantVillage's uniform backgrounds and is slowest. Partial unfreeze
  adapts the class-discriminative later blocks while the generic early edge/texture
  layers stay frozen — best generalization for the field, at a tiny lab cost.
  Differential LRs (head 1e-4 / backbone 1e-5) keep Phase 2 from shoving the
  pretrained weights off their optimum.
- **"What does the part it gets wrong look like?"** ~0.7% on the lab test set,
  concentrated in genuinely look-alike pairs — the three corn fungal diseases
  confuse each other, and tomato spider-mites vs. target-spot. It's biology, not
  a pipeline bug (show the top-5 confused pairs). The real risk is field
  conditions, not these pairs.
- **"Walk me from clicking 'Diagnose' to the result."** Dashboard sends the image
  bytes to `POST /predict`; the API decodes → flattens to RGB → applies the
  *shared* `val_tf` (Resize 256 → CenterCrop 224 → ImageNet normalize) → model →
  `softmax` → top-3 → looks up the treatment by class name → returns JSON; the
  dashboard formats the name, shows the confidence tier, and renders the treatment
  + disclaimer. Preprocessing is byte-identical to validation by construction.
- **"Why ImageNet normalization — what breaks otherwise?"** The backbone was
  pretrained expecting that input distribution; wrong mean/std silently shifts
  inputs off what the conv filters learned — accuracy drops with **no error**.
  It lives in one constant, used in training, validation, and serving alike.
- **"How do you handle a near-tie between the top two classes?"** Confidence is
  the max softmax probability; below 0.40 we return "uncertain," and we *always*
  return the top-3 so a near-tie is visible and the user can decide or re-shoot.
  Label smoothing keeps those probabilities calibrated rather than falsely spiky.
- **"Is 99% real / does it work in the field?"** On the lab split, yes — I even
  ran a perceptual-hash leakage scan (~1.3% near-duplicate train↔test images,
  sub-percent impact). But it's a *lab* number: I tested a real field photo and it
  failed (read as "no leaf"), and background-removal preprocessing didn't rescue
  it. Honest answer — the system is production-shaped; the model is
  benchmark-trained and would need field data to deploy.
