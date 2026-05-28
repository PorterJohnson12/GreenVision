# Audience Observation Notes — W9D3

> **To be filled in DURING the W9D3 presentations.** This file is a template —
> the assignment requires notes from at least 3 classmates' presentations. Submit this after all presentations.
>
> For each presenter, capture three things:
> 1. One design decision you found insightful (and want to incorporate)
> 2. One question you'd ask them (write it even if you don't get to ask it)
> 3. One specific takeaway for your own guide

---

## Presentation 1 — Quinn Evans

- **Insightful design decision:**
  CrossEntropyLoss for high class loss. That's a pretty good idea and might show improvement.

- **Question I'd ask:**
  "Are you going to change or experiment with your 80/10/10 train/val/test set? Why or why not?"
  "At what point do you unfreeze the backbone during the phases?"

- **Takeaway for my own guide:**
  Keeping general decisions in a concise manner for copilot. 38 are the different diseases, but there's one more class which it the healthy class.

---

## Presentation 2 — Ted Roper

- **Insightful design decision:**
  While not used, I thought it was interesting that he researched the different models to see what would work best, and decided that
  the current model was the best mix of accuracy and compute.

- **Question I'd ask:**
  "Are you unfreezing the entire backbone? Why or why not?"

- **Takeaway for my own guide:**
  Defining specific test train val splits, and metrics in general, more clearly. 

---

## Presentation 3 — Gracie

- **Insightful design decision:**
  Multiple support files for smaller things, like config.yaml to keep metrics to keep specific files cleaner.

- **Question I'd ask:**
  "How many epochs did you choose to use?"
  "What was your backbone to head LR ratio?"

- **Takeaway for my own guide:**
  Implement support files and better structure. Store the data after splitting.

---