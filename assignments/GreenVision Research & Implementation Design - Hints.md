## Why this assignment structure
# Research before implementation: 
You're designing before building. Professional engineers don't start coding and figure it out as they go — they research, make informed decisions, document them, then implement from that plan.
Teaching what you found hard: The best way to solidify understanding is to explain it to someone else. Students who teach a concept they struggled with will retain it better than students who only received it passively.
# Peer learning: 
Every student is researching the same problem from different angles. Presentations expose the class to 12 different design strategies for the same task — some will converge (most will choose two-phase fine-tuning), some will diverge (augmentation strategies will vary). That diversity is valuable.
# Public defense of decisions: 
Q&A simulates code review and design discussion — skills as important as coding. A student who can defend "I chose 3 epochs for Phase 1 because X" has thought more carefully than one who picked 3 because a tutorial said so.
________________________________________
## Hints and guidance
On using AI tools for research:
•	Start broad ("explain transfer learning"), then drill into specifics ("show me the PyTorch code for freezing layers")
•	If an explanation uses jargon you don't know, ask for it in simpler terms or with an analogy
•	Cross-reference: if Copilot says one thing and Claude says something slightly different, that's a signal to dig deeper and understand why
On the implementation guide:
•	Write it for your future self at 11pm on W9D4 when you've forgotten why you made a decision
•	Be specific: "normalize with ImageNet constants" is incomplete. "Use mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] because EfficientNet was pre-trained with these values and changing them breaks transfer learning" is complete.
On choosing a concept to teach:
•	Pick something that genuinely confused you — those make the best teaching topics because you remember what clicked
•	Avoid picking something too basic (what is a tensor) or too advanced (how backprop computes gradients through a conv layer mathematically) — aim for practical concepts that affect your implementation decisions
On presentation prep:
•	Your implementation guide IS your presentation deck — you're walking through it, not creating slides
•	Practice the 7-minute timing — it's harder than it sounds to cover architecture + 2 design decisions in that window
•	Anticipate one hard question: "Why that decision instead of the alternative?" Have the reasoning ready.
