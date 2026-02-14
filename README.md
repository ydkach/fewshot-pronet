# ProtoNets From Scratch

Reproduced **Prototypical Networks for Few-Shot Learning** in NumPy—no PyTorch, TensorFlow, or autograd safety net. Just N-way/K-shot episodes, metric learning, hand-derived backprop, and me arguing w/ matrix calculus for longer than I should've.

Used sklearn’s tiny `digits` dataset so the whole repo runs offline. Classes 0–6 are used for training; 7–9 stay completely unseen until meta-test. The model learns a linear embedding, averages support embeddings into class prototypes, then classifies queries using distance + softmax.

## What I built

- Episodic N-way/K-shot data sampler
- ProtoNet forward pass and SGD training loop
- Manual backward pass through prototypes, distances, and cross-entropy
- Finite-difference gradient checks for both Euclidean and normalized/cosine behavior
- Five-seed distance-metric comparision
- Held-out evaluation on classes never seen during training

## Results

```text
Held-out accuracy: 81.1%
3-way chance level: 33.3%

Euclidean: 0.770 ± 0.022
Cosine:    0.732 ± 0.030
```

Euclidean won on all five seeds, reproducing the paper’s main distance-ablation result on a completely seperate dataset. Nice when the math actually does what the paper says, for once.

## The part that fought back

The first version trained normally for ~200 episodes, then randomly detonated into `NaN` and fell to chance accuracy. Very cool. Not. 

Raw digit pixels were scaled `[0,16]`, so squared embedding distances got huge and softmax overflowed. Dividing inputs by `16.0` fixed the entire thing. One line. Hours of debugging. One pos commit. 

I kept the broken and fixed versions as separate commits bc the failure is more useful than pretending everything worked first try.

## Limits, before anyone gets excited

This uses 10 classes, an 8×8 grayscale dataset, and a linear embedding—not the paper’s ConvNet or real few-shot benchmarks. The 81.1% result shows the implementation works directionally; it is not comparable to miniImageNet or Omniglot.

The scope is small on purpose: I wanted the full training path to stay understandable, derivable by hand, and testable w/o hiding anything behind autograd. Slightly miserable, honestly pretty fun.
