# Contrastive identity approaches

BehaveAI initially used a deliberately minimalist contrastive identity pipeline.
It treated each complete tracker track as a positive class, sampled random positive
and co-occurring negative pairs, trained a small three-layer CNN, averaged the
resulting embeddings per track, and assigned those means with K-means. This was
fast and easy to maintain, but an identity switch inside one tracker track became
incorrect positive supervision for every later training epoch.

The current pipeline follows the more thorough idTracker-inspired approach:

| Minimalist pipeline | idTracker-inspired pipeline |
| --- | --- |
| Complete tracker tracks are positive groups | Tracks are split into conservative contiguous fragments around close encounters, ambiguous assignments, gaps, and motion jumps |
| Small normalized CNN embedding | ResNet18 with an 8-dimensional direct identity output |
| Random balanced pairs | Size- and loss-adaptive sampling of positive and known-different fragment pairs |
| Small contrastive margin | idTracker-style Euclidean positive and negative margins |
| Final epoch is retained | Periodic silhouette validation retains the best model and can stop stable training early |
| One mean embedding per track is clustered | Individual crop embeddings are clustered and converted into fragment-level identity probabilities |
| K-means assignment | Reference-group initialization when available, followed by co-occurrence-aware fragment assignment |
| Ambiguous detections inherit their track identity | Unsafe or over-constrained fragments remain unassigned (`-1`) |

Both approaches use track co-occurrence only as known-negative evidence; tracks
that never overlap are not automatically treated as different animals. The
idTracker-inspired implementation defaults to grayscale, 30 epochs, conservative
fragmentation, and constrained assignment. RGB, duplicate final assignments, crop
caps, and parent-checkpoint initialization remain configurable through BehaveAI.

Minimalist encoder checkpoints are not architecture-compatible with the ResNet18
and cannot be used as parents. Parent checkpoints produced by the idTracker-inspired
pipeline remain compatible, including automatic grayscale/RGB first-layer adaptation.
