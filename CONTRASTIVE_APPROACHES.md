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

## Accuracy improvement roadmap

These improvements should be evaluated one at a time against the same manually
labelled test subset so that their individual effects can be measured. The list is
ordered roughly from the easiest or most fundamental changes to the more involved
idTracker-style additions.

1. **Increase crop coverage and validate earlier (implemented).** Raise both the
   training and embedding crop caps to 250,000, and begin validation after one
   validation interval. These are now the defaults; the caps still protect memory
   by sampling rather than retaining an unlimited number of crops.

2. **Compare grayscale and RGB input.** Grayscale is now the default and can
   suppress irrelevant lighting, background-colour, and white-balance variation.
   RGB remains available in the GUI for animals whose stable colour or pigment
   differences provide useful identity information. Compare both modes on the same
   labelled subset rather than assuming either will always be superior.

3. **Evaluate median-background suppression (available).** The contrastive CLI and
   BehaveAI GUI can mask static background pixels using a video-wide median
   background. This may prevent the network from learning arena location or static
   texture instead of the animal; its effect on accuracy still needs evaluation.

4. **Improve detection recall.** Missed animals shorten identity fragments and
   remove useful simultaneous-observation constraints. Test a lower detection
   threshold or other detector tuning while monitoring false positives. Training
   frames do not require every individual to be visible; each usable fragment and
   co-occurring pair still contributes evidence.

5. **Prefer track breaks over identity switches.** Tune tracking association
   conservatively so uncertain encounters produce separate fragments instead of a
   single track containing two identities. Contrastive re-identification can join
   fragments later, whereas an undetected switch creates incorrect positive pairs
   and contaminates the training set.

6. **Reject or down-weight contaminated crops.** Filter samples with strong box
   overlap, unusually close centres, low detector confidence, or abrupt changes in
   box size. Rectangular boxes can include another individual during encounters,
   making those crops especially dangerous as identity supervision.

7. **Improve crop normalization and augmentation.** Test consistent padding and
   larger network inputs such as 128 or 160 pixels, along with restrained
   translation, scale, blur, and exposure augmentation. Motion-based orientation
   normalization could also reduce pose variation, while preserving the natural
   180-degree ambiguity when heading is uncertain.

8. **Add confidence-based identity accumulation.** Iteratively accept only
   high-confidence fragments, use them as expanded supervision, fine-tune, and
   repeat. Ambiguous fragments should remain unassigned (`-1`) instead of being
   forced into an identity. This is the largest proposed step toward the full
   idtracker.ai identity-accumulation strategy.
