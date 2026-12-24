# Shapelets on coupling series

20 Dec 2026, Claude, from a discussion with Tony. Proposed, not implemented. Multivariate
only: on univariate problems the new block is empty and STRIDE is unchanged.

## Question

Riemannian EEG classifiers (MDM, tangent space with a linear model) classify on the
covariance between channels, estimated over the whole trial. They ignore waveform shape,
which suits signals whose waveform does not repeat but whose power and coupling do.
STRIDE's shapelets do the opposite: a fixed shape, located anywhere. Does STRIDE gain if it
can also find local patterns in how channels co-vary over time?

## Idea

For a channel pair (a, b) and a window length w, the coupling series is the sliding
correlation (or covariance) of a and b:

    r_ab(t) = corr(x_a[t : t + w], x_b[t : t + w])

It turns the multivariate series into "how coupled are a and b, over time". Ordinary STRIDE
shapelets are then drawn on coupling series exactly as on the raw and Hilbert channels. A
shapelet on r_ab finds a pattern in the coupling, such as "a and b lock together, then
separate", at any position.

- The Hilbert envelope already adds local power, the diagonal of a sliding covariance.
  Coupling series add the off-diagonal part. Together they are a sliding, local version
  of the covariance that Riemannian methods summarise globally.
- Unlike a covariance window matched as a whole (alternative 1 below), a coupling
  shapelet has temporal shape: it can tell rising coupling from falling coupling.
- Scoring, selection, the class floor, PPV calibration and the head need no change: they
  work on response features, not on what the template was drawn from.

## Design choices

| Choice | Proposal | Why |
|---|---|---|
| Measure | Correlation (coupling only) in the first arm; covariance as a later arm | Correlation separates coupling from power, which Hilbert already covers |
| Pairs | Random distinct pairs, at most P per problem (P = number of channels, so the series count doubles at most) | All pairs is C(C-1)/2: 2,016 for 64 channels, about 460,000 for PEMS-SF |
| Window w | Drawn per coupling series, log-uniform between max(8, m/64) and m/4 | Plays the role dilation plays for shapelets; short windows are noisy, long ones blur the event |
| Length | Window centred on t and clipped at the ends, so every coupling series keeps length m | Keeps equal-length arrays; avoids padding with flat runs, which interact badly with z-normalisation |
| Source channels | Raw channels only in the first arm | One change at a time; coupling of Hilbert envelopes (amplitude coupling) is a later arm |
| Seeding | Pairs and windows drawn from the transform's random state at fit and stored, so transform rebuilds the same series | Reproducibility and identical train/test features |
| Constant windows | Correlation set to 0 where either window has zero variance | Flat segments are common in Multiverse data |

Sliding correlation costs O(m) per pair from prefix sums of x_a, x_b, x_a², x_b² and
x_a x_b, so building P coupling series costs about as much as one pass over the data.

## Arms (Multiverse, split 0, 42 problems, against the same-run STC-C3)

| Arm | Change from STC-C3 | Question |
|---|---|---|
| STC-C3-Couple | Coupling block (correlation, raw pairs) appended as a third representation | Do coupling shapelets help? |
| STC-C3-TS | No coupling block; global tangent-space covariance features added to the ridge only | Does covariance carry information STRIDE lacks, without any shapelets? |
| STC-C3-Couple-Cov | As Couple with covariance in place of correlation | Does local power in the pair add anything over Hilbert? Run only if Couple gains |

STC-C3-TS is the control that tells us whether localising in time matters. If TS gains as
much as Couple, the shapelets are not earning their place and a simpler hybrid would do.
If neither gains on the Multiverse, test on the Neuroverse (EEG) before dropping the idea,
since that is where covariance methods are strongest. Report EEG-like Multiverse problems
(SelfRegulationSCP1/2, FingerMovements, MotorImagery, FaceDetection, HandMovementDirection
and similar) as well as the full collection.

Baselines for the EEG stage: R-MDM and CSP-SVM, already run in EEGBench through
pyriemann; aeon-neuro has the affine-invariant and log-Euclidean distances, Riemannian
KNN, CSP and xDAWN covariance transforms.

**Decision rule**, as for Study A: take Couple to resamples 1 to 9 if it gains on balanced
accuracy with p < 0.05 on the Multiverse, or gains clearly on the EEG problems without
losing elsewhere, at a cost Tony accepts. Drop it if there is no gain at 1.5x the cost or
more.

## Check before any cluster time

A synthetic problem with two noise channels. In class 1 their correlation rises to 0.8
during a burst of 10% of the series at a random position; elsewhere, and in class 0
throughout, they are independent. Per-channel marginals are identical in both classes
(the confound from the multi-channel demo, RESEARCH_GUIDE.md mistake 6). Expected:

- STC-C3 near chance (no shape or power difference on any single channel);
- STC-C3-TS weak (a short burst barely moves the whole-series covariance);
- STC-C3-Couple near perfect.

Also check that with the coupling block off, the transform reproduces STC-C3 bit for bit.

## Implementation notes

- Representations are added in `add_representations` (`_class_floor.py`), which assumes
  equal-sized channel blocks (`_channel_block = n_channels // (1 + diff + hilbert)`). The
  coupling block has P series, not C, so the block bookkeeping (and the multi-channel
  partner rule, which takes partners from the anchor's block) has to handle unequal
  blocks.
- Pairs and windows must be drawn once at fit and stored; `add_representations` is
  currently stateless and is called again in transform.
- Retained shapelets should record their block, as Hilbert ones do
  (`representation_retained`), so we can report how many come from coupling series.
- Cost: up to 1.5x the channels gives up to about 1.5x the candidate scoring work only if
  draws increase; at a fixed 10,000 draws the extra cost is building the series and
  transforming test cases on more channels. Expect well under the 1.8x of MCR3.

## Alternatives considered

1. **Covariance windows matched whole** (Riemannian shapelets). Template: the k×k
   covariance of a window over k channels from one training case. Response: minimum
   affine-invariant distance to the sliding covariance, and the fraction of windows within
   a threshold. Global Riemannian classification is the special case of one window over
   the whole series and all channels, which makes a clean framing. But a window has no
   temporal shape, and for k = 2 with correlation it reduces to matching one number, which
   coupling series already contain. Needs shrinkage for short windows. Keep as a later
   arm if coupling series work.
2. **Covariance chooses the projection.** CSP filters (fitted on training data only) or
   random channel weightings, then single-channel shapelets on the projected series.
   Covariance picks which mixture to look at rather than being the feature.
3. **Band-pass filtering.** Raw broadband EEG covariance is dominated by low frequencies.
   For the Neuroverse, a filter bank (or a random band per coupling series) may matter
   more than anything above. Leave until the EEG stage.

## Shapes in the whole-case covariance matrix

Tony asked whether there are shapes in the d×d covariance matrix of a whole case (d
channels). A shapelet needs three things: a template, a set of places to match it and a
distance. In time the places are every start position, which is what gives shapelets their
position invariance. The axes of a covariance matrix are channels, which usually have no
natural order, so "a shape in the matrix" depends on an arbitrary ordering unless the
channels have one (a sensor line, frequency bands, an electrode layout). The real question
is what set of places a covariance template is matched over.

1. **Channel-subset shapelets ("graphlets").** Template: the k×k correlation submatrix of
   one training case over channels S (k = 3, say), read as a small weighted graph such as
   "a and b strongly coupled, c coupled to neither". Response: the best match over all
   k-subsets of another case's channels, up to permutation. This is the exact counterpart
   of sliding over time: it finds a coupling motif among any channels. Cost is
   C(d, k) × k! per match, about 250,000 for d = 64 and k = 3, so subsets must be sampled.
   Doubt: in EEG which electrodes are involved usually matters, so invariance across
   channels may throw away the signal. It suits problems where the same motif can occur
   among different sensors.
2. **Fixed-position blocks.** The same k×k submatrix at the same channels in every case,
   with no sliding. This is Riemannian classification on a channel subset: random k×k
   tangent-space features. A natural random feature, but not really a shapelet.
3. **Ordered summaries of the matrix.** The sorted eigenvalue spectrum is an ordered
   series that does not depend on channel order; its shape says how many dominant
   components there are and how fast they decay. Cheap, but short (d values) and global,
   so better as features than as shapelets.
4. **The matrix as a graph or image.** Common in neuroimaging with functional
   connectivity matrices: graph measures (hubs, clustering, modularity) and CNNs built for
   connectivity matrices. BrainNetCNN (Kawahara et al., NeuroImage 2017) has filters that
   combine all edges sharing a node, respecting graph structure rather than treating the
   matrix as an image. This is the nearest existing work, but it is deep learning on one
   matrix per subject, not shapelets.

Two quick searches (20 Dec) found no shapelet work on covariance matrices. The closest hits
use shapelets and channel graphs separately (for example Du et al. 2024,
arXiv:2411.18043). Not an exhaustive search.

**One frame for all of this.** A time shapelet slides over time. A coupling-series shapelet
slides over time on a coupling series. A channel-subset shapelet slides over channel
subsets of the whole-case covariance. Combining the last two slides over both time windows
and channel subsets: a localised version of the Riemannian approach.

**Order.**

1. STC-C3-TS (above) first: if the whole-case covariance carries nothing STRIDE lacks,
   shapes inside it are unlikely to help.
2. If it does, an arm with reading 1 (k = 3, a sample of channel subsets per match)
   against reading 2 at equal cost. That comparison tests whether invariance across
   channels helps or hurts.

## Open with Tony

- Correlation or covariance first (proposed: correlation).
- The cap P on pairs, and whether pairs should be chosen by something better than chance
  (for example the most correlated or least correlated pairs on training data) once the
  random version has been tested.
- Whether coupling of Hilbert envelopes (amplitude coupling, common in EEG) should be in
  the first arm.
- Whether the screen runs on Iridis alongside the Study A follow-ups.

## 2D shapelets in the correlation image (Tony, 24 Dec 2026)

Built (`_image_shapelets.py`); first run `stc-strider-corr2d-eeg-core90-r0` (Iridis 6, orc). Tony's idea: make each case's d x d
matrix, treat it as an image, look for a shapelet as a 2D convolution, and take MAX and PPV
of the activation map.

- **Image.** Correlation between channels over the whole case, one image for the raw series
  and one for its first differences. The Hilbert transform would repeat the raw image.
  Covariance is an option (`measure`), not an arm yet.
- **Patch.** 3 x 3 pixels cut from a training case's image, dilated across channels. Away from
  the diagonal it says how three channels relate to three others.
- **Activation map.** Dot product at every row and column on or above the diagonal, as the
  image is symmetric. Half the patches are z-normalised, not 80%, because the strength of a
  correlation matters as well as its pattern.
- **Features.** MAX and PPV, with the PPV threshold from another case of the class. Ranked by
  Binary F on at most 1,000 cases.
- **Size.** A separate block beside STRIDER's features, a quarter of its size: 2,500 draws, up
  to 500 patches, at least 25 allowed per class. STRIDER's shapelets are unchanged, so a
  difference comes from the patches. Below 3 channels it is STRIDER.

| Arm (`STC-C3-Lean-S1000-K2000-MCR3` +) | Channel order, the same for every case |
|---|---|
| `-Corr2D` | as supplied |
| `-Corr2DClustered` | related channels next to each other, from training cases |
| `-Corr2DRandom` | random: the control |

**What the control means.** Random order keeps the correlations and destroys the layout. It is
not a "no information" control: a widely spread patch has few places to go, so it recognises
particular channels. On synthetic data where only the layout gives the class away, supplied
order scores 1.00 with 16 and 40 channels, random order 0.84 and 0.61.

**Cost,** one core: scoring 1,000 cases takes about 10 s for 32 channels, 30 s for 64 and 140 s
for 128. It grows with d squared, so PEMS-SF (963) and DuckDuckGeese (1,345) will be slow.

**First study:** EEG core 90, split 0, 270 fits, against STRIDER's stored results. Rule, set before any result:

- Supplied or clustered order goes on to the Multiverse 66 if it beats STRIDER on balanced
  accuracy with p < 0.05 (Wilcoxon over problems) and log loss is no worse. If neither does,
  drop it.
- If it does not also beat random order, the gain is from correlation and not from the image,
  and a simpler feature should replace the convolution.

**Result (24 Dec): fails the rule, dropped.** EEG core 90, split 0. All 90 problems in every arm,
0 failures, same test labels and same STRIDER shapelets throughout.

| | Acc | Bal acc | Log loss | Fit (h) | Max GB |
|---|---|---|---|---|---|
| HC2 without TDE | 54.95 | 52.55 | 0.897 | 1,626 | not recorded |
| Clustered order | 52.77 | 50.92 | 0.958 | 7.9 | 51.8 |
| STRIDER | 52.55 | 50.61 | 0.965 | 6.8 | 51.7 |
| Random order | 52.22 | 50.43 | 0.963 | 7.8 | 51.7 |
| Supplied order | 52.32 | 50.42 | 0.964 | 7.8 | 51.8 |
| MR-Hydra | 52.14 | 49.69 | 16.5 | 18.3 | 131.6 |
| Majority | | 40.60 | 0.972 | | |

Against STRIDER on balanced accuracy: clustered +0.31 (45/45, p=0.73), supplied -0.18 (42/47,
p=0.65), random -0.18 (34/50, p=0.16). No log loss difference is significant. Neither order
beats random order (clustered +0.49, p=0.18; supplied -0.01, p=0.86), so the layout adds nothing
we can detect.
