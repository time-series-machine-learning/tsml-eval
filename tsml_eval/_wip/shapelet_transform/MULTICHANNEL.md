# Multi-channel shapelets

19 Dec 2026. Shapelets that span several channels at one shared position, the
synchronous design of Bostrom's MST_D (thesis ch. 6) but on a small random channel
subset rather than all channels. aeon's RDST sums over every channel. Over 30
resamples it beats C1 + SimpleRotF by 2.2 points on Multiverse problems with at most
three channels and trails by 0.3 on those with ten or more (none significant). On
the Neuroverse core 90 it trails aeon STC by 4.1 on 33 to 64 channel problems. A
capped subset is the middle ground.

## Design

- `shapelet_channels` (default 1) and `proba_multichannel` (default 0) on
  `BatchShapeletTransform`, passed through `PoolingTransform` and
  `ClassFloorTransform`.
- A candidate keeps its uniformly drawn anchor channel. With probability
  `proba_multichannel` it adds `shapelet_channels - 1` partners drawn without
  replacement from the anchor's channel block. `ClassFloorTransform` sets the block to
  the input channel count, so a shapelet stays within one representation (all raw or
  all Hilbert). Mixing representations is a later option.
- All channels share start, length, dilation and the normalisation flag. Each channel
  is z-normalised on its own. The response at a start is the sum of the per-channel
  dot products, so MAX and PPV, the PPV cutoff and Binary F are unchanged in form.
- Channel draws use their own stream (`[seed, 8]`; floor banks use `[bank seed, 8]`).
  With the defaults nothing is drawn: C1 is reproduced bit for bit (features,
  dictionary and proposal digests, pool statistics) on UnitTest, BasicMotions and
  unequal-length JapaneseVowels, two seeds each.
- Storage: `shapelet_channels_` (ascending channel tuple per shapelet), packed for
  numba as CSR arrays `_transform_set_bounds` and `_transform_set_channels`. Record
  field 3 is the anchor; the values hold one template per channel, channel-major.
  The dictionary digest adds the channel sets only when a shapelet is multi-channel.
- Only the dot-product pooling designs with the single-reference PPV rule support
  multi-channel candidates (C1/C3). Distance designs, overlap removal and the
  global/energy PPV rules refuse them.

## Speed

- Single-channel shapelets use the original fused kernel: no change (profiled
  scoring 0.607 s vs 0.602 s, transform 0.348 s vs 0.346 s on a synthetic 6-channel
  problem).
- Multi-channel kernels loop channels outside starts over a reused response buffer,
  so each pass reads one contiguous channel. Three channels cost 3x per candidate
  (fit 2.9x, transform 3.0x with every candidate multi-channel), independent of the
  total channel count.

## Checks

- Synthetic problem where the class is whether bumps on two channels coincide (each
  channel's marginal identical across classes): single-channel C1 features give 0.55
  test accuracy with a ridge head, multi-channel 1.0 (`tests/test_multichannel.py`).

## Arms

`STC-C3-MC3` (every candidate on three channels) and `STC-C3-MC3-Half` (half of
them), C1 transform with the C3 head, train files. Not run yet: Multiverse split 0
once the current Hali runs finish. EEG later on Iridis.
