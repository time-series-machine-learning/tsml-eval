# Study B, guided sampling on HALI

Run hali_c3_guided_ucr.toml and hali_c3_guided_mv.toml from the pinned
ajb/stc-guided worktree. The first screen uses split 0, 10,000 initial
proposals and the existing C3 quota, top-ups and three heads. Train and
test files go to C3Guided-UCR-r0 and C3Guided-Multiverse-r0.

Compare STC-C3 (round robin) to Uniform, then compare each policy to Uniform.
CovHard and CovSoft track visits per source case and channel at the 11 taps.
SupLoc, SupChan and SupBoth pool evidence across cases. Raw and Hilbert
channels are distinct. Only Multiverse runs the channel suppression arms.
Follow BANDIT_SAMPLING.md with the global pilot median for classes with
fewer than five pilot observations. The 2,000 uniform draws count once.
Update evidence after every further 100 proposals, using training scores only.

Each random-source arm saves proposals0.npz beside the main vote predictions.
Labels are encoded training classes. Retention includes replay of initial
draws, excluding separately generated top-ups. Duplicate templates use the
dictionary key (channel, dilation, normalisation and template bytes).
Timing includes diagnostics for these arms. Check the round-robin control
against the original C3 results. Use the uniform training trace to check
whether poor regions predict later poor draws from other cases. Select
combinations on training evidence before the 2,500 and 5,000 draw study.
