### The new STC - STRIDE

## Checkpoint 3: 

transform: dilation, fixed length, Hilbert, F stat, 
head: PreVal and simplified RotF

to decide whether to include class or not 

### Eval: 

Done Classification: UCR, Multiverse

Running: Neuroverse


## Next stage

### Adapt C3 

1. Regression: TSER, LSSH-98 
2. Multivariate model: random sample of features
3. Assess C3 with 20k samples and 5k samples
4. Adapt for regression model and test

transform - similarity measure, min per class floor/coverage, PPV cutoff
head - implement stripped down RotF and Preval ridge

5. Sampling strategies
    - Coverage (mask areas)
    - Weighted (avoid bad areas)
    - Reinforcement learning (state model)
4. Spatial multivariate model
    - Sample channels based on locality with EEG
5. Covariance shapelets
   - find shapes in covariance function, does that mean anything?
6. 