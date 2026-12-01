# Initialize the final DGF fit

The optimizer starts from `final_fit_start`, the selected single-CWT pilot state. The training objective uses a second object, `l2sp_reference`, which contains 349 named inherited parameter tensors from the preceding learned-attention model. The new CWT encoder and phase adapter receive gradients from the waveform objective. Training begins with a fresh AdamW optimizer, scheduler and exponential moving average initialized to the starting model state.

Extract `example_and_weights.zip` in this directory and load the architecture from `model_source/`.

```python
from final_model import load_dgf
from final_fit import L2SP_STRENGTH, configure_final_fit

model, reference = load_dgf("model_source", ".", role="final_fit_start", device="cuda")
penalty, optimizer, scheduler = configure_final_fit(model, reference)
```

For each training batch, the full loss is the supervised waveform objective plus `L2SP_STRENGTH * penalty()`. Clip the gradient norm to one before each optimizer step. After the step, update the moving average of each parameter with decay 0.995 and copy the model buffers. At the end of each epoch, step the scheduler with the two-noise validation mean evaluated at the moving-average weights. The training data, gap masks, noise calibration and selection metrics enter separately.

The unscaled penalty at the supplied starting weights is approximately 0.00045631264. Strict loading with `role="published_estimator"` gives the epoch-89 evaluation state, whose unscaled penalty is approximately 0.00017871213. The original CUDA float32 implementation and this module give identical penalties and anchored-parameter gradients at both states. The parameter grouping, element order, initial learning rates and weight decay of every AdamW group match the archived trainer.
