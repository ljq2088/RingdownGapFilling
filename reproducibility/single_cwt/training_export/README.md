# Final-stage training

`waveform_loss.py` evaluates the published waveform loss and its derivatives for a batch of whitened A/E predictions, targets and masks. The release's `final_fit.py` supplies the L2-SP penalty, AdamW optimizer groups and learning-rate scheduler. To check their composition with the initialized model, run the following command from the release directory:

```bash
python training_export/check_training_step.py . --device cpu
```

The example loads `final_fit_start` and `l2sp_reference`, evaluates the objective on two synthetic records, backpropagates through DGF, clips the gradient norm and performs one optimizer update in memory. Use `--device cuda` for the GPU check. In the CPU reference run the waveform loss was 0.06086072, the initial unscaled penalty was 0.00045631 and the largest phase-adapter weight update was approximately 0.0000100. These numbers check the training implementation. The paper evaluates performance on independent simulated sources.

## Inputs for a full-population rerun

| Input | Use |
| --- | --- |
| 60,000 clean whitened targets of shape `(2, 1056)` | Source-aligned targets spanning both physical channels. Each source has four fixed suppression masks and signs. |
| Two-channel one-sided noise calibration on 529 bins | Converts between physical and whitened records. The waveform loss uses the calibrated transfer stored in the model. Full data generation also uses the simulator's long-record PSD. |
| Training-noise model | Draw a fresh two-channel stationary Gaussian realization per exposure, from a 40,960-sample parent at 2 Hz. Take 1,056 samples beginning at parent index 10,096. Apply the suppression mask to the signed physical signal, add the noise, then whiten. |
| 1,500 validation sources, masks and two fixed noise views | Score the EMA model on both observations of each source, average direct mismatch, apply the original validation guards and update the scheduler. The reference statistics for the pretrained estimator and the first single-bank fit enter checkpoint selection. |

`data_manifest.json` lists the byte hashes, sizes and array dimensions for the archived target, view, seed, calibration and validation-reference files. These identifiers allow comparison with a separately obtained training corpus. `full_fit_config.json` specifies source permutations, noise seeds, optimization settings and selection rules. Each epoch covers 240,000 exposures in batches of 128. For final fitting, the waveform loss and L2-SP weights are active from the first batch, gradients are clipped to norm one, and the EMA decay is 0.995. The optimizer always uses the current nonaveraged weights. The historical schedule and selection are tabulated in the release's training history.

## Archived implementation

`archive/` contains byte-exact copies of four project scripts. `archive/SHA256.json` gives their paths within the training campaign and their checksums. `run_training.py` records the full driver, including checkpoint/resume and validation-based stopping. `data_online.py` records noise synthesis, masking and validation observations. `waveform_objective.py` and `tail_validation.py` contain the original loss and guard metrics. The portable waveform loss evaluates the final fit's objective, which uses a fully engaged post-peak loss and waveform-only outputs. On seven simulated numerical input records its loss and the gradient with respect to the predicted waveform agree exactly with the archived implementation in float32 on both CPU and GPU.

The archived driver imports the original campaign's model constructors, data caches, simulator and ancillary modules. The public `final_model.py` builds the same final graph directly from `model_source/` and the released state bundle. The executable example exercises this direct construction. Repeating the full fit additionally requires the source-level training and validation inputs listed above. The released `training_noise_factors.npz` contains the 40,960-sample spectrum, discrete Fourier amplitudes, crop start and whitening factors used by the archived noise generator.
