# Training history of the reported DGF estimator

The selected single-CWT DGF was trained in stages. The following sequence identifies the parameter sets used in its final fit.

1. The waveform backbone was pretrained on auxiliary single-channel ringdowns and adapted to simulated joint LISA A/E observations. The reconstruction objective incorporated joint noise-weighted mismatch together with waveform-error terms. A training-derived basis, coefficient estimators and a residual U-Net were fitted to refine the waveforms. The earlier encoder used separate wavelet inputs and attention without learned query, key and value projections.
2. Learned query, key and value projections were introduced by a gradual transition. Epoch 21 of the resulting multihead-attention fit supplied the reference weights for the later L2-SP penalty. The penalty applies to matching trainable inherited tensors. The single-CWT encoder and its phase adapter are excluded.
3. The wavelet inputs were replaced by one anti-aliased CWT bank. During the first three epochs of adaptation, the backbone was frozen while the new modules were trained. A validation comparison selected the encoder that feeds projected CWT tokens to the backbone. Epoch 10 of its short fit initialized the full single-CWT adaptation. Epoch 25 of that fit supplied the exponential-moving-average (EMA) weights used to initialize the regularization comparison.
4. A six-epoch comparison used 6,000 training sources, four gap views per source and fresh noise at each exposure. The L2-SP run selected at epoch 6 supplied the EMA weights at the start of the final fit. The final fit used 60,000 sources, four gap views per source and the waveform objective with the anchored penalty. It started a new AdamW optimizer and learning-rate schedule. Epoch 89 was selected for testing, and training ended after epoch 124.

## Reading the epoch table

`final_fit_epochs.csv` gives one row per completed epoch. Both validation columns are population means of the direct joint A/E noise-weighted mismatch on the same 1,500 sources. Each column uses a different fixed noise realization. Their arithmetic mean is the selection score. Each epoch was evaluated using EMA weights. The learning rates in the CSV apply **during** the indicated epoch. The archived history instead logs the rates after the end-of-epoch scheduler step.

`qualified` records whether the epoch met the validation criteria. `best_qualified_epoch_to_date` identifies the retained qualifying checkpoint at the end of each epoch. `selected_for_test` marks the final choice. At epoch 89, the original- and second-noise mean mismatches were 0.005897783338247615 and 0.00618058497828505, respectively, giving a validation mean of 0.006039184158266332. The primary 6,000-source test mean at that checkpoint was 0.006731155176787675.

`provenance.json` lists archive-relative filenames and SHA-256 hashes for the underlying training and selection records. These files document the reported training trajectory. Re-executing training also requires the implementation, source data or generation configuration, noise calibration and the parameter states specified above.
