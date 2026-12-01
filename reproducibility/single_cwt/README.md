# Ringdown reconstruction with the single-CWT DGF model

This directory contains the estimator used to reconstruct simulated LISA A/E records under the observation model $d=Gh+n$. It includes the model definition, the two weight sets needed to start the final fit, the selected inference weights, and the training history.

| Weight key | Use |
| --- | --- |
| `final_fit_start` | Initialize all parameters and buffers of the single-CWT network. This is the exponential moving average selected at the end of the six-epoch adaptation run. The full-population fit starts a new optimizer and scheduler. |
| `l2sp_reference` | Evaluate the L2-SP penalty on the 349 inherited parameter tensors. Their values come from the pretrained A/E network with learned attention, before it was adapted to the single wavelet bank. |
| `published_estimator` | Evaluate the waveform reconstruction with the weights selected at epoch 89. |

### Run a waveform check

From this directory, in a Python environment with PyTorch, NumPy, SciPy, PyWavelets, pytorch-wavelets, ssqueezepy and psutil, run

```bash
python -m zipfile -e example_and_weights.zip .
python check_example.py --device cpu
```

The example takes eight archived whitened observations and gap masks, constructs the network, and compares its two output waveforms per source with the archived predictions. Use `--device cuda` to run on a GPU. The archive also includes the calibrated channel PSDs and the Fourier amplitudes and whitening factors used for training noise. The software versions and checksums are in [source_manifest.json](source_manifest.json).

### Initialize and check a training update

```bash
python training_export/check_training_step.py . --device cpu
```

This runs one optimizer step on two deterministic synthetic records using the final-fit initialization, waveform loss and fixed L2-SP reference. The [training configuration and source data requirements](training_export/README.md) describe the 60,000-source fit. The [training history](training_history/README.md) identifies the pretrained models, validation rule and selected epoch. [FINAL_FIT.md](FINAL_FIT.md) gives the Python interface to the optimizer and penalty.

The full training and validation records are available from the authors. The [independent test verification](inference_verification.json) compares the selected estimator with the archived predictions on all 6,000 test sources. The eight-record example can be run from the files in this directory.
