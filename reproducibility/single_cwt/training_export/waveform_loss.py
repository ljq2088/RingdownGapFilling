"""Waveform objective of the final two-channel DGF fit, for prewhitened records."""

import torch
from torch.nn import functional as F


def analytic_signal(waveform):
    length = waveform.shape[-1]
    multiplier = waveform.new_zeros(length)
    multiplier[0] = multiplier[length // 2] = 1
    multiplier[1:length // 2] = 2
    return torch.fft.ifft(torch.fft.fft(waveform) * multiplier)


def waveform_loss(prediction, target, gap_mask, transfer):
    """Compute the scalar final-stage objective before the L2-SP term.

    prediction and target: (batch, 2, 1056), whitened.
    gap_mask: (batch, 1056), one in the signal-suppression interval.
    transfer: (2, 529), as stored in model.tail.transfer.
    """
    if prediction.shape != target.shape or target.shape[1:] != (2, 1056):
        raise ValueError("prediction and target must both have shape (batch, 2, 1056)")
    if gap_mask.shape != (len(target), 1056) or transfer.shape != (2, 529):
        raise ValueError("Expected gap masks (batch, 1056) and transfer (2, 529)")
    axes = (1, 2)
    pred_fft = torch.fft.rfft(prediction)
    true_fft = torch.fft.rfft(target)
    a, b = pred_fft[..., 1:-1], true_fft[..., 1:-1]
    true_power = b.abs().square().sum(axes).clamp_min(1e-12)
    pred_power = a.abs().square().sum(axes).clamp_min(1e-12)
    mismatch = 1 - (a.conj()*b).real.sum(axes) / (true_power*pred_power).sqrt()
    relative = (a-b).abs().square().sum(axes) / true_power

    pred = torch.fft.irfft(pred_fft*transfer, n=1056)
    truth = torch.fft.irfft(true_fft*transfer, n=1056)
    squared = (pred-truth).square()
    time_error = (squared.sum(axes) + 2*(squared*gap_mask[:, None]).sum(axes))
    time_error = time_error / truth.square().sum(axes).clamp_min(1e-12)

    z, w = analytic_signal(truth), analytic_signal(pred)
    amp = z.abs()
    peak_amp = amp.amax(-1, keepdim=True).clamp_min(1e-6)
    peak_time = amp.square().sum(1).argmax(-1)
    post = torch.arange(1056, device=target.device)[None, None] >= peak_time[:, None, None]
    region = (amp >= .01*peak_amp) & post
    amplitude_error = F.smooth_l1_loss((pred-truth)/(amp+.03*peak_amp), torch.zeros_like(truth),
                                       beta=.5, reduction="none")
    amplitude_error = (amplitude_error*region).sum(axes) / region.sum(axes).clamp_min(1)
    denom = (w.abs().square()+1e-6*amp.square()).sqrt()*amp.clamp_min(1e-6)
    phase_error = 1 - (w*z.conj()).real/denom.clamp_min(1e-12)
    weight = (amp/peak_amp).sqrt()*region
    phase_error = (phase_error*weight).sum(axes) / weight.sum(axes).clamp_min(1e-6)
    snr2 = (2/1056)*true_power
    reliability = snr2/(snr2+100)
    return (mismatch+.2*relative+.02*time_error+reliability*(.04*amplitude_error+.03*phase_error)).mean()
