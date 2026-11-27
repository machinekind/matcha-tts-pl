"""
E78: edits of VoxCPM2's continuation prompt (prompt_cache["audio_feat"], T x 4 x 64 VAE latents, 40 ms frames).
clean_cache: replace the anchor's pause frames with the latent of digital silence. E78 showed the constant noise floor of
the clones is copied from the anchor's pauses; with clean pause latents the clone pauses drop from -49..-58 dB to
-64..-113 dB while speech quality (UTMOS, DNSMOS) is unchanged.
"""
import tempfile

import librosa
import numpy as np
import soundfile as sf
import torch

_SIL = {}


def gap_frames(wav, n):
    """pause frames (40 ms) of the anchor: energy more than 35 dB under the speech p90, matched to the n latent frames"""
    y, _ = librosa.load(wav, sr=16000)
    y = np.pad(y, (n * 640 - len(y), 0)) if len(y) < n * 640 else y[-n * 640:]   # the encoder pads on the left
    e = 10 * np.log10(np.mean(y.reshape(n, 640) ** 2, axis=1) + 1e-12)
    return e < np.percentile(e, 90) - 35


def silence_latent(tm):
    """latent frame of digital silence (mean over 2 s)"""
    if id(tm) not in _SIL:
        with tempfile.NamedTemporaryFile(suffix=".wav") as t:
            sf.write(t.name, np.zeros(32000, dtype=np.float32), 16000)
            _SIL[id(tm)] = tm._encode_wav(t.name).detach().reshape(-1, 64).mean(0)
    return _SIL[id(tm)]


def clean_cache(tm, cache, wav):
    """continuation cache with the pause frames of `wav` (the prompt audio) set to the silence latent; returns a copy"""
    z = cache["audio_feat"].detach().reshape(-1, 64).clone()
    z[torch.from_numpy(gap_frames(wav, len(z)))] = silence_latent(tm).to(z.dtype)
    return {**cache, "audio_feat": z.reshape(-1, 4, 64)}
