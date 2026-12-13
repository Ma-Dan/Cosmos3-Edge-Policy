"""Runtime inference fast-paths for Cosmos3OmniPipeline on Mac/MPS (bit-exact).

The stock pipeline VAE-encodes the full conditioning video (chunk_size + 1
frames). In action/policy mode only frame 0 is a real observation and only
latent frame 0 is conditioned — the VAE output of every other frame is
multiplied by (1 - vision_condition_mask) = 0 and replaced by noise.
Encoding 33 frames to use 1 costs ~43 s of a ~63 s query on an M5.

``patch_vae_first_frame_encode`` detects the zero-tail pattern (frames 1.. all
zero, matching the RoboLab server convention) and encodes frame 0 only,
zero-padding the remaining latent frames. Outputs are unchanged; the official
cosmos-framework server does the same ("the model only encodes frame 0").
"""

import types

import torch


def patch_vae_first_frame_encode(pipe) -> None:
    """Instance-level patch: VAE-encode only frame 0 for zero-tail action clips."""
    def _encode_video_first_frame(self, x: torch.Tensor) -> torch.Tensor:
        """[B,3,T,H,W] -> normalized latents [B,z,T//4+...,H',W'].

        When frames 1..T-1 are all zero (policy placeholder clip) or identical
        copies of frame 0 (the pipeline's repeat-padding), only latent frame 0
        is ever conditioned in action mode, so only frame 0 is encoded; the
        remaining latent frames are zero (their x0 values are discarded by the
        conditioning mask anyway). The causal VAE makes latent 0 depend only on
        input frame 0, so this is bit-exact.
        """
        if x.ndim == 5 and x.shape[2] > 1:
            tail = x[:, :, 1:]
            zero_tail = not bool(tail.any())
            repeat_tail = bool((tail == x[:, :, :1]).all())
            if zero_tail or repeat_tail:
                head = self._encode_video_original(x[:, :, :1])
                latent_t = x.shape[2] // 4 + 1 if (x.shape[2] - 1) % 4 == 0 else head.shape[2]
                full = torch.zeros(
                    (head.shape[0], head.shape[1], latent_t) + head.shape[3:],
                    dtype=head.dtype, device=head.device,
                )
                t = min(head.shape[2], full.shape[2])
                full[:, :, :t] = head
                return full
        return self._encode_video_original(x)

    if getattr(pipe, "_encode_video_original", None) is None:
        pipe._encode_video_original = pipe._encode_video
    pipe._encode_video = types.MethodType(_encode_video_first_frame, pipe)
