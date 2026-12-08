"""Record what the model "thinks" the final video is at each denoising step (its x0 prediction).

Cosmos-Predict2.5 is a rectified-flow model: at noise level sigma the DiT input is
    x_t = (1 - sigma) * x0 + sigma * noise
and the DiT predicts the velocity v = noise - x0. So the predicted clean latent is
    x0 = x_t - sigma * v,      with sigma = timestep / 1000.
Decoding x0 with the VAE shows when a hallucination first becomes visible.

Like BlockRecorder, this is a forward hook on the loaded network (no Cosmos code is changed),
and it keeps only the cond (prompt) pass.
"""

from contextlib import contextmanager

import torch

NUM_TRAIN_TIMESTEPS = 1000  # Cosmos scheduler: timestep = sigma * 1000


class PredictionRecorder:
    """Usage:

    with PredictionRecorder(pipe.model.net, steps=[3, 7]) as rec:
        pipe.generate_vid2world(...)
    rec.latents[step]                    # predicted clean latent (1, C, T, H, W), CPU
    with text_encoder_on_cpu(pipe):
        decode(pipe, rec.latents[step])  # -> video (3, 93, 704, 1280) in [0, 1]
    """

    def __init__(self, net: torch.nn.Module, steps: list[int]):
        self.net = net
        self.steps = set(steps)
        self.latents: dict[int, torch.Tensor] = {}
        self.num_calls = 0
        self._handle = None

    def __enter__(self):
        self._handle = self.net.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self._handle.remove()

    def _hook(self, module, args, kwargs, velocity):
        step, is_uncond = divmod(self.num_calls, 2)
        self.num_calls += 1
        if is_uncond or step not in self.steps:
            return
        x_t = kwargs["x_B_C_T_H_W"].float()
        sigma = kwargs["timesteps_B_T"].float() / NUM_TRAIN_TIMESTEPS  # (B, 1) or (B, T): per latent frame
        sigma = sigma.reshape(sigma.shape[0], 1, -1, 1, 1)
        self.latents[step] = (x_t - sigma * velocity.float()).cpu()


@torch.no_grad()
def decode(pipe, latent: torch.Tensor) -> torch.Tensor:
    """Predicted clean latent -> video (3, T, H, W) in [0, 1], same as the pipeline's final decode."""
    video = pipe.model.decode(latent.to("cuda"))  # float32, as the pipeline passes it
    return ((1.0 + video[0].float()) / 2).clamp(0, 1).cpu()


@contextmanager
def text_encoder_on_cpu(pipe):
    """Free the GPU for decoding. After each generation the pipeline puts the 7B text encoder back
    on the GPU (offload_text_encoder=True), which leaves no room for the VAE decoder on a 32 GB card."""
    encoder = pipe.model.text_encoder
    encoder.model = encoder.model.to("cpu")
    torch.cuda.empty_cache()
    try:
        yield
    finally:
        encoder.model = encoder.model.to("cuda")
