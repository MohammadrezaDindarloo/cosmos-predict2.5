"""Record DiT block outputs ("residual stream") during Cosmos inference, using forward hooks.

Nothing inside Cosmos is modified: hooks are attached to the loaded network and removed afterwards.

How Cosmos calls the network: for every denoising step it runs the DiT twice,
first with the prompt (cond) and then with the negative prompt (uncond).
So for each block, call number k belongs to step k // 2, and even calls are the cond pass.
We keep only the cond pass.
"""

import torch


class BlockRecorder:
    """Usage:

    with BlockRecorder(pipe.model.net, blocks=[0, 14, 27], steps=[0, 35]) as rec:
        pipe.generate_vid2world(...)
    rec.activations[(step, block)]  # tensor (T, H, W, D), bfloat16, on CPU
    """

    def __init__(self, net: torch.nn.Module, blocks: list[int], steps: list[int]):
        self.net = net
        self.blocks = blocks
        self.steps = set(steps)
        self.activations: dict[tuple[int, int], torch.Tensor] = {}
        self.num_calls = {b: 0 for b in blocks}
        self._handles = []

    def __enter__(self):
        for b in self.blocks:
            handle = self.net.blocks[b].register_forward_hook(self._make_hook(b))
            self._handles.append(handle)
        return self

    def __exit__(self, *exc):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _make_hook(self, block: int):
        def hook(module, inputs, output):
            call = self.num_calls[block]
            self.num_calls[block] += 1
            step, is_uncond = divmod(call, 2)
            if not is_uncond and step in self.steps:
                # output: (B=1, T, H, W, D) -> keep (T, H, W, D)
                self.activations[(step, block)] = output[0].detach().to("cpu", torch.bfloat16)

        return hook

    @property
    def num_steps_seen(self) -> int:
        """Denoising steps actually run (sanity check for the cond/uncond bookkeeping)."""
        return self.num_calls[self.blocks[0]] // 2
