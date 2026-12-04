Motion-context temporal anchor / payload patch logic in this build is adapted
from NikoDemon80/ComfyUI-H3-Motion-Context:
https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context

Upstream license: GPL-3.0.
The adaptation removes disk Save/Load and connects the previous sampled H3 latent
directly in RAM inside one ComfyUI DAG.

MiniMax H3 latent-upscaler architecture/normalization used by the optional
Latent Refine mode is compatible with the community model published by
LBH-123-AI:
https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler

Upstream model license: Apache-2.0.
The Extender downloads only the fixed BF16 SafeTensors checkpoint on first use
and verifies its SHA256 before loading it.

RelayVSR video super-resolution support (optional x2 post-processing) is based
on the native RelayVSR implementation in ComfyUI, using model checkpoints
repackaged by Comfy-Org:
https://github.com/kopperx/RelayVSR
https://huggingface.co/Comfy-Org/RelayVSR

RelayVSR was developed by Xijun Wang, Xin Li, Zirui Lang, Suhang Yao,
Haoran Li, and Zhibo Chen. The native x2 variant is credited to LightX2V:
https://huggingface.co/lightx2v/RelayVSR_X2

The original RelayVSR project and Comfy-Org model repository declare
Apache-2.0 licensing. Refer to the corresponding model repositories for the
terms applicable to the individual model checkpoints.

The Extender does not bundle RelayVSR weights or duplicate the RelayVSR
inference engine; it calls ComfyUI's native implementation and downloads the
Comfy-Org x2 model and FlashVAE checkpoints on demand if missing.


FaceRefine (optional face restoration in Final Decode, introduced in v3.2.0)
is adapted from the following open-source projects:

- Carasibana/ComfyUI-H3-FaceRefine (original FaceRefine implementation):
  https://github.com/Carasibana/ComfyUI-H3-FaceRefine
  Original revision referenced by the accelerated project: `d7ae3ee`.
- PullMyBoots/ComfyUI-H3-FaceRefine-Accelerated (accelerated multi-face atlas
  and temporal processing implementation):
  https://github.com/PullMyBoots/ComfyUI-H3-FaceRefine-Accelerated
  Source revision used: `c01bec1444a2e6aa659b571411f6a7d7d5b3b495`.

Upstream license: MIT. Copyright (c) 2026 Carasibana.
The original copyright and full MIT license are preserved in
[face_refine/LICENSE](face_refine/LICENSE), with additional upstream notices in
[face_refine/THIRD_PARTY_NOTICES.md](face_refine/THIRD_PARTY_NOTICES.md).
The Extender embeds its adapted and optimized FaceRefine 0.1.9 engine privately,
with disk-backed processing and integration into the existing Final Decode
pipeline. Credit and thanks to both upstream projects and their contributors.

The Ultralytics runtime and Bingsu/adetailer detector weights have their own
licensing terms. The Extender does not bundle or relicense those weights;
the detector is downloaded on first use when missing.
