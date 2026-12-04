# Third-party notices

This project is derived from
[Carasibana/ComfyUI-H3-FaceRefine](https://github.com/Carasibana/ComfyUI-H3-FaceRefine),
revision `d7ae3ee`, released under the MIT License. The original copyright and
license text remain in [LICENSE](LICENSE).

The accelerated nodes are an additive extension. Existing upstream node IDs and
their workflow contracts are retained.

This standalone adaptation uses code from PullMyBoots/ComfyUI-H3-FaceRefine-Accelerated,
revision c01bec1444a2e6aa659b571411f6a7d7d5b3b495, supplied as a ZIP.
Upstream: https://github.com/PullMyBoots/ComfyUI-H3-FaceRefine-Accelerated
Changes: private engine, lazy atlas planner, per-shot processing, strict size
filter, bounded disk-backed video I/O, single ComfyUI node and automatic detector download.
The upstream MIT copyright/license is retained. The Ultralytics runtime and
Bingsu/adetailer detector weights have their own licensing terms; this project
neither bundles their weights nor relicenses them.
