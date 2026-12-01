# Adaptive SD matched network experiment

2026-11-18. Frozen A–G ×20R on ResNet18/CIFAR10/cut2, 10×3000, B128/56,
Dirichlet .1, seed42. Client0–2 UL/DL Uniform[9,11],3–6 [45,55],7–9 [90,110]
Mbps; independent directions and links, redraw once/round, common trace for all
variants. Identical Client1.5TFLOPS, Server20TFLOPS, propagation/loss/jitter0.
Real CUDA0 learning, online virtual FLOPs and transfer timing; no sleep/scaling.

Prepare from verified Adaptive SD recovery02 in the keepalive container:
`PYTHONDONTWRITEBYTECODE=1 python -m adaptive_network.prepare` (fresh only).
Then launch the frozen `source/adaptive_network/launch.py` detached. All7 matched
3R×2batch smokes and independent raw timing audit must pass before fresh20R runs.
Source and input manifests checked every round; prior files protected.
No checkpoint/resume; stop on any error; no additional experiment after completion.
