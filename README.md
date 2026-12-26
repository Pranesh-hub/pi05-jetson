# pi0.5 on edge GPUs

The pi0.5 vision-language-action robot policy on an 8 GB Jetson Orin Nano Super, with custom CUDA kernels in true 8-bit.

- [`pi05_jetson`](pi05_jetson): Jetson Orin Nano Super, 179 ms per answer (50 movements, 2 cameras, 10 denoising steps)
- [`pi05_laptop`](pi05_laptop): the same on a laptop or PC with an NVIDIA RTX card, 62 ms on an RTX 4060 Laptop

The 8-bit weights are on Hugging Face: [P-240771/pi05-libero-8bit](https://huggingface.co/P-240771/pi05-libero-8bit). They come from
`lerobot/pi05_libero_finetuned_v044`. Tested in the LIBERO simulator, not yet on a real arm.
