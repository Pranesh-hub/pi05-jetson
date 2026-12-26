# pi0.5 on edge GPUs

pi0.5 is a robot policy: it looks at camera pictures, reads an instruction such as "put the bowl on the plate" and gives the next movements of
the arm. This project runs the whole model on an 8 GB **Jetson Orin Nano Super**, with its own CUDA kernels in 8-bit. A version for laptops and
PCs with an NVIDIA RTX card is included.

## Speed

One answer = the next 50 movements, from 2 cameras, with all 10 denoising steps.

| | Jetson Orin Nano Super | RTX 4060 Laptop |
|---|---|---|
| **One answer** | **179 ms** | **62 ms** |
| Vision + text | 42 ms | 15 ms |
| Backbone (Gemma 2B) | 81 ms | 25 ms |
| Action expert | 55 ms | 22 ms |
| GPU memory | 2.7 GB | 2.7 GB |

**Compared with the original on the same Jetson** (openpi's PyTorch code, bf16, all 968 tokens, without `torch.compile`):

| | Original | This version | Faster by |
|---|---|---|---|
| Vision + text | 166 ms | 42 ms | 4 x |
| Backbone | 723 ms | 81 ms | 9 x |
| Action expert, 10 steps | 621 ms | 55 ms | 11 x |
| **One answer** | **1.50 s** | **179 ms** | **8.4 x** |

The original's weights (7.5 GB) do not fit on the 8 GB board, so for this measurement all its layers shared the weights of one layer: the same amount of
work, but no usable answers. With different weights in some of the layers it took 1.53 s. `torch.compile` could not be measured, it does not run on this
board's software; it would probably make the original faster. The gain comes from the kernels, the 8-bit weights and fewer picture tokens together.

The first version of this project, built with TensorRT, took 538 ms.

## Does it still solve tasks?

Tested in the LIBERO simulator, with the simulator on a PC and the model on the Jetson:

| | Long tasks solved (LIBERO-10) | Time per answer in the simulator |
|---|---|---|
| First version, all picture tokens | 46 of 50 | 606 ms |
| **This version** | **48 of 50** | **178 ms** |

The new version asked for a new answer every 6 movements, the first one every 10. A difference of two attempts is within luck: the point is
that no loss was visible. The compression settings were chosen on LIBERO, so
other tasks may do worse. It has not been tested on a real arm yet.

## How it works

- **8-bit weights, all in GPU memory.** 2.7 GB with the work space; nothing is read from disk during an answer.
- **Own CUDA kernels.** 8-bit matrix products on the tensor cores, joined with the steps before and after them (activation, scaling, norms).
  Vision encoder, backbone and action expert each have their own attention kernel.
- **Fewer picture tokens.** Plain surfaces such as a table or a wall keep only a few tokens, objects keep theirs.
- **Shared weight loads.** Two denoising steps at a time use one load of the weights, because memory is the bottleneck on the Jetson.
- **A quiet CPU.** CPU and GPU share one current limit on the Jetson, so the program sleeps while it waits instead of slowing the GPU down.

## Following moving objects

pi0.5 aims at where an object was in its last picture. [`moving_objects`](moving_objects) finds the object with the fixed camera in every step and shifts the
plan along with it, without changing the model. Bowl from a moving belt onto the plate, in the simulator, 8 attempts each:

| | 3 cm/s | 5 cm/s | 7 cm/s |
|---|---|---|---|
| Without tracking | 8 | 5 | 2 |
| **With tracking** | 8 | 7 | **8** |

## Start

| Folder | For |
|---|---|
| [`pi05_jetson`](pi05_jetson) | Jetson Orin Nano Super, JetPack 6 |
| [`pi05_laptop`](pi05_laptop) | RTX 30 or newer, Windows or Linux (tested on an RTX 4060 Laptop with Windows) |
| [`moving_objects`](moving_objects) | the tracking and its test in the LIBERO simulator |

The first two folders each work on their own, and their READMEs have the full installation. In short:

```bash
cd pi05_jetson
pip install -r requirements.txt
python build.py              # compiles the kernels
python test_kernels.py       # must end with ALL GOOD
python bench.py --made-up    # speed with random weights, works without the model
```

```python
from policy import Policy
p = Policy("model")
actions, ms = p(images, state, "put the bowl on the plate")   # actions: (50, 7)
```

It can also run as a server, with the robot program on another computer (`server.py`, `client.py`).

## Model

The 8-bit weights (4.2 GB) are on Hugging Face: [P-240771/pi05-libero-8bit](https://huggingface.co/P-240771/pi05-libero-8bit). They are made from
[`lerobot/pi05_libero_finetuned_v044`](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) with `shrink.py`. The tokenizer comes from Google's
PaliGemma and needs a Hugging Face account that has accepted its licence.

**Safety:** nothing here checks whether a movement is safe. That has to happen in the program that drives the arm.
