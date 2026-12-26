# pi0.5 on the Jetson Orin Nano Super (8 GB)

One answer (50 movements, 2 cameras, 10 denoising steps) takes about **179 ms**, 3 cameras about 245 ms.

| Measured on the Jetson, 26 Dec 2026 | |
|---|---|
| Answer with the real model, 2 cameras | median 178.5 ms, slowest of 72: 179.3 ms |
| Vision + text / backbone / action expert | 42 / 81 / 55 ms |
| GPU memory for the weights and work space | 2.7 GB |

The laptop version is in `../pi05_laptop`. Both folders work on their own; the Python files are the same, only the kernels differ.

## Install

Needs JetPack 6 (CUDA 12.6) and NVIDIA's PyTorch for it.

```bash
pip install -r requirements.txt
python build.py              # compiles the kernels, about half a minute
python test_kernels.py       # must end with ALL GOOD
python bench.py --made-up    # speed with random weights, works without the model
```

The model (4.2 GB, already in 8-bit) and the tokenizer are not in this repo:

```bash
pip install huggingface_hub
hf download P-240771/pi05-libero-8bit --local-dir model
hf auth login                                                # Google's tokenizer needs an account that has accepted the licence on its page
hf download google/paligemma-3b-pt-224 tokenizer.json --local-dir model/tokenizer
```

The original `lerobot/pi05_libero_finetuned_v044` (7.5 GB) in the folder `model` works as well and gives the same answers bit for bit. `python shrink.py model` makes the small file from it.

```bash
python bench.py              # speed with the real model
```

For full speed: power mode MAXN_SUPER (`sudo nvpmodel -m 2`) and `sudo jetson_clocks`.

**Keep the CPU quiet.** CPU and GPU share one current limit: every busy CPU core makes the GPU brake. That is why the program sleeps while it waits (`gpu.py`). With 6 busy cores an answer takes 254 instead of 180 ms.

Only one copy of the model fits into memory. Stop a running server before starting something else that loads it.

## Use it in your own program

```python
from policy import Policy
p = Policy("model")
actions, ms = p(images, state, "put the bowl on the plate")   # images (N, H, W, 3) uint8, N = 1 to 3 cameras; state (8,) -> actions (50, 7)
p.new_task()                                                  # when a new task or scene begins
```

Or as a server, so that the robot program and the model are separate:

```bash
python server.py                                  # prints READY; listens only on this computer
python client.py PHOTO1.jpg PHOTO2.jpg            # test on the same computer
python client.py --host user@jetson PHOTO1.jpg PHOTO2.jpg     # from another computer, through SSH with a key
```

```python
from client import Client
with Client("user@jetson") as c:                  # Client() for a server on the same computer
    actions, info = c.act(images, state, "put the bowl on the plate", new=True)
```

The units are those of the checkpoint. For `lerobot/pi05_libero_finetuned_v044`: pictures as in LeRobot's LIBERO environment, state = hand position (3), rotation as axis times angle (3), two fingers; actions = movement (3), rotation (3), gripper.

## How it works

- **All weights stay in GPU memory** as 8-bit whole numbers (2.7 GB), nothing is loaded from disk during an answer.
- **Own CUDA kernels** (`kernels/pi05.cu`) do all the big work: 8-bit products on the tensor units, joined with the steps before and after them (activation, scaling, norms), weights loaded in the background.
- **Fewer picture tokens:** plain surfaces (table, wall) keep only a few tokens, objects keep theirs. The first answer to a task looks at everything (`plain_areas.py`; off: `--all-tokens`).
- **All 10 denoising steps** are worked out; two at a time share one load of the weights (off: `--one-by-one`).

| File | What it does |
|---|---|
| `policy.py` | pi0.5 in the robot's own units |
| `pipeline.py` | one whole answer: vision, backbone, action expert |
| `vision.py`, `backbone.py`, `expert.py` | the three parts, on the kernels |
| `kernels/pi05.cu`, `cuda_kernels.py`, `build.py` | the CUDA kernels, their Python side, compiling |
| `model.py`, `prompt.py`, `plain_areas.py`, `weights.py` | small steps in PyTorch, text, picture compression, file reader |
| `shrink.py` | makes the small model file from the original one |
| `equal.pt` | factors that make the 8-bit rounding of this checkpoint more accurate (already inside the small file) |
| `server.py`, `client.py`, `wire.py` | server and client |
| `test_kernels.py`, `bench.py`, `made_up.py` | checks and speed |

## Good to know

- It is an 8-bit version: the answers are close to the original model, not identical to it.
- **Other checkpoints** need the same layout (pi0.5 from LeRobot with mean / standard deviation scaling). Without their own `equal.pt` in the model folder the 8-bit rounding is less accurate, so test them in the simulator first.
- Nothing here moves a robot or checks whether a movement is safe. That has to happen in the program that drives the arm.
