# Following moving objects

pi0.5 plans from one picture. While it thinks and the arm carries the plan out, an object on a belt moves on, and the hand arrives where the object *was*.
Here a small network finds the object in the picture of the fixed camera in every step (50 ms), and the hand gets the same extra movement as the object.
The model itself is not changed and needs no new training.

## Results

LIBERO simulator, "put the bowl on the plate", with the bowl on a belt that never comes back. Bowl on the plate at the end, out of 8 attempts per box:

| | 3 cm/s | 5 cm/s | 7 cm/s |
|---|---|---|---|
| **Tracking with the camera**, answers after 200 ms | 8 | 7 | **8** |
| No tracking, answers after 200 ms | 8 | 5 | 2 |
| No tracking, answers after 100 ms (imitated) | 8 | 7 | 3 |
| Tracking with the true place from the simulator | 5 | 8 | 8 |

At 7 cm/s tracking helps a lot, and it helps more than a model that answers twice as fast. At 3 cm/s it is not needed. With 8 attempts per box, small
differences mean nothing. Every attempt is in [`results.csv`](results.csv).

"On the plate" also counts bowls that were grabbed after the belt had ended. Grabbed while still moving at 7 cm/s: 5 of 8 with the camera, 2 of 8 without tracking.

## Use

Needs [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (Linux or WSL) and a running `server.py` from [`pi05_jetson`](../pi05_jetson) or
[`pi05_laptop`](../pi05_laptop).

```bash
python simulate.py --speed 7                               # server on this computer
python simulate.py --speed 7 --host user@jetson            # server on a Jetson, through SSH with a key
python simulate.py --speed 7 --no-track                    # to compare
```

In your own robot program:

```python
track = Track()
track.see((x, y), sureness)                 # every step: place of the object in m
track.new_plan(asked)                       # a plan has arrived: the step whose picture it was made from
action = track.shift(action, step, hand)    # before every action is sent
```

| File | What it does |
|---|---|
| `track.py` | shifts the plan along with the object; needs only NumPy |
| `finder.py`, `finder.pt`, `camera.py` | finds four objects of the scene in the picture and works out their place on the table (1.3 million weights) |
| `belt.py`, `scene.py`, `simulate.py` | the belt, the simulator, the test |
| `make_pictures.py` | training pictures for the finder |

## How it works

1. **Find.** The finder gives the place of the object and how sure it is. Middle error on test pictures of a still scene: below 1 mm.
2. **Look ahead.** A straight line through the last six places bridges the delay of the measurement.
3. **Covered object.** When the hand hides the object, its last speed is used for up to 10 steps.
4. **Shift.** The hand gets the way the object has moved since the picture of the plan, at most 1.2 cm per step, once it is within 16 cm. This ends when the
   fingers have closed.

## Limits

- Tested only in the simulator, with one object, straight belts and up to 7 cm/s.
- The finder knows only this scene: these four objects, standing on the table, and this camera. Another scene needs its own pictures, and a real camera has to be calibrated.
- On the Jetson the finder takes 7 ms alone; beside pi0.5 an answer takes 192 instead of 178 ms.
