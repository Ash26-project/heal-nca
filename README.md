# Self-Healing Pixel Grower (heal-nca)

> **Self-Healing Pixel Grower is open source under the [MIT License](LICENSE).** You are free to use, modify, and share it.

Self-Healing Pixel Grower is a tiny **Neural Cellular Automaton (NCA)**, inspired by Mordvintsev et al., *Growing Neural Cellular Automata* (Distill, 2020). Every cell of a small grid holds a 16-number state (its visible RGBA colour plus 12 hidden "signalling" channels) and repeatedly applies the **same tiny learned rule** while only looking at its 3x3 neighbourhood. Starting from a **single seed cell** in the centre of a 20x20 grid (a 16x16 sprite plus a 2-pixel transparent border), the cells grow into a pixel-art sprite (`heart`, `leaf`, `smile` or `star`). Because training uses a **sample pool** and **random damage**, the grown pattern is also self-repairing: erase half of the sprite mid-run and the surviving cells talk to their neighbours and **regrow the missing part**. Everything runs on CPU, needs no downloads, shows coloured previews in the terminal, and saves PPM images with no dependencies beyond PyTorch and NumPy (PNG copies too if Pillow is installed).

## Examples

Real outputs from running `heal-nca-train` (left to right: **Target** | **Grown from 1 seed cell** | **Right half erased** | **Self-healed**):

| Sprite | Target → Grown → Damaged → Healed |
| :---: | :---: |
| **Heart** | <img src="assets/examples/heart_strip.png" alt="Heart target, grown, damaged, and healed strip" width="520" /> |
| **Star** | <img src="assets/examples/star_strip.png" alt="Star target, grown, damaged, and healed strip" width="520" /> |

## Quickstart (Steps to Run)

Requires Python 3.10 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/Ash26-project/heal-nca.git
cd heal-nca

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows (PowerShell / CMD)

# 3. Install with PNG output support (or `pip install -e .` for PPM only)
pip install -e ".[png]"

# 4. Train on the heart sprite (also runs the grow / damage / heal demo at the end)
heal-nca-train --sprite heart

# 5. Re-run the self-healing demo from the saved checkpoint with any damage type
heal-nca-heal --checkpoint outputs/heart/heart_model.pt --damage right
```

Other sprites and damage types:

```bash
heal-nca-train --sprite star --steps 1000
heal-nca-heal --checkpoint outputs/star/star_model.pt --damage circle
heal-nca-heal --checkpoint outputs/heart/heart_model.pt --damage left
```

**CPU / GPU:** `--device auto` (the default) uses a CUDA GPU if PyTorch finds one and the **CPU** otherwise. Force the CPU with `--device cpu`, and optionally limit threads with `--threads 4`. The defaults (`--steps 1000`, batch size 8, 20x20 grid) are chosen to be small enough for a normal laptop CPU.

Useful `heal-nca-train` flags: `--sprite {heart,leaf,smile,star}`, `--steps`, `--batch-size`, `--pool-size`, `--lr`, `--channels`, `--hidden`, `--laplacian`, `--fire-rate`, `--grow-steps`, `--heal-steps`, `--damage`, `--seed`, `--preview-every`, `--upscale`, `--color {auto,always,never}`, `--output-dir`, `--no-demo`.

Useful `heal-nca-heal` flags: `--checkpoint` (required), `--damage {right,left,top,bottom,circle}`, `--sprite`, `--grow-steps`, `--heal-steps`, `--upscale`, `--seed`, `--device`, `--color`, `--output-dir`.

### Where outputs are saved

All files go to `outputs/<sprite>/` inside the repository folder. Images are saved as `.ppm`, plus `.png` when Pillow is installed, enlarged 4x with nearest-neighbour scaling (the 20x20 grid becomes 80x80):

| File | What it is |
| --- | --- |
| `<sprite>_target.ppm` / `.png` | The target sprite the NCA learns to grow |
| `<sprite>_grown.ppm` / `.png` | The sprite grown from a single seed cell (48 NCA steps by default) |
| `<sprite>_damaged.ppm` / `.png` | The grown sprite right after part of it is erased |
| `<sprite>_healed.ppm` / `.png` | The result after regeneration steps (64 by default) |
| `<sprite>_strip.ppm` / `.png` | One side-by-side image: `Target \| Grown \| Damaged \| Healed` |
| `<sprite>_model.pt` | Trained weights plus model and training configs |
| `<sprite>_history.json` | Loss / PSNR log recorded during training |

## Architecture

Default configuration: `channels=16`, `hidden_features=96`, perception with identity + Sobel-X + Sobel-Y (48 features), `fire_rate=0.5`, `alive_threshold=0.1`.

```mermaid
flowchart LR
    A["State (16 ch)<br/>RGBA + 12 hidden"] --> B["Sobel + Identity Perception<br/>fixed 3x3 depthwise filters<br/>16 -> 48 features"]
    B --> C["1x1 Conv + ReLU + 1x1 Conv<br/>48 -> 96 -> 16 update delta"]
    C --> D["Stochastic Fire + Alive Mask<br/>fire_rate 0.5, alpha max-pool > 0.1"]
    A --> D
    D --> E["Next State (16 ch)"]
    E -. repeat .-> A
```

- **Perception** filters are fixed (not learned) and applied depthwise to every channel, so each cell sees its own state and local horizontal/vertical gradients. `--laplacian` adds a fourth filter (64 features).
- **Update rule**: two 1x1 convolutions shared by all cells. The last convolution is **zero-initialised**, so an untrained NCA leaves the grid unchanged and training starts from a stable no-op.
- **Stochastic updates**: each step, every cell applies its update only with probability `fire_rate`, which makes the cells act asynchronously, like real cells.
- **Alive masking**: a cell is alive if any cell in its 3x3 neighbourhood has alpha > 0.1. Cells that are not alive before *and* after a step are cleared, so empty space stays empty.

### Model size

Only the update rule is trainable. With biases included, the parameter count is

`(perception_features * hidden + hidden) + (hidden * channels + channels)`

With the defaults (`perception_features = 3 * 16 = 48`, `hidden = 96`, `channels = 16`):

`(48 * 96 + 96) + (96 * 16 + 16) = 4,704 + 1,552 =` **6,256 trainable parameters**.

With `--laplacian` (`perception_features = 64`): `(64 * 96 + 96) + (96 * 16 + 16) = 6,240 + 1,552 = 7,792`.

## Training

- **Sample pool** (`pool_size=128`, `batch_size=8`): batches are drawn from a pool of grid states and the results are written back, so the NCA practises continuing from states it produced earlier and learns to stay stable for many steps instead of drifting or exploding.
- **Fresh seed**: the worst sample in each batch is replaced by a fresh single-cell seed, so the pool always contains growing patterns.
- **Damage augmentation**: 2-3 of the remaining samples in each batch have a random half (`right`, `left`, `top`, `bottom`) or a random disc erased, which explicitly teaches regeneration.
- **Rollout**: each batch is run for a random 64-96 NCA steps.
- **Loss**: mean squared error on the 4 visible RGBA channels against the target sprite (stored with premultiplied alpha).
- **Optimiser**: Adam (`lr=2e-3`) with **per-parameter gradient normalisation** (`g / (||g|| + 1e-8)`, the standard NCA stability trick) and a cosine learning-rate schedule decaying to 10% of the initial rate.

## Using it from Python

```python
from heal_nca import make_seed
from heal_nca.sprites import apply_damage
from heal_nca.train import load_checkpoint

model, model_cfg, train_cfg = load_checkpoint("outputs/heart/heart_model.pt")

seed = make_seed(1, model_cfg.channels)          # one living cell in the centre
grown = model.rollout(seed, 48)                  # grow the sprite
damaged = apply_damage(grown, "right")           # erase the right half
healed = model.rollout(damaged, 64)              # watch it regenerate
```

## Why this is interesting

- **Emergent morphogenesis**: no cell knows the whole picture. The sprite appears only because thousands of identical local decisions add up, much like cells in a growing organism.
- **Self-healing without a plan**: the same local rule that grows the sprite also repairs it. There is no separate "repair mode"; regeneration emerges from the training setup.
- **Tiny and inspectable**: about 6K parameters, a fixed perception stage and a two-layer rule make it easy to read every line and experiment with channels, fire rate or damage types.
- **Robustness through training diversity**: the sample pool and damage augmentation are simple ideas that turn a fragile pattern-grower into a persistent, self-repairing one.

## License

[MIT](LICENSE) © 2026 Ash26-project
