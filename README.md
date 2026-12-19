# Indoor RF + crowd digital twin

Why does Wi-Fi die in one room and LoRa reach the whole house? This is a
small, physics-first simulator of a house floorplan that answers that
visually: RF coverage heatmaps for Wi-Fi and LoRa, a crowd of agents walking
wall-respecting routes, and an optimizer that decides where routers should
go. Every formula is commented with *why* it is used, because I built this
to understand the propagation model, not just to draw a heatmap.

There are two implementations of the same model: a self-contained browser
version (`indoor_rf_twin.html`) and a Python port split into science
(`indoor_rf_digital_twin.py`) and viewer (`run_simulator.py`).

## The model

```mermaid
flowchart LR
    A[Floorplan grid<br/>1 m cells, walls] --> B[Friis free-space<br/>path loss]
    B --> C[Multi-wall attenuation<br/>+ corner / NLOS penalties]
    C --> D[RSSI grid, dBm]
    D --> E[Coverage stats<br/>covered / dead zones]
    D --> F[Greedy max-coverage<br/>router placement]
    A --> G[A* agent paths]
    G --> H[Gaussian KDE<br/>crowd density]
```

- **Propagation:** free-space path loss from the Friis equation
  (`32.44 + 20·log10(distance_km) + 20·log10(freq_MHz)`), minus a fixed
  attenuation for every wall the straight-line path crosses, plus
  non-line-of-sight and corner penalties. RSSI = transmit power − losses.
- **Radios:** LoRa 868/915 MHz vs Wi-Fi 2.4/5 GHz, switchable live. The
  lower-frequency bands penetrating walls better is the physics showing
  through, not a styling choice.
- **Crowd:** agents move between rooms with A* search so paths respect
  walls; density is a Gaussian kernel-density field over agent positions.
- **Placement:** greedy approximation for the maximum-coverage problem —
  repeatedly put the next router where it covers the most uncovered cells.

## What you can do with it

- Click the floorplan to drop a router, right-click to remove the nearest.
- Watch RSSI and crowd-density heatmaps and live coverage/dead-zone
  statistics update as you change radio, coverage threshold, crowd size,
  or router count; run the auto-optimizer and compare against your guess.
- Import `indoor_rf_digital_twin.py` functions directly (floorplan,
  `rssi_at_point`, `compute_rf_grid`, `greedy_router_placement`,
  `astar_path`, `compute_density_grid`) for batch experiments or notebooks;
  the science module has no UI code.

## Results and limitations

No validation against measured RSSI is in the repo, so treat outputs as
model behaviour, not site-survey predictions.

- Fixed per-wall attenuation and corner penalties are textbook-style
  constants, not calibrated per material; no reflection, diffraction,
  multipath fading, antenna patterns, or body shadowing from the crowd.
- 2D, single floor, 1 m grid; transmit power and noise floor are global
  constants in the module.
- The greedy placement is an approximation (that is the point — exact
  max-coverage is NP-hard), and it optimises covered area only, not
  capacity, interference between routers, or backhaul.

## Run it

Browser version: open `indoor_rf_twin.html` directly.

Python version:

```bash
git clone https://github.com/himeshsoni704/indoor_rf_simulator.git
cd indoor_rf_simulator
pip install numpy matplotlib
python3 run_simulator.py
```

(`scipy` is not required by the current code; the KDE and A* are
hand-rolled, which is deliberate.)

## Repository structure

```text
indoor_rf_digital_twin.py   physics, pathfinding, density, optimizer (no UI)
run_simulator.py            Matplotlib viewer: sliders, buttons, heatmaps
indoor_rf_twin.html         self-contained browser version of the same model
```
