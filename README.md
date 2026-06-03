# Neurite

A standalone neuron visualization app for browsing SWC neurons and brain-region meshes on macOS.

<p align="center">
  <img src="assets/splash.png" alt="Neurite splash" width="860">
</p>

## What It Does

Neurite is a desktop viewer focused on practical neuron inspection:

- Load one or many `.swc` files in the same 3D scene.
- Drag in folders and recursively discover `.swc` files.
- Toggle each neuron on or off independently.
- Change each neuron's display color by hand.
- Search brain regions by acronym or numeric ID.
- Load multiple brain-region OBJ meshes together.
- Adjust mesh visibility, color, and transparency interactively.

The current public version focuses on local viewing and manual inspection. Projection-terminal coloring is not wired into the GUI yet.

## Quick Start

Install the runtime dependencies:

```bash
python -m pip install numpy matplotlib PyQt5 pynrrd vispy
```

Run the app from this repository root:

```bash
python connectome_viewer.py
```

## Data Layout

Neurite expects a local data directory shaped like this:

```text
data/local/
  allobj/
  misc/
  swcdata/
```

Typical files used by the app:

- Brain meshes: `data/local/allobj`
- Ontology: `data/local/misc/1.json`
- Default SWC folder: `data/local/swcdata`

Large atlas and mesh data are intentionally not bundled into this repository. You can point the app to your local dataset in either of these ways:

- Choose the data folder inside the app
- Set `CONNECTOME_DATA_ROOT=/path/to/data/local`

## macOS Packaging

Build the app bundle and DMG with:

```bash
bash build_macos.sh
```

This script tries to generate:

- `dist/Neurite.app`
- `dist/Neurite.dmg`

For wider distribution on other Macs, Developer ID signing and notarization are still needed.

## Repository Layout

- `connectome_viewer.py`: main PyQt application entrypoint
- `src/neuronvis/`: local rendering and neuron-loading code used by the app
- `assets/`: icon, splash, and packaging assets
- `build_macos.sh`: PyInstaller-based macOS packaging script

## Roadmap

- Add projection-terminal coloring in the GUI
- Keep the standalone app path clean and easy to run
- Improve app packaging for distribution outside the development machine

## License

This project is released under the [MIT License](LICENSE).
