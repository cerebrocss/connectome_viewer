# Neurite

A standalone macOS desktop app for viewing SWC neuron morphologies together with brain-region meshes.

Neurite is built for a simple biological question: **where does each part of a reconstructed neuron lie in the brain?** You can inspect several neurons in one 3D scene, compare their dendrites and axons, show anatomical regions, and color axon segments by atlas region. All data stays on your computer.

<p align="center">
  <img src="assets/splash.png" alt="Neurite splash screen" width="860">
</p>

## Main features

- Load one or many `.swc` files, or recursively load every SWC file in a folder.
- Drag SWC files or folders directly into the window.
- Show, hide, and recolor each neuron independently.
- Inspect the selected neuron's dendrites in a separate close-up view.
- Search brain regions by acronym or Allen atlas structure ID.
- Display several brain-region OBJ meshes with independent colors and visibility.
- Color axon segments by atlas region, including parent regions and their children.
- Add a 10–50 µm boundary tolerance for axons that lie close to an atlas boundary.

## Interface at a glance

<p align="center">
  <img src="docs/images/neurite-overview.png" alt="Neurite showing three SWC neurons, the whole-brain outline, an ENT region mesh, and the selected neuron's dendrites" width="100%">
</p>

The window has three working areas:

1. **Neurons, left:** load neurons and control each neuron's visibility and color.
2. **3D views, center:** inspect the whole neuron in the brain and the selected neuron's dendrites below it.
3. **Brain Regions, right:** show anatomical meshes or define atlas-based axon colors.

The screenshots use local example SWC and atlas files. Large biological datasets are not included in this repository.

## Quick start from source

### 1. Get the code

```bash
git clone https://github.com/cerebrocss/connectome_viewer.git
cd connectome_viewer
```

### 2. Create an isolated Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy matplotlib PyQt5 pynrrd vispy
```

### 3. Start Neurite

```bash
python connectome_viewer.py
```

You can immediately load and view SWC files. Brain outlines, region meshes, and atlas-based axon colors require the optional local atlas data described below.

## Your first neuron view

1. Click **Add SWC Files** to choose individual neurons, or **Add Folder** to find every `.swc` file inside a folder and its subfolders. You can also drag files or folders into the window.
2. Wait until the message at the lower left reports how many neurons are in the scene.
3. Use the checkbox beside a neuron to show or hide it.
4. Select a neuron and click **Change Selected Color** to give it a different color.
5. Select a row to show that neuron's dendrites in the lower center panel.
6. Use **Anterior**, **Posterior**, **Left**, **Right**, **Dorsal**, or **Ventral** for a standard anatomical view. **Reset View** fits the scene again.

## Optional atlas data

Atlas data is not required for basic SWC viewing. It is required when you want the whole-brain outline, named region meshes, or region-based axon colors.

Choose a folder with **Choose Data Folder**, or set it before starting the app:

```bash
export CONNECTOME_DATA_ROOT=/path/to/data/local
python connectome_viewer.py
```

The folder should look like this:

```text
data/local/
├── allobj/
│   ├── 997.obj                 # whole-brain outline
│   └── <region_id>.obj         # one mesh per available region
├── misc/
│   ├── 1.json                  # Allen region hierarchy
│   └── annotation_10.nrrd      # 10 µm annotation volume
└── swcdata/                    # optional convenience folder
    └── example.swc
```

| Item | What it enables | Required? |
| --- | --- | --- |
| `allobj/997.obj` | Whole-brain outline and fixed anatomical camera center | For the brain outline |
| `allobj/<region_id>.obj` | Searchable 3D region surfaces | For Region Mesh |
| `misc/1.json` | Region names, IDs, parents, and children | For region search and rule scope |
| `misc/annotation_10.nrrd` | Assigns each SWC point to an atlas region | For Axon Colors |
| `swcdata/` | Convenient default location in file dialogs | No |

Compatible fallback names already recognized by the app include `misc/info_css/1.json`, `misc/annot.txt`, `annotation_10_2017.nrrd`, and cached `.pkl` annotation volumes.

> **Coordinate requirement:** the SWC coordinates and the annotation volume must describe the same anatomical space and orientation. Neurite interprets the annotation as 10 µm voxels. A file can open normally but receive incorrect region labels if the coordinate spaces do not match.

The chosen data folder is remembered for later launches.

## Showing a brain region

1. Open the **Region Mesh** tab.
2. Search by region acronym or numeric structure ID, for example `HPF`, `ENT`, `CA1`, or `909`.
3. Select a result and click **Show Region**. Double-clicking the result does the same thing.
4. Use the lower table to show or hide the region.
5. Use **Change Region Color** or **Remove Region** to adjust the scene.

Several regions can be displayed at once. Their transparent surfaces let you see how neuronal branches pass through or around each anatomical area.

## Coloring axons by atlas region

<p align="center">
  <img src="docs/images/neurite-axon-colors.png" alt="Neurite Axon Colors tab showing an ENT rule and the matching axon segments in red" width="100%">
</p>

1. Load the atlas data and then load the SWC files. The lower-left message should say `Atlas mapped` for the loaded neurons.
2. Open the **Axon Colors** tab.
3. Search for a region and choose the biological scope:
   - **This + all children:** the selected region and every smaller region inside it. This is usually the useful choice for a broad parent region such as TH or HPF.
   - **Only this region:** only points carrying that exact atlas ID.
   - **This + direct children:** the selected region plus its first level of subdivisions.
4. Click **Add Rule**. Matching axon segments change color immediately.
5. Add more rules as needed. A finer anatomical region takes priority over a broader one where they overlap.

The **Hits** column counts matching axon line segments. It is a visual check that the rule found part of the axon; it is **not** a count of boutons, terminals, or biological synapses.

### Boundary tolerance

Atlas boundaries are drawn on voxels, while a reconstructed axon is a thin path. A branch can therefore pass very close to a labeled region without landing inside one of its voxels.

Choose a tolerance from 10 to 50 µm to include axon points near the selected region. This does not move the neuron or alter the SWC file. It only broadens the local atlas lookup, and the result is cached for the current session.

## Troubleshooting

### The neuron opens, but there is no brain outline

Basic SWC viewing is working, but Neurite cannot find `allobj/997.obj`. Choose the folder that directly contains `allobj/` and `misc/`, not either subfolder by itself.

### Region search is empty

Check that the chosen data folder contains a readable ontology such as `misc/1.json`. Only regions with a matching OBJ file appear in the **Region Mesh** search. The **Axon Colors** search can include ontology regions without an OBJ mesh.

### The status says `Atlas mapped: 0`

Neurite did not find or read an annotation volume when those neurons were loaded. Check `misc/annotation_10.nrrd`, choose the correct data folder, and then reload the SWC files. Changing the data folder does not retroactively remap neurons already in the scene.

### An axon-color rule has zero hits

Check these in order:

1. The neuron was loaded with atlas mapping.
2. The SWC and annotation volume use the same coordinate space and orientation.
3. The selected region scope includes the intended child regions.
4. A small boundary tolerance is appropriate for near-boundary branches.

### A large folder takes a long time to open

**Add Folder** searches all subfolders and loads every `.swc` file it finds. Start with a smaller folder or a few individual files when checking a new dataset.

## Build a macOS app and DMG

With the virtual environment active:

```bash
bash build_macos.sh
```

The script installs PyInstaller and tries to create:

```text
dist/Neurite.app
dist/Neurite.dmg
```

The local build is suitable for testing on your own Mac. Public distribution to other Macs still requires Apple Developer ID signing and notarization.

## Repository layout

- `connectome_viewer.py`: main PyQt application and interface.
- `src/neuronvis/`: SWC loading, atlas hierarchy, and 3D rendering code.
- `assets/`: app icon, splash image, and packaging assets.
- `docs/images/`: real application screenshots used by this guide.
- `build_macos.sh`: PyInstaller-based macOS packaging script.

## Current limitations

- Large atlas and mesh files must be supplied locally.
- The packaged app is currently macOS-focused.
- Atlas-based colors describe where axon segments lie; they do not identify synapses or prove functional connectivity.

## License

Neurite is released under the [MIT License](LICENSE).
