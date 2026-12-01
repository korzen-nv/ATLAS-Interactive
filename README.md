# 🚀 ATLAS-Interactive: The Interactive Labeling Tool for Clip-Level Anatomy and Tool Segmentation in Minimally Invasive Surgery

ATLAS-Interactive is an open-source framework for clip-level anatomical segmentation in minimally invasive surgery. It combines keyframe annotation with temporal mask propagation, enabling fast, temporally consistent labeling. The tool was trained on over 100 videos, 500 clips, and 120k surgical video frames including 14 surgical procedures and distinct 42 classes.

### Overview of our dataset

![Figure](figures/example_figure.png)

### Demo of interactive GUI (at 3x original speed)

![Demo](figures/SurgeNetSeg_Labeling_Tool_Demo.gif)


## 🛠️ Installation

Tested on Linux, Windows, and MAC OS.

### Windows installer (upstream, unqualified for this branch)

The upstream [install.bat](install.bat) and [install.ps1](install.ps1) files are retained.
They have **not been qualified for this branch's SAM, CUDA/Triton, or TensorRT dependencies**.
The current project requires Python >=3.10,<3.13. Use an environment that provides the
selected backend and its weights; see [SAM.md](SAM.md) and [OPTIMS.md](OPTIMS.md).

### Manual install (Linux, macOS, or for development)

**Prerequisites:**

-   Python >=3.10, <3.13
-   PyTorch 1.12+ and corresponding torchvision (preferably with CUDA
    GPU support for quick label propagation on Linux and Windows).

**Clone our repository:**

``` bash
git clone https://github.com/rlpddejong/ATLAS-Interactive.git
```

**Install with pip:**

``` bash
cd ATLAS-Interactive
pip install -e .
```


## ⚡ Quick Start: Video labeling tool

**Opening the tool**

Start the interactive labeling tool with:

``` bash
python gui.py --video examples/example.mp4
```

This automatically downloads the model weights from huggingface into the `gui/weights` folder. And next, it extracts frames from an example video from the [Cholec80 dataset](https://camma.unistra.fr/datasets/) located in the `examples` folder. Then the GUI will open and be ready for labeling.

Alternatively, simply run `python gui.py` with no arguments — a dialog will let you pick a video file or an image folder to label.

### SurgSLOT SAM3

Use `--backend surgslot_sam3 --surgslot-repo /path/to/SurgSLOT` for the local
SurgSLOT SAM3 tracker and checkpoint. It supports visual clicks and forward/backward
propagation with semantic long-term tracking. See [SurgSLOT setup and usage](SAM.md#surgslot-sam3).

### Desktop editing and source selection

Start with `uv run gui.py` to choose a source, or keep using `--video`, `--images`,
or an explicit `--workspace`. An image folder containing `images/` is reopened in
place as a prepared workspace. Other sources resolve below `workspace_root`.
Directories and unreadable files are skipped when importing image folders.
`--workspace_init_only` prepares frames and closes its workers without loading models.

Use **Load new source...** to switch videos or image folders. Cancel leaves the
session unchanged. The candidate is prepared and checked before the current session
is released; pending edits and writes are saved first. Switching is disabled while
propagation is running. Each source recreates its selected backend and runtime state,
including reloading weights. Undo, interactions, timeline markers, analysis, model
memory, and locks reset; application settings and cross-video global-memory storage
remain. If backend startup fails, the previous source reopens at its saved frame and
the app reports that inference memory was reset.

Each class row has a **Lock** checkbox, with **Lock all** / **Unlock all** above it.
Locks start unlocked each session and after source changes. They prevent manual
editing only: clicks, brush/eraser, polygons, imports, automatic/text segmentation,
resets, refinement, power adjustments, and undo preserve locked-class pixels and
cannot add pixels of a locked class. Bulk clearing/removal affects unlocked classes.
**Propagation remains free to update locked classes.** Saved mask versions can still
be opened while classes are locked.

Choose **overlay+numbers** for outlined class IDs on connected components of at least
20 pixels. Existing visualization modes and shortcuts remain available. CPU previews
and exports use the same placement as the transparent label layer over the OpenGL
composite. Numbers are computed only when this mode is displayed. **Ctrl+Z** first
removes the last unfinished polygon point, then uses the normal mask/probability undo
stack. See [INSTRUCTIONS.md](INSTRUCTIONS.md) for the shortcut reference.

Desktop annotation actions append UTC timestamps to each workspace's `history.jsonl`.
Existing history files are left untouched. Logging failures are reported without
discarding edits. Startup shows loading status, and unexpected exceptions are recorded
in `logs/gui.log` and displayed in an error dialog.

The surgical palette remains unchanged: ID 0 is unassigned, IDs 1–30 are the existing
classes, and **30 is explicit background**. Reopening a workspace never migrates IDs.

This desktop integration adapts upstream `rlpddejong/ATLAS-Interactive` through
`16f64da113ee1a3cdd5ee215d489eaafb9fbba23` (2026-11-30) to the backend factory and
accelerated renderer. CUTIE/SAM selection and CUDA/Triton/TensorRT paths are retained.

**Using the tool**

See [TIPS](gui/TIPS.md) for some tips on using the tool. These are also shown at the top right inside the labeling tool.

The stored masks will be placed inside the `workspace` folder. After trying the demo, it is also possible to put your frames in this folder directly to label data. If a `masks` folder exists in the workspace, we will use that to initialize the mask. That way, you can continue annotation from an interrupted run as long as the same workspace is used.

**Modifying configurations and classes**

There are additional configurations that you can modify in [gui_config](gui/cutie/config/gui_config.yaml).

The classes can be modified inside [palette.py](gui/cutie/utils/palette.py). Here you choose the number of classes, the name, and its color. *Be aware that more classes result in slower temporal mask propagation!*


## 📦 Pretrained Models

The pretrained model weights should be downloaded automatically upon first run. In case this does not work, they can be downloaded here:
-   **cutie-surgenetseg-50k.pth**\
    https://huggingface.co/TimJaspersTue/SurgeNetSeg/resolve/main/cutie-surgenetseg-50k.pth?download=true
-   **ritm-surgenetseg-50k.pth**\
    https://huggingface.co/TimJaspersTue/SurgeNetSeg/resolve/main/ritm-surgenetseg-50k.pth?download=true

Place the downloaded `.pth` files in a `gui/weights/` directory.

## 🔮 Upcoming Features
``` bash
- [X] Add .pth models for semantic segmentation
- [] Add .pth models for instance segmentation
```

## 📚 Citation

If you use ATLAS-120k in your research, please cite:

```bibtex
@misc{dejong2026atlas,
      title={Surgical Anatomy Recognition with Context Learning using Foundation Representations},
      author={Ronald L. P. D. de Jong and Tim J. M. Jaspers and Raf A. H. Vervoort and Aron F. H. A. Bakker and Yiping Li and Jip L. Tolenaar and Jelle P. Ruurda and Willem M. Brinkman and Josien P. W. Pluim and Marcel Breeuwer and Daan de Geus and Fons van der Sommen},
      year={2026},
      eprint={2606.22124},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2606.22124},
}
```

## ⚖️ License
- Code: MIT — see LICENSE (permissive; commercial use permitted).
- Pretrained model weights: CC-BY-NC-SA — non-commercial share-alike. The weights and any derivative models that include these weights are NOT cleared for commercial use. See LICENSE_MODELS for details and the precise license text.

## 🙏 Acknowledgments

The GUI tools used in this project are adapted from the excellent
    work in [Cutie](https://github.com/hkchengrex/Cutie) and
    [RITM](https://github.com/SamsungLabs/ritm_interactive_segmentation).
    We would like to express our appreciation for their open-source
    contributions, which form the foundation for the interactive
    segmentation components of this project. Portions of our code are
    derived from or inspired by these repositories and are used in
    accordance with their respective licenses. For detailed instructions
    and additional capabilities, please refer to their original
    repositories.
