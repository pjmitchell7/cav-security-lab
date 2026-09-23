# Research workspace

CAVLAB has three tabs: **CAN experiments**, **Simulation**, and **Evidence**. Opening the desktop app does not connect to CARLA. Offline CAN evaluation and simulated vehicle control remain separate; the footer states that a vehicle-to-CAN adapter is not implemented. The selected actor's control owner and **Brake & hold** stay visible across tabs.

## CAN experiments

1. Enter a study name, research question, and notes.
2. Choose a workflow: **prepare**, **run**, or **summarize**.
3. Fill its paths and settings. For a run, choose `dense`, `sequence`, `id`, `timing`, or `combined`, then seeds, epochs, batch size, learning rate, device, and a fresh output root.
4. Save a recipe, then choose **Generate command** or **Copy command**. Copy regenerates the command from the current form.
5. Paste the command into PowerShell to start the workflow. The panel does not execute preparation or training.
6. Open **Evidence** and refresh after the process finishes.

Commands use the repository's Python 3.12 `.venv` and the existing `cavlab.can_experiment` CLI. The desktop app itself still uses the CARLA Python 3.7 environment. Environment status comes from local metadata; it does not execute Python or check installed dependencies.

**Prepare** accepts a capture manifest and a new, empty output folder. **Run** requires prepared metadata and the declared artifacts, and rejects seed output directories that already exist. **Summarize** needs the variant directory containing `seed-*/metrics.json`; after a run, this is `<output root>/<prepared folder name>/<variant>/`.

Dataset status reads metadata and checks artifact presence. It reports split sizes, declared window counts, families, and preparation provenance without loading large arrays or rehashing captures. Those checks do not establish label quality or dataset validity. See [Data format](DATA_FORMAT.md) and [Capture audit](CAPTURE_AUDIT.md).

## Simulation

Start CARLA and its traffic separately, then click **Connect CARLA**. In **Simulation**, scan vehicles and select one before applying controls. Write a trial question and save a setup to retain the intended controls alongside the research context.

The planned control path is **direct** or **guidance**. Direct control applies throttle, braking, and steering while bypassing Traffic Manager avoidance. Guidance requests use the Observe/Enforce policy. A saved planned path does not execute either one.

The collision response is selected for the next direct target: coast, freeze, or unchanged controls. **Evidence → Collision reports** exposes current incidents and HTML, CSV, and JSON exports. The [collision measurement notes](COLLISION_RESEARCH.md) explain the observation window, frame gaps, response interventions, and limits of interval velocity change.

## Recipes and reproducibility

Each save writes a new UTC-timestamped JSON file under `runs/recipes/`; saving the same study name again preserves earlier versions. A recipe includes its question, notes, settings, source path, available Git revision, uncommitted-source indicator, and relevant dataset metadata or manifest hash.

Loading a recipe fills the form. Missing historical files produce review warnings rather than blocking form reuse; command generation performs the resource checks. Review provenance warnings and output paths before running again. CARLA actor IDs and map names are references: loading does not select the old actor, set live policy or camera follow, or apply a target.

A recipe does not reset the world, respawn traffic, restore random state, or guarantee an identical simulation or training result. A commit hash cannot fully identify uncommitted source changes. A metadata hash identifies the metadata file, not a fresh verification of the source captures or arrays. CARLA session logs record actual commands separately from saved planned settings.

## Evidence

The saved CAN run view reads bounded configuration and metric files and reports artifact presence. It never deserializes model weights or reruns a detector. Runs under `runs/dev/` are development outputs. Model-forward latency excludes parsing, window construction, and deployment overhead.

Interpret false-positive rates with their populations: the aggregate `fpr` covers all nonattack-labeled test windows, including normal frames inside attack captures. For the current Car Hacking preparation, `per_family.normal.fpr` describes the normal test capture. Compare per-family recall, false-alert episodes, and repeated seeds alongside aggregate metrics.

The CARLA archive opens prior session folders. Their logs and exported reports remain available without scanning large event logs into the inventory. **Open recipes** opens the local recipe archive.

## Restarting the desktop app

Close the existing CAVLAB window normally and reopen the desktop shortcut or `Start_CAVLAB.bat` after an update. The interface and Windows app identity are loaded by the new process; an already running Python window keeps its previous code.

To refresh the shortcut from the repository directory:

```powershell
& .\scripts\install_shortcut.ps1
```

The shortcut installer backs up matching shortcuts and updates their logo and app identity. It does not restart the app or Explorer. If a stale pinned entry still shows a generic icon after reopening, unpin that entry and pin the newly opened CAVLAB window.
