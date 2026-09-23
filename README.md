# CAV Security Lab

I use this repository for two related research tracks: a benign-only CAN intrusion detection study and controlled vehicle experiments in CARLA. The CAVLAB desktop workspace brings experiment settings, reusable recipes, and saved evidence into one place. The CAN pipeline implements the model comparisons in my thesis proposal. CAN evaluation is offline; no live CAN adapter or detector-to-CARLA connection is implemented.

The [corrected dense baseline](https://github.com/pjmitchell7/can-bus-ids) remains the historical reference. This is a separate implementation and repository for the expanded study.

## Desktop research workspace

Double-click the existing `CAVLAB Sim Control` desktop shortcut or `Start_CAVLAB.bat`. The workspace opens without connecting to a CARLA server. I can also launch it from PowerShell:

```powershell
cd C:\Users\mitch\Documents\cav-security-lab
& C:\carla\venv37\Scripts\pythonw.exe -m cavlab.carla_gui
```

The three tabs follow the research workflow:

| Tab | Purpose |
| --- | --- |
| **01 CAN experiments** | Write a research question, choose data and model settings, save a recipe, and generate a PowerShell command for preparation, training, or summarization. |
| **02 Simulation** | Save a trial setup, connect to CARLA explicitly, select a vehicle, and apply direct control or timed guidance. |
| **03 Evidence** | Review saved CAN configurations and measurements, inspect current collision reports, and open archived session folders. Development runs remain labeled. |

The CAN page generates commands; training starts when I paste and run one in PowerShell using the separate Python 3.12 `.venv`. Saving a recipe records settings and provenance. Loading one fills the form without starting training, selecting a CARLA actor, or replaying a world. Repeated saves create timestamped files under `runs/recipes/`. See the [workspace guide](docs/RESEARCH_WORKSPACE.md) for the full workflow and reproducibility limits.

For simulation, start CARLA and traffic, click **Connect CARLA**, and open **Simulation**. Scan vehicle IDs, select a target, and follow it with the spectator camera. The pages scroll, and simulation controls reflow into one column in a narrow window. Direct control supports collision experiments; timed guidance uses Traffic Manager.

After updating CAVLAB, close the old panel normally and reopen it to load the new interface and taskbar icon. The shortcut can be refreshed with `scripts/install_shortcut.ps1`; its changes apply to newly launched windows. If an old pinned entry still uses a generic icon, unpin it and pin the newly opened CAVLAB window.

### Direct control and collisions

After selecting a vehicle, I use **DIRECT CONTROL** to enter a target in mph and take over the car. This removes the selected vehicle from Traffic Manager and drives its throttle, brakes, and steering through CARLA's vehicle physics. It ignores traffic lights, speed limits, and cars ahead. The target persists until I replace it, brake, return to autopilot, change the selected vehicle, or close the session. A request for 1 mph replaces a request for 100 mph immediately; the vehicle still needs braking distance to reach the new speed. The panel keeps only the latest pending direct action while a command finishes.

**Follow road** steers toward road waypoints without obstacle avoidance. Turning that option off lets me set steering from -1 (left) through 0 (straight) to +1 (right), then apply it with the speed target. **Brake & hold** stays engaged until I apply another target or return to autopilot. Direct targets accept 0–400 km/h (about 0–249 mph); engine power, grip, turns, and available distance determine the actual speed. The road follower is a simple controller with nominal vehicle geometry, so high-speed cornering can leave the road. A missing waypoint is shown as a road-follow error and steering becomes straight.

The **Collision response** choice applies with the next **Apply Target**. **Coast after impact** is the default: the selected car and contacted vehicles leave autopilot and receive zero throttle, brake, and steering. Their motion continues through CARLA's physics. **Freeze after impact** deliberately zeros linear/angular velocity and holds the brakes for inspection. **Leave controls unchanged** keeps the existing control input after contact. The report records the chosen response and the command submission interval because every imposed response affects measured outcomes. Apply Target or Return to Autopilot ends the response; Brake & Hold ends coasting and brakes the selected vehicle. Other involved vehicles resume autopilot only when their `role_name` was `autopilot`; that attribute is the restoration hint because CARLA has no public autopilot-state getter.

The **Collision reports** panel in **Evidence** retains selectable incidents. **View** opens a scrollable report, **Open HTML** opens the report with its speed chart, and **Export** saves HTML, CSV trajectory data, and JSON under the run's `collisions/` folder. A report shows the participants, sampled pre-contact speeds and sample age, relative speed and radial approach speed where both vehicles were observed, peak impulse in N s, contact count, sampled vector velocity change, displacement, heading change, and roll angle. The raw sensor position is the sensor's location, not a measured point of contact.

All sensor contacts are preserved in the JSONL log. Contacts involving the selected vehicle within 0.75 simulation seconds form one research incident, including secondary objects. Motion capture uses coherent CARLA world snapshots with frame IDs and velocity vectors. The report normally collects three seconds after the latest contact, with a ten-second incident limit; sustained contact at the limit is flagged. A new operator command interrupts an unfinished report and records why. Missing samples and gaps remain visible. Interval velocity change includes the effects of control inputs, friction, and subsequent contacts; it is not an isolated impact measurement or an injury estimate. More details are in [Collision measurement notes](docs/COLLISION_RESEARCH.md).

CARLA handles the impact physics. No synthetic damage, fire, body deformation, or damage-severity model is added. A direct-control collision demonstrates the consequence of an assumed actuator takeover. It does not by itself demonstrate a network exploit or a detector failure.

The direct controls run independently of the guidance policy. I return to autopilot before submitting a guidance experiment. A collision sensor attachment failure is reported in the panel; without that sensor, collision reports and automatic impact responses are unavailable.

For guidance tests, Observe records a violation and still sends the guidance, while Enforce blocks requests outside the study rules. The current guidance speed rule allows up to 45 km/h (about 28 mph); entering 100 mph in the guidance card in Enforce will therefore be blocked. Speed guidance defaults to mph and can be switched to km/h. Traffic, braking, turns, and other Traffic Manager decisions can keep actual speed below that request. The panel also controls lane offset, lane changes, and temporary braking, and shows live telemetry plus policy and collision events. Repeated risk warnings are grouped in the feed; risk events remain in the JSONL run log. I close the command-line console with `quit` before opening the panel so only one session moves the spectator or controls the selected car.

The command field accepts the console's supported commands, such as `attack speed 40 kmh 8`, `attack speed 20 mph 8`, `attack lane left`, `vehicles`, and `status`. For older commands, a speed with no unit is still read as km/h, so `attack speed 40 8` remains valid. It is a CARLA command field, not a general PowerShell or Python terminal.

## CARLA guidance console

This uses the CARLA 0.9.15 server and the Python 3.7 environment already installed on my Windows laptop. Start CARLA and traffic first. Stop any other script that controls the same car or repeatedly moves the spectator, including `follow_and_drive.py`, before running this console.

If the map has only parked cars, I can add moving traffic from a separate PowerShell window:

```powershell
& C:\carla\venv37\Scripts\python.exe C:\carla\WindowsNoEditor\PythonAPI\examples\generate_traffic.py --asynch -n 15 -w 0 --safe -s 42
```

I leave that window running while using the simulator; closing it removes the traffic it spawned.

From PowerShell:

```powershell
cd C:\Users\mitch\Documents\cav-security-lab
& C:\carla\venv37\Scripts\python.exe -m cavlab.carla_console
```

Inside the console:

```text
vehicles
select 123
follow on
mode observe
attack speed 75 kmh 8
attack speed 20 mph 8
status
clear
mode enforce
attack file examples/guidance_lane_offset.json
quit
```

Replace `123` with an actor ID from `vehicles`. `observe` records an alert and sends the guidance. `enforce` records the reason and blocks guidance that violates the study policy. Speed values in the console can use `kmh`, `km/h`, or `mph`; values without a unit keep the original km/h behavior. The available changes are target speed, lane offset, forced lane change, temporary braking, and a route from a JSON file. `help` lists the commands. I can edit or add JSON guidance files without changing the console.

Each session writes `runs/carla-*/events.jsonl`, including requests, policy decisions, sampled movement, and collision events when the collision sensor attaches successfully. The spectator follow view does not create a camera sensor. The proximity and radial closing-time readings are simple indicators, not proof of a crash or a complete safety evaluation.

Guidance durations and telemetry sampling use CARLA simulation time. Wall-clock time can differ substantially when the simulator runs faster or slower than real time.

Direct-control commands in the PowerShell console:

```text
drive 100 mph
drive 1 mph
steer -0.25
brake
autopilot
collisions
report collision-0001
```

`drive` follows the road and coasts after a collision by default; `steer` switches to manual steering. `response coast`, `response freeze`, or `response unchanged` sets the response for the next drive command. Direct commands have no duration or queue of timed speed requests. The desktop panel exposes the road-follow and collision-response options directly. Its command field retains the guidance command subset; use its buttons for direct control and report export.

A separate live collision check uses two disposable cars on an empty straight lane:

```powershell
& C:\carla\venv37\Scripts\python.exe -m unittest discover -s tests
& C:\carla\venv37\Scripts\python.exe -m scripts.direct_collision_smoke --run
```

Without `--run`, the smoke script only inspects a candidate lane. The live trial checks acceleration above 45 km/h, a real rear-end collision sensor event, and sustained braking after impact. It cleans up its own actors and leaves world settings unchanged. It aborts if other traffic approaches the trial corridor. The results are setup checks rather than research measurements.

With traffic already running, a short policy pilot is available:

```powershell
& C:\carla\venv37\Scripts\python.exe -m scripts.pilot --seconds 12
```

It sends normal speed guidance, blocks a 75 km/h request, then applies that request in alert-only mode. It saves both `events.jsonl` and `pilot_summary.json` in the session folder. This sequence demonstrates the interface; changing traffic and signal conditions mean the phases are not matched causal trials.

The current policy flags a speed over 45 km/h, a lane offset over 0.7 m, a forced lane change, a braking interval over 5 seconds, or a path that strays more than 2 m from a mapped driving lane. These are experiment settings in `cavlab/guidance.py`, not universal vehicle safety limits. The current console modifies CARLA Traffic Manager behavior; it does not emulate an authenticated teleoperation service or a network compromise.

## CAN thesis experiments

The separate Python 3.12 environment uses NumPy and PyTorch:

```powershell
cd C:\Users\mitch\Documents\cav-security-lab
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements-can.txt
& .\.venv\Scripts\python.exe -m cavlab.can_experiment prepare --manifest examples/car_hacking_manifest.json --out data/processed/car_hacking
& .\.venv\Scripts\python.exe -m cavlab.can_experiment run --data data/processed/car_hacking --variant combined --seeds 42 43 44
& .\.venv\Scripts\python.exe -m cavlab.can_experiment summarize --runs runs/can/car_hacking/combined
```

The official Car Hacking archive contains four attack CSVs and a benign text log. I imported the archive into `data/raw/car_hacking/` and verified all five resulting files against the corrected baseline's hashes with:

```powershell
python -m scripts.import_hcrl --archive data/raw/car_hacking_official.zip --out data/raw/car_hacking
python -m scripts.audit_hcrl_timing --directory data/raw/car_hacking
```

The [capture-end audit](docs/CAPTURE_AUDIT.md) records the timestamp cutoffs applied to the four attack captures. The seven prepared segments and their metadata are in `data/processed/car_hacking/`. No raw data, model weights, or run outputs are committed. I can run the same experiment commands with `dense`, `sequence`, `id`, `timing`, and `combined` as the variant. Each run saves its configuration, model, test scores, precision-recall curve, and metrics under `runs/can/`.

A one-epoch setup check and a [ten-epoch dense development run](docs/DEVELOPMENT_RUN.md) completed on my laptop CPU. Both are saved under `runs/dev/` and are not research results. Weak DoS and Gear recall in the longer run means I need to investigate those captures and compare the remaining configurations before drawing conclusions.

The data preparation step accepts HCRL CSV, a documented canonical CSV, and classic `candump` logs. Every manifest capture has its own identifier, role, family, and format. Benign captures are split chronologically into 60% training, 20% calibration, and 20% test **before** 64-frame windows with hop 32 are built. Attack captures are reserved for test. The ID vocabulary and feature scaling are fit on benign training frames only. Timing values reset at every split boundary. A window is positive if it contains any labeled attack frame.

For ROAD, the capture manifest must use the dataset's actual files and verified attack intervals or labeled canonical CSVs. I will inspect its metadata and timing audit before reporting ROAD results. `metadata.json` records source hashes, split ranges, and timing-gap summaries. A known capture-end gap can be removed with an explicit `end_time_s` in the manifest; I will record that decision instead of silently trimming data.

The dense network has the baseline's 640→128→64→32→64→128→640 layout. The four GRU configurations use a fixed hidden backbone. The embedding variants reconstruct payload, DLC, and optional timing as continuous values while predicting original CAN IDs with a categorical head. The other variants reconstruct a numeric CAN-ID code with the continuous features. Each model gets its own threshold from the 99th percentile of benign calibration scores. I compare component effects within the GRU family; the dense-to-GRU comparison also changes architecture.

The current embedding runs weight categorical ID loss by 0.2 relative to continuous reconstruction loss. I will keep that value fixed across the two embedding configurations and record any later change as a separate experiment.

The primary output is per-family attack recall at the calibrated benign false-positive rate. The report also records precision, F1, average precision, false-alert episodes per benign test hour, attack-episode detection and delay, parameter count, and batch-one forward-pass latency. The latency excludes parsing, window construction, and vehicle deployment. Three seeds are the default, and `summarize` reports the mean and sample standard deviation.

Attack frames less than one second apart are grouped into one attack episode; that rule is recorded in the evaluation code and should be revisited against each capture's attack annotations. Detection delay is measured at the end of the first flagged window, when its score becomes available.

## Boundaries and next work

The CARLA policy is a first alerting example, not my trained CAN detector. Joining those two systems would require a documented vehicle-to-CAN signal adapter or a separate remote-guidance detector with its own training data. I will not label simulated state changes as real CAN messages. The CARLA run logs and the public CAN datasets also cannot establish an effect on a production CAV.

The immediate next step is to review the Car Hacking attack labels and timing features, run the five configurations with enough training and repeated seeds, and then prepare ROAD independently. The more detailed remote-assistance research plan from Dr. Lu should define the final attack surface and evaluation protocol before I claim research results from the CARLA console.

## References

- My [corrected CAN baseline](https://github.com/pjmitchell7/can-bus-ids)
- [HCRL Car-Hacking Dataset](https://ocslab.hksecurity.net/Datasets/car-hacking-dataset) (Song, Woo, and Kim, *Vehicular Communications*, 2020)
- [CARLA 0.9.15 documentation](https://carla.readthedocs.io/en/0.9.15/)
- [Zoox Scenario Fuzzer, VehicleSec 2025](https://www.usenix.org/conference/vehiclesec25/presentation/hu-demo)
- [ROAD dataset description](https://doi.org/10.1371/journal.pone.0296879)
