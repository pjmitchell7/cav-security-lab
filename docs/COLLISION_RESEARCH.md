# Collision measurements

I use these reports to measure the consequences of simulated control changes. The source is CARLA's collision sensor plus a short history of world snapshots. The report's schema and units are stored with the exported data.

## Capture and grouping

Each available world callback supplies one frame, one simulation timestamp, and actor pose/velocity from that same snapshot. The pre-contact sample is strictly earlier than the first collision frame. The report shows its age and reports gaps rather than implying that the Python client captured every simulator frame. Actor-list refreshes can briefly omit a newly spawned vehicle; missing measurements stay unavailable.

Contacts involving the selected actor within 0.75 seconds form one incident, including a second vehicle or object. Each contact retains its impulse vector, simulation frame/time, other actor, and available context. The report normally observes three simulation seconds after the latest contact, capped at ten seconds from the first contact. Longer continuous contact is flagged; raw contacts continue in the run log.

The report's three-second checkpoint uses the actual available sample and exposes its offset from the requested time. A new speed/steering request, braking command, guidance change or expiry, selection change, return to autopilot, or session close interrupts an unfinished observation. Reports remain available in the session and on disk after recovery.

## Reading the measurements

| Measurement | Meaning |
| --- | --- |
| Pre-contact speed | Last available speed before the contact frame; sample age is reported |
| Relative speed | Magnitude of the difference between the two measured velocity vectors |
| Radial closing speed | Relative velocity projected along the line between actor centers; positive means approaching |
| Peak impulse, N s | Largest reported normal-impulse magnitude in the captured contacts |
| Interval delta-v, m/s | Post-sample velocity vector minus the pre-sample velocity vector |
| Speed change, km/h | Difference in scalar speeds; distinct from vector delta-v |
| Displacement, m | Straight-line difference between sampled actor positions |
| Heading change, degrees | Wrapped difference in yaw between sampled poses |
| Maximum absolute roll | Largest sampled roll magnitude in the observation |

Relative and radial speeds need measurements for both participants. Unknown scenery or missing actors remain unavailable. A sensor's world position is not the exact collision contact point. Roll angle alone does not establish an engine failure, tire failure, rollover diagnosis, or damage severity. The normal telemetry log records available native vehicle failure state separately.

## Control response and causality

- **Coast:** CAVLAB removes involved vehicles from Traffic Manager and submits zero throttle, brake, and steering. Momentum, drag, gravity, road contact, and later impacts continue through vehicle physics. This response changes the inputs and is recorded as an intervention.
- **Freeze:** CAVLAB explicitly requests zero linear/angular velocity and full braking. The resulting stop and delta-v include that artificial intervention.
- **Unchanged:** CAVLAB submits no collision-response controls. Existing controllers and inputs can continue affecting the trajectory.

Response metadata records the client command submission interval and any errors. CARLA applies controls on later simulation ticks, so this is not an exact actuator-application timestamp. Control requests are associated with collision frames where history is available. Callbacks arriving after a selection change are retained as excluded raw records with the reason, rather than assigned to the newly selected car.

Every interval outcome includes external forces, control response, and any later contacts. I do not treat it as isolated crash impulse, injury risk, or structural damage. Comparing runs requires a defined scenario, matched initial conditions, response mode, timing settings, and repeated trials. The current interactive panel does not establish those controls automatically.

## Files

The run folder contains `events.jsonl`, including raw contacts and response submissions. Each incident has three exports in `collisions/`: JSON contains the complete structured report, CSV contains sampled trajectories, and HTML includes a speed chart and readable evidence. In-progress exports are labeled collecting; interrupted observations retain their reason. The graph connects available samples and does not reconstruct unobserved motion.

## CARLA references

- [Collision sensor fields](https://carla.readthedocs.io/en/0.9.15/ref_sensors/#collision-detector)
- [CARLA 0.9.15 collision sensor implementation](https://github.com/carla-simulator/carla/blob/0.9.15/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/CollisionSensor.cpp): converts Unreal's centimeter-based impulse to meter-based units before publishing.
- [Vehicle controls and physics API](https://carla.readthedocs.io/en/0.9.15/python_api/)

## Runtime verification, October 21, 2026

The measurement/export iteration now has analytic measurement, lifecycle, export and session regression checks, plus bounded live CARLA 0.9.15 verification. Live cases cover coast, freeze, unchanged controls and an observation deliberately interrupted by Brake & Hold. A separate collision sensor and a separate world-snapshot capture authenticate reported contacts and trajectory rows. JSON, CSV and HTML exports, automatic versus explicit export, and retention after session close are checked.

The verification uses a temporary local server, Town10HD_Opt, disposable Model 3 actors, a 0.05 s synchronous step and no-rendering mode. Only the verification harness owns ticking. Each final trial preserves the original 23 map actors and removes its vehicles and sensors. The unchanged-control case exercises the ten-second cap; later contacts remain in the raw event log. Missing static-road kinematics remain unavailable rather than being fabricated. These are functional checks of this bounded setup, not matched causal research trials or evidence of injury, structural damage, a network exploit, or general simulator/client reliability.

Evidence and reproduction commands are in `C:\Users\mitch\Documents\Codex\2026-10-20\can-security-central\outputs\carla-validation\VERIFICATION_STATUS.md`. Earlier failed verification-harness attempts are preserved and distinguished from the final passing cases. No production measurement/control implementation was changed to obtain these results.
