# Direct control setup check

Date: September 22, 2026. Local CARLA 0.9.15, Town10HD_Opt, Python 3.7.

The trial used two disposable Tesla Model 3 actors on a straight lane, with a parked target 60 m ahead. Direct control requested 100 mph (160.9344 km/h), followed the lane, and enabled the after-impact pause. The world stayed asynchronous with a 0.05-second fixed simulation step; the test did not reload the map, change settings, or take over ticking.

The final live run recorded:

| Check | Result |
| --- | --- |
| Maximum logged speed | 93.996 km/h (58.4 mph) |
| Actual sensor collision | Rear actor 82 hit target actor 81 at frame 1303037 |
| Sensor | Actor 83, attached to the rear car |
| Collision impulse magnitude | 58,784.33 |
| After-impact control | All 15 checked frames: throttle 0, brake 1 |
| Cleanup errors | None |
| Wall duration | 3.484 seconds |

Local evidence is in `runs/carla-20260922-211110-880308/events.jsonl` and its `direct_collision_smoke_summary.json`. An earlier live run also recorded a real target collision and sustained impact braking; a follow-up confirmed its test actors were removed and all 13 original vehicles remained.

This confirms that direct control can exceed the guidance policy's 45 km/h limit and reach an actual rear-end contact without Traffic Manager braking for the target. It does not establish that this car reaches 100 mph in 60 m. Acceleration remains governed by vehicle physics. The deliberate after-impact pause removes subsequent motion, so an unpaused trial is needed to study the collision response over time.

Fake-actor regression checks cover replacing a speed target, persistent braking, policy separation, manual steering, delayed collision callbacks, contact deduplication, target switching, and cleanup after an RPC failure. These setup checks are separate from evaluating a trained intrusion detector or a remote-assistance exploit.
