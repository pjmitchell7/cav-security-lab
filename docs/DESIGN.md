# Research interface decision

I will use a PowerShell-hosted command interface for the first experiments. It keeps each guidance submission explicit and easy to repeat while I settle the attack vocabulary and detector outputs. JSON guidance files cover scenarios that are awkward to type. The console records what I requested, what the policy decided, and what CARLA reported afterward.

A separate graphical window would help when I need to compare many runs, replay timelines, or show findings to someone who does not use the terminal. Building it before the experiment schema is stable would lock the interface around the wrong concepts. A run viewer is the next interface feature I would add: choose a run, see guidance and alerts on one timeline, and inspect the vehicle's speed, lane position, and proximity without reading JSON lines.

The current console has three distinct roles:

1. A guidance message represents the proposed remote-assistance instruction.
2. A policy checks that message and either alerts or blocks it.
3. A telemetry recorder observes the simulated vehicle and nearby traffic.

The CAN study is a separate detector and dataset. It should inform the research questions about temporal context, message identity, and timing, but it cannot directly judge a CARLA guidance message without a defensible representation bridge. The detailed remote-assistance plan will determine whether that bridge is useful or whether guidance requires its own anomaly model.
