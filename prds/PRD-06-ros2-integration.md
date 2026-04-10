# PRD-06: ROS2 Integration

> Module: BASENJI | Priority: P1
> Depends on: PRD-05
> Status: Not started

## Objective

Publish BASENJI event-derived UAV cues into the ANIMA ROS2 ecosystem.

## Context

Wave-10 modules must bridge into `anima-ros2-bridge` and the Gazebo simulator. BASENJI will contribute event-informed targetness or detector priors rather than stand-alone RGB detections.

## Acceptance Criteria

- [ ] ROS2 node subscribes to staged event or fused sensor messages.
- [ ] Node publishes targetness maps or detection priors.
- [ ] Launch file supports backend selection and model path injection.
- [ ] Simulator bridge path is documented.

## Files To Create Or Evolve

| File | Purpose |
|---|---|
| `src/anima_basenji/ros2_node.py` | runtime node |
| `launch/basenji.launch.py` | ROS2 launch |
| `docs/ros2.md` | topic contract |

## Test Plan

```bash
ros2 launch basenji.launch.py backend:=cpu
```
