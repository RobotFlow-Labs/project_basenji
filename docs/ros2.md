# BASENJI ROS2 Integration

## Topics

### Published

| Topic | Type | Rate | Description |
|-------|------|------|-------------|
| `/basenji/targetness` | `std_msgs/Float32MultiArray` | 10 Hz | Flattened targetness heatmap from event segmentation |
| `/basenji/status` | `std_msgs/String` | On change | JSON status: backend, version, state |

### Subscribed (planned)

| Topic | Type | Description |
|-------|------|-------------|
| `/events/raw` | `sensor_msgs/PointCloud2` | Raw event stream from event camera (DVS/DAVIS) |
| `/camera/image_raw` | `sensor_msgs/Image` | RGB frame for fusion (optional) |

## Launch

```bash
# CPU backend
ros2 launch anima_basenji basenji.launch.py backend:=cpu

# CUDA backend
ros2 launch anima_basenji basenji.launch.py backend:=cuda

# Custom config and rate
ros2 launch anima_basenji basenji.launch.py \
    backend:=cuda \
    config:=configs/paper.toml \
    rate_hz:=30.0
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `backend` | `auto` | Compute backend selection |
| `config` | `configs/default.toml` | TOML config path |
| `rate_hz` | `10.0` | Processing/publish rate |

## Simulator Bridge

BASENJI integrates with the ANIMA Gazebo simulator via:
1. Event camera plugin generates synthetic DVS events
2. Events published on `/events/raw` topic
3. BASENJI subscribes, voxelizes, runs inference
4. Targetness map published for downstream fusion with YOLO26

## Architecture

```
[Event Camera] --> /events/raw --> [BasenjiNode] --> /basenji/targetness --> [YOLO26 Fusion]
                                        |
                                        +--> /basenji/status --> [Dashboard]
```
