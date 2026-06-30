# QGroundControl 视频流回传与AI检测融合显示 Demo

## 功能说明

本Demo实现了基于QGroundControl地面站的视频流回传与AI检测结果融合显示，包含以下功能：

1. **视频流接入**：支持RTSP/RTMP协议接入无人机摄像头视频流
2. **实时AI检测**：对视频帧进行实时目标检测（落水人员/船只/浮标）
3. **MAVLink回传**：检测结果通过MAVLink自定义消息回传至QGroundControl
4. **告警推送**：检测到落水人员时自动发送STATUSTEXT告警
5. **视频叠加显示**：检测框+OSD信息叠加到视频帧上
6. **RTMP推流**：叠加结果后的视频可推送到RTMP服务器供QGC拉流显示

## 快速开始

### 1. 安装依赖

```bash
pip install pymavlink opencv-python torch numpy
```

### 2. 启动QGroundControl

下载并启动QGroundControl地面站软件，确保MAVLink UDP端口为14550。

### 3. 运行Demo

```bash
# 使用本地视频 + 本地显示
python qgc_demo.py --video test_video.mp4 --weights best.pt --show

# 使用RTSP视频流 + MAVLink回传
python qgc_demo.py --video rtsp://YOUR_STREAM_URL --weights best.pt --mavlink udp:127.0.0.1:14550 --show

# 使用RTMP推流到QGC
python qgc_demo.py --video rtsp://YOUR_STREAM_URL --weights best.pt --rtmp-url rtmp://YOUR_RTMP_SERVER/live/stream

# 仅本地显示（无MAVLink）
python qgc_demo.py --video test_video.mp4 --weights best.pt --no-mavlink --show
```

## 架构说明

```
无人机摄像头 ──RTSP──→ 视频采集 ──→ AI推理引擎 ──→ 检测结果
                          │                              │
                          │                    ┌─────────┴─────────┐
                          │                    │                   │
                          │              MAVLink回传          视频叠加渲染
                          │                    │                   │
                          │              QGC地面站          RTMP推流→QGC
                          │                    │                   │
                          └────────────────────┴───────────────────┘
```

## MAVLink消息格式

自定义检测消息（msgid=50001）：

| 字段 | 类型 | 说明 |
|------|------|------|
| data[0] | float | 类别ID (0=person, 1=boat, 2=buoy) |
| data[1] | float | 置信度 [0,1] |
| data[2] | float | 归一化x中心坐标 |
| data[3] | float | 归一化y中心坐标 |
| data[4] | float | 归一化宽度 |
| data[5] | float | 归一化高度 |

## 检测类别与颜色

| 类别 | 颜色 | 告警 |
|------|------|------|
| Person(落水人员) | 红色 | 是 |
| Boat(船只) | 蓝色 | 否 |
| Buoy(浮标) | 黄色 | 否 |