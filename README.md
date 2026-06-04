# UFLDv2 车道检测 Android App

基于 [Ultra-Fast-Lane-Detection-v2](https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2) 的 Android 实时车道检测应用。

## 功能

| 功能 | 说明 |
|------|------|
| 📷 默认图片 | 检测 `assets/test.jpg` 并绘制车道线 |
| 🖼 本地选图 | 从手机相册选择图片检测车道线 |
| 🎥 实时检测 | 打开摄像头实时检测车道线 + FPS 显示 + 车道偏离警告 |

## 仓库内容

```
UFLDv2_Android_Studio/
├── app/
│   ├── src/main/
│   │   ├── java/com/example/lanedetectapp/   # 全部 Java 源码
│   │   ├── res/                               # 布局、图标、颜色、主题
│   │   └── AndroidManifest.xml
│   └── build.gradle
├── build.gradle
├── settings.gradle
└── README.md
```

## 部署步骤

### 1. 克隆仓库

```bash
git clone https://github.com/Orwyrow19/UFLDv2_Android_Studio.git
```

### 2. 下载依赖（网盘）

所有体积较大的依赖文件均已排除出仓库，需要通过网盘下载：

| 文件 | 网盘链接 | 提取码 | 放入位置 |
|------|----------|--------|----------|
| ONNX 模型 (4个) | https://pan.baidu.com/s/1b68-q_NX2PQPHZQn2h-x2A | **jfwn** | `app/src/main/assets/` |
| OpenCV SDK | https://pan.baidu.com/s/1U1joTGpr9daObHUT3WATgg | **1xjs** | `opencv/` (项目根目录下) |

#### ONNX 模型

网盘内含 4 个模型文件，选一个放入 `app/src/main/assets/`：

| 模型文件 | 数据集 | 主干 | 输入尺寸 | 推荐场景 |
|----------|--------|------|----------|----------|
| `ufldv2_tusimple_res18_320x800.onnx` | TuSimple | ResNet-18 | 320×800 | **默认**，速度快 |
| `ufldv2_tusimple_res34_320x800.onnx` | TuSimple | ResNet-34 | 320×800 | 精度更高 |
| `ufldv2_culane_res18_320x1600.onnx` | CULane | ResNet-18 | 320×1600 | 场景更广 |
| `ufldv2_culane_res34_320x1600.onnx` | CULane | ResNet-34 | 320×1600 | 最高精度 |

> 切换模型：修改 `LaneDetect.java` 中的 `MODEL_NAME` 常量。

#### OpenCV SDK

下载后解压，将 `sdk/` 目录重命名为 `opencv/` 放入项目根目录：

```
UFLDv2_Android_Studio/
└── opencv/            # ← 解压后放这里
    ├── build.gradle
    ├── java/
    └── native/
```

> ⚠️ OpenCV 版本需 **4.7 以上**，否则 DNN 模块无法正常读取 ONNX 文件。  
> 项目会自动检测 `opencv/` 目录是否存在 —— 存在则作为模块导入，不存在则尝试从 `app/libs/` 加载预编译的 `.aar`。

### 3. 导入 Android Studio

1. 打开 Android Studio
2. 选择 `File → Open`，选中项目根目录
3. 等待 Gradle 同步完成
4. 连接 Android 设备（需支持 Camera2 API）或启动模拟器
5. 点击 Run ▶

## 技术栈

| 组件 | 版本/说明 |
|------|----------|
| **模型** | Ultra-Fast-Lane-Detection-v2 (TuSimple / CULane) |
| **推理** | ONNX Runtime 1.17.0 (XNNPACK + 图优化) |
| **图像** | OpenCV 4.7+ (YUV→BGR, 预处理) |
| **摄像头** | CameraX (ImageAnalysis, 640×480) |
| **UI** | Material3 DayNight, ConstraintLayout |
| **最低 SDK** | Android 7.0 (API 24) |

## 性能优化

- **预处理**：per-channel convertTo，减少数学运算
- **YUV 转换**：静态缓冲区复用，零帧级分配
- **坐标映射**：FIT_CENTER 统一缩放 + 参数缓存
- **自适应跳帧**：根据推理耗时动态调整帧率
- **推理加速**：ONNX 图优化 + XNNPACK + CPU 内存池

## 许可证

本项目仅供学习和研究使用。
