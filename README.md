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
├── opencv/
│   ├── java/          # OpenCV Java 封装
│   ├── native/jni/    # OpenCV JNI 头文件
│   ├── etc/           # Haar/LBP 级联分类器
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

### 2. 下载 ONNX 模型文件

下载 `ufldv2_tusimple_res18_320x800.onnx`，放入目录：

```
app/src/main/assets/ufldv2_tusimple_res18_320x800.onnx
```

> 模型下载链接：（待补充）

### 3. 补充 OpenCV 原生库

仓库排除了 OpenCV 原生库（体积过大）。请将以下目录从 OpenCV Android SDK 补充完整：

```
opencv/native/
├── libs/           # 各架构的 libopencv_java4.so
├── staticlibs/     # 各架构的 .a 静态库（可选）
└── 3rdparty/       # 第三方依赖（可选）
```

最低要求：至少提供目标架构的 `libs/<abi>/libopencv_java4.so`。

> OpenCV Android SDK 下载链接：（待补充）

### 4. 导入 Android Studio

1. 打开 Android Studio
2. 选择 `File → Open`，选中项目根目录
3. 等待 Gradle 同步完成
4. 连接 Android 设备或启动模拟器（需支持 Camera2 API）
5. 点击 Run ▶

## 技术栈

| 组件 | 版本/说明 |
|------|----------|
| **模型** | Ultra-Fast-Lane-Detection-v2 (TuSimple, ResNet-18, 320×800) |
| **推理** | ONNX Runtime 1.17.0 (XNNPACK + 图优化) |
| **图像** | OpenCV 4.x (YUV→BGR, 预处理) |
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
