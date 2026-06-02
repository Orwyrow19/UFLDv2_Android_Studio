package com.example.lanedetectapp;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.util.Size;
import android.widget.Toast;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;
import com.google.common.util.concurrent.ListenableFuture;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

public class CameraActivity extends AppCompatActivity {
    private static final String TAG = "CameraActivity";
    private LaneDetect laneDetect;
    private DrawOverlay drawOverlay;
    private PreviewView previewView;
    private ExecutorService cameraExecutor;
    private ExecutorService inferenceExecutor;
    private final AtomicBoolean isProcessing = new AtomicBoolean(false);
    private static final int CAMERA_PERMISSION_REQUEST = 101;

    // ====== 自适应跳帧 ======
    private int frameSkipCounter = 0;
    private int currentSkipInterval = 0;
    private static final int SKIP_ADJUST_INTERVAL = 15;

    // ====== 预计算坐标映射 ======
    private int cachedViewW = 0, cachedViewH = 0;
    private float cachedScale = 1f, cachedOffsetX = 0f, cachedOffsetY = 0f;

    // ====== FPS 追踪 ======
    private static final int FPS_WINDOW = 10;
    private long[] frameTimestamps = new long[FPS_WINDOW];
    private int fpsIndex = 0;
    private int fpsCount = 0;

    // ====== 车道偏离警告 ======
    // 车道线距离 View 中心的阈值（占图像宽度的比例）
    private static final float DANGER_RATIO = 0.40f;   // <40% → 危险
    private static final int BOTTOM_POINTS = 5;        // 分析用的底部点数
    // 状态信息（线程安全传递）
    private final AtomicReference<String> currentStatusText = new AtomicReference<>("安全");
    private final AtomicReference<Integer> currentStatusColor = new AtomicReference<>(0xFF00FF00);
    private float currentFps = 0f;

    private volatile boolean debugLogged = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.camera_activity);
        drawOverlay = findViewById(R.id.drawOverlay);
        previewView = findViewById(R.id.previewView);
        previewView.setScaleType(PreviewView.ScaleType.FIT_CENTER);

        findViewById(R.id.btn_back).setOnClickListener(v -> finish());

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.CAMERA}, CAMERA_PERMISSION_REQUEST);
        } else {
            initLaneDetect();
        }
        cameraExecutor = Executors.newSingleThreadExecutor();
        inferenceExecutor = Executors.newSingleThreadExecutor();
    }

    private void initLaneDetect() {
        laneDetect = new LaneDetect();
        laneDetect.loadModelAsync(this, new LaneDetect.LoadCallback() {
            @Override
            public void onSuccess() {
                runOnUiThread(() -> Toast.makeText(CameraActivity.this, "模型加载成功", Toast.LENGTH_SHORT).show());
                startCamera();
            }
            @Override
            public void onFailed(Exception e) {
                runOnUiThread(() -> Toast.makeText(CameraActivity.this, "模型加载失败", Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture = ProcessCameraProvider.getInstance(this);
        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(previewView.getSurfaceProvider());
                ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                        .setTargetResolution(new Size(640, 480))
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();
                imageAnalysis.setAnalyzer(cameraExecutor, this::processFrame);
                CameraSelector selector = new CameraSelector.Builder()
                        .requireLensFacing(CameraSelector.LENS_FACING_BACK)
                        .build();
                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, selector, preview, imageAnalysis);
            } catch (Exception e) {
                e.printStackTrace();
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void processFrame(androidx.camera.core.ImageProxy image) {
        if (isProcessing.get()) {
            image.close();
            return;
        }

        // 自适应跳帧
        if (currentSkipInterval > 0) {
            if (frameSkipCounter < currentSkipInterval) {
                frameSkipCounter++;
                image.close();
                return;
            }
            frameSkipCounter = 0;
        }

        // 记录帧时间戳（用于 FPS 计算）
        recordFrameTimestamp();

        int rotationDegrees = image.getImageInfo().getRotationDegrees();
        int imageW = image.getWidth();
        int imageH = image.getHeight();

        Mat mat = ImageUtils.imageToMat(image);
        image.close();

        if (mat.empty()) return;

        // 旋转纠正
        Mat rotated;
        switch (rotationDegrees) {
            case 90:
                rotated = new Mat();
                Core.rotate(mat, rotated, Core.ROTATE_90_CLOCKWISE);
                mat.release();
                break;
            case 180:
                rotated = new Mat();
                Core.rotate(mat, rotated, Core.ROTATE_180);
                mat.release();
                break;
            case 270:
                rotated = new Mat();
                Core.rotate(mat, rotated, Core.ROTATE_90_COUNTERCLOCKWISE);
                mat.release();
                break;
            default:
                rotated = mat;
                break;
        }

        isProcessing.set(true);
        final int finalRotationDegrees = rotationDegrees;
        final int finalImageW = imageW;
        final int finalImageH = imageH;
        inferenceExecutor.execute(() -> {
            try {
                List<List<int[]>> laneGroups = laneDetect.detectForCamera(rotated);

                int imgW = rotated.width();
                int imgH = rotated.height();
                int viewW = previewView.getWidth();
                int viewH = previewView.getHeight();

                // 调试日志（仅第一帧）
                if (!debugLogged && viewW > 0 && viewH > 0) {
                    debugLogged = true;
                    Log.i(TAG, "===== 摄像头调试信息 =====");
                    Log.i(TAG, "CameraX ImageProxy: " + finalImageW + "x" + finalImageH);
                    Log.i(TAG, "旋转后 Mat: " + imgW + "x" + imgH);
                    Log.i(TAG, "rotationDegrees: " + finalRotationDegrees);
                    Log.i(TAG, "PreviewView: " + viewW + "x" + viewH);
                    Log.i(TAG, "==========================");
                }

                if (viewW > 0 && viewH > 0 && imgW > 0 && imgH > 0) {
                    updateCachedMapping(imgW, imgH, viewW, viewH);

                    // 车道偏离分析（使用原始图像坐标，在坐标映射前）
                    updateLaneStatus(laneGroups, imgW);

                    // 坐标映射
                    for (List<int[]> lane : laneGroups) {
                        for (int[] p : lane) {
                            mapCoordinateFast(p, finalRotationDegrees, imgW, imgH);
                        }
                    }
                }

                // 计算 FPS
                currentFps = computeFps();

                runOnUiThread(() -> {
                    drawOverlay.setPoints(laneGroups);
                    drawOverlay.setFps(currentFps);
                    drawOverlay.setStatus(currentStatusText.get(), currentStatusColor.get());
                });

                adjustFrameSkip();
            } finally {
                isProcessing.set(false);
                rotated.release();
            }
        });
    }

    // ==================== FPS 计算 ====================

    private void recordFrameTimestamp() {
        synchronized (frameTimestamps) {
            frameTimestamps[fpsIndex] = SystemClock.elapsedRealtime();
            fpsIndex = (fpsIndex + 1) % FPS_WINDOW;
            if (fpsCount < FPS_WINDOW) fpsCount++;
        }
    }

    private float computeFps() {
        synchronized (frameTimestamps) {
            if (fpsCount < 2) return 0f;
            int oldestIdx = (fpsIndex - fpsCount + FPS_WINDOW) % FPS_WINDOW;
            long elapsed = frameTimestamps[(fpsIndex - 1 + FPS_WINDOW) % FPS_WINDOW]
                          - frameTimestamps[oldestIdx];
            if (elapsed <= 0) return 0f;
            return (fpsCount - 1) * 1000f / elapsed;
        }
    }

    // ==================== 车道偏离分析 ====================

    /**
     * 分析车道偏离风险，更新状态文字和颜色。
     *
     * 启发式：取 lane 1（左侧）和 lane 2（右侧）底部最近 N 个点，
     * 计算车中心到两侧车道线的距离。
     * 距离 < 图像宽度的 40% → 红色危险警告
     * 距离 >= 40% → 绿色"安全"
     */
    private void updateLaneStatus(List<List<int[]>> laneGroups, int imgW) {
        if (laneGroups == null || laneGroups.size() < 3) {
            setSafe();
            return;
        }

        List<int[]> leftLane = laneGroups.get(1);
        List<int[]> rightLane = laneGroups.get(2);

        if (leftLane == null || leftLane.size() < BOTTOM_POINTS
                || rightLane == null || rightLane.size() < BOTTOM_POINTS) {
            setSafe();
            return;
        }

        float leftX = averageBottomX(leftLane, BOTTOM_POINTS);
        float rightX = averageBottomX(rightLane, BOTTOM_POINTS);
        if (leftX <= 0 || rightX <= 0) { setSafe(); return; }

        float carCenterX = imgW / 2f;
        float distToLeft = carCenterX - leftX;
        float distToRight = rightX - carCenterX;
        float dangerDist = imgW * DANGER_RATIO;

        if (distToLeft < dangerDist) {
            currentStatusText.set("⚠ 靠左危险！");
            currentStatusColor.set(0xFFFF4444);
        } else if (distToRight < dangerDist) {
            currentStatusText.set("⚠ 靠右危险！");
            currentStatusColor.set(0xFFFF4444);
        } else {
            setSafe();
        }
    }

    private void setSafe() {
        currentStatusText.set("安全");
        currentStatusColor.set(0xFF00FF00);
    }

    /**
     * 取车道线底部 N 个点的平均 x 坐标。
     * 车道点按锚点顺序排列，y 坐标最大的点在最前面或最后面。
     * 我们取 y 最大的 N 个点（离车最近）。
     */
    private float averageBottomX(List<int[]> lane, int n) {
        int size = lane.size();
        if (size < n) n = size;
        if (n == 0) return 0f;

        // 找到 y 最大的 N 个点的索引
        // 车道点按 row_anchor 排列（y 递增），所以 y 最大的是最后几个
        // 但需要确认排序方向。row_anchor: [0.222, ..., 0.986]，递增。
        // y = row_anchor * imgH，所以越大 y 越在图像下方（离车近）。
        // 点按 row_anchor 递增顺序生成，所以最后 N 个点就是 y 最大的。
        float sumX = 0;
        for (int i = size - n; i < size; i++) {
            sumX += lane.get(i)[0];
        }
        return sumX / n;
    }

    // ==================== 坐标映射 ====================

    private void updateCachedMapping(int imgW, int imgH, int viewW, int viewH) {
        if (viewW != cachedViewW || viewH != cachedViewH) {
            cachedViewW = viewW;
            cachedViewH = viewH;
            cachedScale = Math.min((float) viewW / imgW, (float) viewH / imgH);
            cachedOffsetX = (viewW - imgW * cachedScale) / 2f;
            cachedOffsetY = (viewH - imgH * cachedScale) / 2f;
        }
    }

    private void mapCoordinateFast(int[] p, int rotationDegrees, int imgW, int imgH) {
        int x, y;
        switch (rotationDegrees) {
            case 0:   x = p[0];      y = p[1];      break;
            case 90:  x = imgH - p[1]; y = p[0];    break;
            case 180: x = imgW - p[0]; y = imgH - p[1]; break;
            case 270: x = p[1];      y = imgW - p[0]; break;
            default:  x = p[0];      y = p[1];      break;
        }
        p[0] = Math.round(x * cachedScale + cachedOffsetX);
        p[1] = Math.round(y * cachedScale + cachedOffsetY);
    }

    // ==================== 自适应跳帧 ====================

    private void adjustFrameSkip() {
        long inferenceMs = laneDetect.getLastInferenceTimeMs();
        if (inferenceMs <= 0) return;
        if (frameSkipCounter++ % SKIP_ADJUST_INTERVAL != 0) return;
        if (inferenceMs < 60) currentSkipInterval = 0;
        else if (inferenceMs < 100) currentSkipInterval = 1;
        else if (inferenceMs < 150) currentSkipInterval = 2;
        else currentSkipInterval = 3;
    }

    // ==================== 生命周期 ====================

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == CAMERA_PERMISSION_REQUEST && grantResults.length > 0) {
            if (grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                initLaneDetect();
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        isProcessing.set(true);
        if (inferenceExecutor != null) {
            inferenceExecutor.shutdown();
            try { inferenceExecutor.awaitTermination(500, java.util.concurrent.TimeUnit.MILLISECONDS); }
            catch (InterruptedException ignored) {}
        }
        if (cameraExecutor != null) cameraExecutor.shutdown();
        if (laneDetect != null) laneDetect.release();
    }
}
