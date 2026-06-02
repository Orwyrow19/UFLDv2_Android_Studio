package com.example.lanedetectapp;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.util.Log;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.imgproc.Imgproc;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.*;

public class LaneDetect {
    private static final String MODEL_NAME = "ufldv2_tusimple_res18_320x800.onnx";

    // ====== 模型参数 ======
    private String dataset;
    private int num_row;
    private int num_col;
    private int train_width;
    private int train_height;
    private float crop_ratio;
    // 保持 BGR 顺序（与训练一致）：B 通道用 R 均值, R 通道用 B 均值
    private final float[] mean_ = {0.485f, 0.456f, 0.406f};
    private final float[] std_ = {0.229f, 0.224f, 0.225f};

    private float[] row_anchor;
    private float[] col_anchor;

    private OrtEnvironment env;
    private OrtSession session;
    private Paint paint;
    private volatile boolean ready = false;
    private final Object sessionLock = new Object();

    // ====== 预分配缓冲区（零分配热路径） ======
    private Mat resizeMat;
    private Mat floatMat;
    private float[] preallocatedInput;
    private float[] channelBuffer;
    // per-channel normalize：预分配分离后的单通道 Mat
    private final List<Mat> bgrPlanes = new ArrayList<>(3);
    private final Mat[] normPlanes = new Mat[3];
    // 预计算 normalize 的 alpha/beta（per-channel）
    private final double[] normAlpha = new double[3];
    private final double[] normBeta = new double[3];

    // ====== 时序平滑状态 ======
    private static final float EMA_ALPHA = 0.35f;
    private static final float EMA_ALPHA_WARMUP = 0.5f;
    private static final int WARMUP_FRAMES = 10;
    private static final int MAX_UNSEEN_FRAMES = 5;
    private static final int MIN_CONSECUTIVE = 2;
    private static final int MAX_LANES = 4;
    private static final int MAX_ANCHORS = 81;

    private float[][] smoothedCoords = new float[MAX_LANES][MAX_ANCHORS];
    private int[][] unseenCounts = new int[MAX_LANES][MAX_ANCHORS];
    private int[][] consecutiveCounts = new int[MAX_LANES][MAX_ANCHORS];
    private int frameCount = 0;
    private boolean smoothingInitialized = false;

    // ====== 空间滤波阈值 ======
    private static final float SPATIAL_DEVIATION_THRESHOLD = 0.08f;
    private static final float EXTREMITY_THRESHOLD = 0.12f;

    // ====== 推理耗时监控 ======
    private long lastInferenceTimeMs = 0;
    private static final int INFERENCE_LOG_INTERVAL = 30;

    public LaneDetect() {
        if (MODEL_NAME.contains("tusimple")) {
            dataset = "tusimple";
            num_row = 56;
            num_col = 41;
            train_width = 800;
            train_height = 320;
            crop_ratio = 0.8f;
        } else {
            dataset = "culane";
            num_row = 72;
            num_col = 81;
            train_width = 1600;
            train_height = 320;
            crop_ratio = 0.6f;
        }
        initAnchors();
        initSmoothingState();

        // 预计算 per-channel normalize 参数
        // convertTo(dst, CV_32F, alpha, beta) → dst = src*alpha + beta
        // 目标: (pix/255 - mean) / std = pix * 1/(255*std) + (-mean/std)
        for (int c = 0; c < 3; c++) {
            normAlpha[c] = 1.0 / (255.0 * std_[c]);
            normBeta[c] = -mean_[c] / std_[c];
        }

        paint = new Paint();
        paint.setColor(0xFF00FF00);
        paint.setStyle(Paint.Style.FILL);
        paint.setStrokeWidth(3f);
    }

    private void initAnchors() {
        row_anchor = new float[num_row];
        col_anchor = new float[num_col];
        if ("culane".equals(dataset)) {
            for (int i = 0; i < num_row; i++)
                row_anchor[i] = 0.42f + (1.0f - 0.42f) * i / (num_row - 1);
        } else {
            for (int i = 0; i < num_row; i++)
                row_anchor[i] = (160f + (710f - 160f) * i / (num_row - 1)) / 720f;
        }
        for (int i = 0; i < num_col; i++)
            col_anchor[i] = (float) i / (num_col - 1);
    }

    private void initSmoothingState() {
        int maxAnchors = Math.max(num_row, num_col);
        for (int l = 0; l < MAX_LANES; l++) {
            Arrays.fill(smoothedCoords[l], 0, maxAnchors, Float.NaN);
            Arrays.fill(unseenCounts[l], 0, maxAnchors, 0);
            Arrays.fill(consecutiveCounts[l], 0, maxAnchors, 0);
        }
        frameCount = 0;
        smoothingInitialized = false;
    }

    public boolean isReady() { return ready; }

    // ====== 模型加载（XNNPACK + 图优化 + 多线程） ======
    public void loadModelAsync(Context context, LoadCallback callback) {
        new Thread(() -> {
            try {
                env = OrtEnvironment.getEnvironment();
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();

                // 1. 图优化：ALL_OPT 级别（常量折叠、算子融合、内存规划）
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);

                // 2. CPU 内存池（减少推理时的内存分配）
                opts.addCPU(true);

                // 3. 多线程推理
                opts.setInterOpNumThreads(2);
                opts.setIntraOpNumThreads(4);

                // 4. 尝试启用 XNNPACK（ARM CPU 加速库，比原生 CPU 快 20-40%）
                try {
                    opts.addXnnpack(new java.util.HashMap<>());
                    Log.i("LaneDetect", "XNNPACK 加速已启用");
                } catch (Exception e) {
                    Log.w("LaneDetect", "XNNPACK 不可用，使用默认 CPU 执行");
                }

                String modelPath = copyAsset(context, MODEL_NAME);
                Log.i("LaneDetect", "加载模型: " + MODEL_NAME
                        + " (" + dataset + ", " + train_width + "x" + train_height + ")");
                session = env.createSession(modelPath, opts);
                ready = true;
                callback.onSuccess();
            } catch (Exception e) {
                callback.onFailed(e);
            }
        }).start();
    }

    private String copyAsset(Context context, String name) throws Exception {
        File file = new File(context.getCacheDir(), name);
        if (file.exists()) return file.getAbsolutePath();
        try (InputStream is = context.getAssets().open(name);
             FileOutputStream fos = new FileOutputStream(file)) {
            byte[] buf = new byte[8192];
            int len;
            while ((len = is.read(buf)) != -1) fos.write(buf, 0, len);
        }
        return file.getAbsolutePath();
    }

    // ====== 预处理优化版：per-channel convertTo + 减少拷贝 ======
    //
    // 优化前: convertTo(alpha=1/255) → subtract → divide → split → get+arraycopy×3
    // 优化后: split → convertTo(alpha=1/(255*std), beta=-mean/std)×3 → get+arraycopy×3
    // 优势: 省去 subtract+divide 两次全图运算，由 per-channel convertTo 一次性完成
    //       与 OpenCV C++ 参考实现（opencv/main.cpp）完全一致
    private float[] preprocess(Mat src) {
        int resize_h = (int) (train_height / crop_ratio);
        int planeSize = train_height * train_width;

        // 首次调用时分配所有缓冲区
        if (resizeMat == null) resizeMat = new Mat();
        if (preallocatedInput == null) preallocatedInput = new float[3 * planeSize];
        if (channelBuffer == null) channelBuffer = new float[planeSize];
        if (normPlanes[0] == null) {
            for (int c = 0; c < 3; c++) normPlanes[c] = new Mat();
        }

        // 1. Resize → (train_width, train_height/crop_ratio)
        Imgproc.resize(src, resizeMat, new org.opencv.core.Size(train_width, resize_h));

        // 2. Crop 底部 train_height 行（零拷贝 submat）
        Mat cropped = resizeMat.rowRange(resize_h - train_height, resize_h);

        // 3. BGR → 三通道分离（保持 BGR 顺序）
        Core.split(cropped, bgrPlanes);

        // 4. Per-channel normalize: 单次 convertTo 完成 scale + offset
        //    dst = src * 1/(255*std) + (-mean/std) = (src/255 - mean) / std
        for (int c = 0; c < 3; c++) {
            bgrPlanes.get(c).convertTo(normPlanes[c], CvType.CV_32FC1, normAlpha[c], normBeta[c]);
            bgrPlanes.get(c).release();
        }
        bgrPlanes.clear();

        // 5. HWC(已分离) → CHW 平面布局（直接写入预分配数组）
        for (int c = 0; c < 3; c++) {
            normPlanes[c].get(0, 0, channelBuffer);
            System.arraycopy(channelBuffer, 0, preallocatedInput, c * planeSize, planeSize);
        }

        return preallocatedInput;
    }

    // ====== 静态图片检测 ======
    public void detect(Mat src, Canvas canvas) {
        if (!ready || src.empty()) return;
        try {
            float[] data = preprocess(src);
            OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data),
                    new long[]{1, 3, train_height, train_width});

            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(session.getInputNames().iterator().next(), tensor);
            try (OrtSession.Result result = session.run(inputs)) {
                List<List<int[]>> laneGroups = extractPointsRaw(result, src.cols(), src.rows());
                laneGroups = applySpatialFilter(laneGroups, src.cols(), src.rows());
                for (List<int[]> lane : laneGroups) {
                    for (int[] p : lane) canvas.drawCircle(p[0], p[1], 4, paint);
                }
            }
            tensor.close();
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    // ====== 摄像头实时检测 ======
    public List<List<int[]>> detectForCamera(Mat src) {
        if (!ready || src.empty()) {
            resetSmoothing();
            return new ArrayList<>();
        }
        try {
            long t0 = System.currentTimeMillis();

            float[] data = preprocess(src);
            OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(data),
                    new long[]{1, 3, train_height, train_width});

            Map<String, OnnxTensor> inputs = new HashMap<>();
            inputs.put(session.getInputNames().iterator().next(), tensor);

            try (OrtSession.Result result = session.run(inputs)) {
                long t1 = System.currentTimeMillis();
                lastInferenceTimeMs = t1 - t0;

                int imgW = src.width();
                int imgH = src.height();
                List<List<int[]>> rawLanes = extractPointsRaw(result, imgW, imgH);
                List<List<int[]>> smoothedLanes = applyTemporalSmoothing(rawLanes, imgW, imgH);

                if (frameCount % INFERENCE_LOG_INTERVAL == 0) {
                    Log.i("LaneDetect", "推理耗时: " + lastInferenceTimeMs + "ms");
                }

                return applySpatialFilter(smoothedLanes, imgW, imgH);
            } finally {
                tensor.close();
            }
        } catch (Exception e) {
            e.printStackTrace();
            return new ArrayList<>();
        }
    }

    /** 返回最近一次推理耗时（毫秒），用于自适应跳帧 */
    public long getLastInferenceTimeMs() {
        return lastInferenceTimeMs;
    }

    // ====== 坐标提取（优化内存分配） ======
    private List<List<int[]>> extractPointsRaw(OrtSession.Result result, int imgW, int imgH) {
        FloatBuffer locRowBuf = ((OnnxTensor) result.get(0)).getFloatBuffer();
        FloatBuffer locColBuf = ((OnnxTensor) result.get(1)).getFloatBuffer();
        FloatBuffer existRowBuf = ((OnnxTensor) result.get(2)).getFloatBuffer();
        FloatBuffer existColBuf = ((OnnxTensor) result.get(3)).getFloatBuffer();

        TensorInfo locRowInfo = ((OnnxTensor) result.get(0)).getInfo();
        TensorInfo locColInfo = ((OnnxTensor) result.get(1)).getInfo();

        int numGridRow = (int) locRowInfo.getShape()[1];
        int numClsRow = (int) locRowInfo.getShape()[2];
        int numLaneRow = (int) locRowInfo.getShape()[3];

        int numGridCol = (int) locColInfo.getShape()[1];
        int numClsCol = (int) locColInfo.getShape()[2];
        int numLaneCol = (int) locColInfo.getShape()[3];

        int strideClsRow = numClsRow * numLaneRow;
        int strideClsCol = numClsCol * numLaneCol;

        List<List<int[]>> laneGroups = new ArrayList<>(MAX_LANES);
        for (int i = 0; i < MAX_LANES; i++) laneGroups.add(new ArrayList<>());

        final int localWidth = 1;
        // 预计算常量，避免循环内重复计算
        final float invGridRowMinus1 = 1.0f / (numGridRow - 1);
        final float invGridColMinus1 = 1.0f / (numGridCol - 1);

        // ---------- 行车道（lane 1, 2） ----------
        for (int lane : new int[]{1, 2}) {
            int validCount = 0;
            for (int k = 0; k < numClsRow; k++) {
                int off = k * numLaneRow + lane;
                if (existRowBuf.get(strideClsRow + off) > existRowBuf.get(off))
                    validCount++;
            }
            if (validCount > numClsRow / 2) {
                for (int k = 0; k < numClsRow; k++) {
                    int off = k * numLaneRow + lane;
                    if (existRowBuf.get(strideClsRow + off) > existRowBuf.get(off)) {
                        int maxIdx = 0;
                        float maxVal = -Float.MAX_VALUE;
                        for (int g = 0; g < numGridRow; g++) {
                            float v = locRowBuf.get(g * strideClsRow + off);
                            if (v > maxVal) { maxVal = v; maxIdx = g; }
                        }
                        int start = Math.max(0, maxIdx - localWidth);
                        int end = Math.min(numGridRow - 1, maxIdx + localWidth);
                        float pos = softmaxFastSum(locRowBuf, off, strideClsRow, start, end);
                        int x = Math.round((pos + 0.5f) * invGridRowMinus1 * imgW);
                        int y = Math.round(row_anchor[k] * imgH);
                        laneGroups.get(lane).add(new int[]{x, y});
                    }
                }
            }
        }

        // ---------- 列车道（lane 0, 3） ----------
        for (int lane : new int[]{0, 3}) {
            int validCount = 0;
            for (int k = 0; k < numClsCol; k++) {
                int off = k * numLaneCol + lane;
                if (existColBuf.get(strideClsCol + off) > existColBuf.get(off))
                    validCount++;
            }
            if (validCount > numClsCol / 4) {
                for (int k = 0; k < numClsCol; k++) {
                    int off = k * numLaneCol + lane;
                    if (existColBuf.get(strideClsCol + off) > existColBuf.get(off)) {
                        int maxIdx = 0;
                        float maxVal = -Float.MAX_VALUE;
                        for (int g = 0; g < numGridCol; g++) {
                            float v = locColBuf.get(g * strideClsCol + off);
                            if (v > maxVal) { maxVal = v; maxIdx = g; }
                        }
                        int start = Math.max(0, maxIdx - localWidth);
                        int end = Math.min(numGridCol - 1, maxIdx + localWidth);
                        float pos = softmaxFastSum(locColBuf, off, strideClsCol, start, end);
                        int y = Math.round((pos + 0.5f) * invGridColMinus1 * imgH);
                        int x = Math.round(col_anchor[k] * imgW);
                        laneGroups.get(lane).add(new int[]{x, y});
                    }
                }
            }
        }

        return laneGroups;
    }

    // ====== 时序平滑 ======
    private List<List<int[]>> applyTemporalSmoothing(List<List<int[]>> rawLanes, int imgW, int imgH) {
        frameCount++;
        float alpha = frameCount <= WARMUP_FRAMES ? EMA_ALPHA_WARMUP : EMA_ALPHA;

        if (!smoothingInitialized) {
            int maxAnchors = Math.max(num_row, num_col);
            for (int l = 0; l < MAX_LANES; l++) {
                Arrays.fill(smoothedCoords[l], 0, maxAnchors, Float.NaN);
                Arrays.fill(unseenCounts[l], 0, maxAnchors, 0);
                Arrays.fill(consecutiveCounts[l], 0, maxAnchors, 0);
            }
            smoothingInitialized = true;
        }

        float oneMinusAlpha = 1.0f - alpha;

        for (int lane = 0; lane < MAX_LANES; lane++) {
            boolean isRowLane = (lane == 1 || lane == 2);
            int numAnchors = isRowLane ? num_row : num_col;
            float[] anchors = isRowLane ? row_anchor : col_anchor;
            List<int[]> rawPoints = rawLanes.get(lane);

            float[] rawCoordForAnchor = new float[numAnchors];
            Arrays.fill(rawCoordForAnchor, Float.NaN);

            for (int[] p : rawPoints) {
                if (isRowLane) {
                    int anchorIdx = findClosestAnchor((float) p[1] / imgH, anchors);
                    if (anchorIdx >= 0) rawCoordForAnchor[anchorIdx] = p[0];
                } else {
                    int anchorIdx = findClosestAnchor((float) p[0] / imgW, anchors);
                    if (anchorIdx >= 0) rawCoordForAnchor[anchorIdx] = p[1];
                }
            }

            for (int a = 0; a < numAnchors; a++) {
                if (!Float.isNaN(rawCoordForAnchor[a])) {
                    if (!Float.isNaN(smoothedCoords[lane][a])) {
                        smoothedCoords[lane][a] = alpha * rawCoordForAnchor[a]
                                + oneMinusAlpha * smoothedCoords[lane][a];
                    } else {
                        smoothedCoords[lane][a] = rawCoordForAnchor[a];
                    }
                    unseenCounts[lane][a] = 0;
                    consecutiveCounts[lane][a]++;
                } else {
                    if (++unseenCounts[lane][a] >= MAX_UNSEEN_FRAMES) {
                        smoothedCoords[lane][a] = Float.NaN;
                        consecutiveCounts[lane][a] = 0;
                    }
                }
            }
        }

        List<List<int[]>> smoothed = new ArrayList<>(MAX_LANES);
        for (int lane = 0; lane < MAX_LANES; lane++) {
            boolean isRowLane = (lane == 1 || lane == 2);
            int numAnchors = isRowLane ? num_row : num_col;
            float[] anchors = isRowLane ? row_anchor : col_anchor;
            List<int[]> points = new ArrayList<>(numAnchors);

            for (int a = 0; a < numAnchors; a++) {
                if (!Float.isNaN(smoothedCoords[lane][a])
                        && consecutiveCounts[lane][a] >= MIN_CONSECUTIVE) {
                    if (isRowLane) {
                        points.add(new int[]{
                            Math.round(smoothedCoords[lane][a]),
                            Math.round(anchors[a] * imgH)
                        });
                    } else {
                        points.add(new int[]{
                            Math.round(anchors[a] * imgW),
                            Math.round(smoothedCoords[lane][a])
                        });
                    }
                }
            }
            smoothed.add(points);
        }
        return smoothed;
    }

    private int findClosestAnchor(float normalizedCoord, float[] anchors) {
        float minDist = Float.MAX_VALUE;
        int bestIdx = 0;
        for (int i = 0; i < anchors.length; i++) {
            float dist = Math.abs(normalizedCoord - anchors[i]);
            if (dist < minDist) { minDist = dist; bestIdx = i; }
        }
        return bestIdx;
    }

    // ====== 空间滤波 ======
    private List<List<int[]>> applySpatialFilter(List<List<int[]>> lanes, int imgW, int imgH) {
        List<List<int[]>> filtered = new ArrayList<>(MAX_LANES);
        for (int lane = 0; lane < lanes.size(); lane++) {
            List<int[]> points = lanes.get(lane);
            if (points == null || points.size() < 3) {
                filtered.add(points != null ? points : new ArrayList<>());
                continue;
            }
            boolean isRowLane = (lane == 1 || lane == 2);
            float threshold = SPATIAL_DEVIATION_THRESHOLD * (isRowLane ? imgW : imgH);
            float extremityThreshold = EXTREMITY_THRESHOLD * (isRowLane ? imgW : imgH);

            int n = points.size();
            int[] coords = new int[n];
            int[] filteredCoords = new int[n];
            for (int i = 0; i < n; i++) {
                filteredCoords[i] = coords[i] = isRowLane ? points.get(i)[0] : points.get(i)[1];
            }

            for (int i = 1; i < n - 1; i++) {
                float median = medianOfThree(coords[i - 1], coords[i], coords[i + 1]);
                if (Math.abs(coords[i] - median) > threshold) {
                    filteredCoords[i] = Math.round(median);
                }
            }

            if (Math.abs(coords[0] - coords[1]) > extremityThreshold)
                filteredCoords[0] = coords[1];
            if (Math.abs(coords[n - 1] - coords[n - 2]) > extremityThreshold)
                filteredCoords[n - 1] = coords[n - 2];

            List<int[]> cleanPoints = new ArrayList<>(n);
            for (int i = 0; i < n; i++) {
                int[] orig = points.get(i);
                if (isRowLane)
                    cleanPoints.add(new int[]{filteredCoords[i], orig[1]});
                else
                    cleanPoints.add(new int[]{orig[0], filteredCoords[i]});
            }
            filtered.add(cleanPoints);
        }
        return filtered;
    }

    private float medianOfThree(int a, int b, int c) {
        if (a > b) { int t = a; a = b; b = t; }
        if (b > c) { int t = b; b = c; c = t; }
        if (a > b) { int t = a; a = b; b = t; }
        return b;
    }

    // ====== 快速 softmax ======
    private static float softmaxFastSum(FloatBuffer buf, int baseOff, int stride, int start, int end) {
        int n = end - start + 1;
        float alpha = -Float.MAX_VALUE;
        for (int i = 0; i < n; i++) {
            float v = buf.get((start + i) * stride + baseOff);
            if (v > alpha) alpha = v;
        }
        float sumExp = 0;
        float[] tmp = new float[n];
        for (int i = 0; i < n; i++) {
            tmp[i] = fastExp(buf.get((start + i) * stride + baseOff) - alpha);
            sumExp += tmp[i];
        }
        float result = 0;
        for (int i = 0; i < n; i++) {
            result += (tmp[i] / sumExp) * (start + i);
        }
        return result;
    }

    private static float fastExp(float x) {
        if (x < -87) return 0;
        if (x > 87) return Float.POSITIVE_INFINITY;
        long v = (long) ((1L << 23) * (1.4426950409 * x + 126.93490512f));
        return Float.intBitsToFloat((int) v);
    }

    private void resetSmoothing() { initSmoothingState(); }

    public void release() {
        ready = false;
        synchronized (sessionLock) {
            try { if (session != null) { session.close(); session = null; } } catch (Exception ignored) {}
            try { if (env != null) { env.close(); env = null; } } catch (Exception ignored) {}
        }
    }

    public interface LoadCallback {
        void onSuccess();
        void onFailed(Exception e);
    }
}
