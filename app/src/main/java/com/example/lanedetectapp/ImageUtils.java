package com.example.lanedetectapp;
import android.media.Image;
import androidx.camera.core.ImageProxy;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;
import java.nio.ByteBuffer;

public class ImageUtils {
    // ====== 预分配缓冲区（减少 GC 压力） ======
    private static byte[] fastPathBuffer = null;
    private static int fastPathBufferSize = 0;

    /**
     * CameraX ImageProxy(YUV_420_888) → OpenCV BGR Mat
     *
     * 优化：
     *   1. 预分配并复用 byte[] 缓冲区（快路径），避免每帧分配 ~460KB
     *   2. 快路径批量 YUV→I420→BGR 转换
     *   3. 慢路径（有 padding）逐行处理，保证兼容性
     */
    public static Mat imageToMat(ImageProxy image) {
        Image mediaImage = image.getImage();
        if (mediaImage == null) return new Mat();

        int width = mediaImage.getWidth();
        int height = mediaImage.getHeight();
        int uvWidth = width / 2;
        int uvHeight = height / 2;

        Image.Plane[] planes = mediaImage.getPlanes();
        ByteBuffer yBuf = planes[0].getBuffer();
        ByteBuffer uBuf = planes[1].getBuffer();
        ByteBuffer vBuf = planes[2].getBuffer();

        int yRowStride = planes[0].getRowStride();
        int uRowStride = planes[1].getRowStride();
        int vRowStride = planes[2].getRowStride();

        int ySize = height * width;
        int uvSize = uvHeight * uvWidth;

        // I420 Mat: Y(全高) + U(半高) + V(半高)，单通道 8bit，复用 Mat
        Mat i420 = new Mat(height * 3 / 2, width, CvType.CV_8UC1);

        // --- Y 平面 ---
        if (yRowStride == width) {
            // 快路径：整块 Y 数据一次性拷贝
            ensureBufferSize(ySize);
            int pos = yBuf.position();
            yBuf.get(fastPathBuffer, 0, ySize);
            yBuf.position(pos); // 恢复 position
            i420.put(0, 0, fastPathBuffer, 0, ySize);
        } else {
            byte[] row = new byte[width];
            for (int r = 0; r < height; r++) {
                yBuf.position(r * yRowStride);
                yBuf.get(row);
                i420.put(r, 0, row);
            }
        }

        // --- U 平面 ---
        if (uRowStride == uvWidth) {
            ensureBufferSize(uvSize);
            int pos = uBuf.position();
            uBuf.get(fastPathBuffer, 0, uvSize);
            uBuf.position(pos);
            i420.put(height, 0, fastPathBuffer, 0, uvSize);
        } else {
            byte[] row = new byte[uvWidth];
            for (int r = 0; r < uvHeight; r++) {
                uBuf.position(r * uRowStride);
                uBuf.get(row);
                i420.put(height + r, 0, row);
            }
        }

        // --- V 平面 ---
        if (vRowStride == uvWidth) {
            ensureBufferSize(uvSize);
            int pos = vBuf.position();
            vBuf.get(fastPathBuffer, 0, uvSize);
            vBuf.position(pos);
            i420.put(height + uvHeight, 0, fastPathBuffer, 0, uvSize);
        } else {
            byte[] row = new byte[uvWidth];
            for (int r = 0; r < uvHeight; r++) {
                vBuf.position(r * vRowStride);
                vBuf.get(row);
                i420.put(height + uvHeight + r, 0, row);
            }
        }

        // YUV I420 → BGR（OpenCV 原生 SIMD 加速）
        Mat bgr = new Mat();
        Imgproc.cvtColor(i420, bgr, Imgproc.COLOR_YUV2BGR_I420);
        i420.release();
        return bgr;
    }

    /**
     * 确保预分配缓冲区足够大（只分配一次，后续复用）
     */
    private static void ensureBufferSize(int required) {
        if (fastPathBuffer == null || fastPathBufferSize < required) {
            fastPathBuffer = new byte[required];
            fastPathBufferSize = required;
        }
    }
}
