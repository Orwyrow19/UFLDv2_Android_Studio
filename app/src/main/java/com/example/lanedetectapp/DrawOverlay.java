package com.example.lanedetectapp;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.util.AttributeSet;
import android.view.View;
import java.util.List;

public class DrawOverlay extends View {
    private List<List<int[]>> laneGroups;
    private String fpsText = "";
    private String statusText = "";   // "安全" 或警告文字
    private int statusColor = 0xFF00FF00; // 绿色=安全, 红色=危险

    private final Paint linePaint;
    private final Paint dotPaint;
    private final Paint fpsPaint;
    private final Paint statusPaint;
    private final Paint statusBgPaint;

    public DrawOverlay(Context context, AttributeSet attrs) {
        super(context, attrs);

        // 硬件加速层
        setLayerType(LAYER_TYPE_HARDWARE, null);

        // 车道线：绿色描边
        linePaint = new Paint();
        linePaint.setColor(0xFF00FF00);
        linePaint.setStyle(Paint.Style.STROKE);
        linePaint.setStrokeWidth(12f);
        linePaint.setAntiAlias(true);
        linePaint.setStrokeCap(Paint.Cap.ROUND);
        linePaint.setStrokeJoin(Paint.Join.ROUND);
        linePaint.setAlpha(220);

        // 锚点：红色小圆点
        dotPaint = new Paint();
        dotPaint.setColor(0xFFFF4444);
        dotPaint.setStyle(Paint.Style.FILL);
        dotPaint.setStrokeWidth(4f);
        dotPaint.setAntiAlias(true);

        // FPS 文字：左中位置，半透明白色
        fpsPaint = new Paint();
        fpsPaint.setColor(0xCCFFFFFF);
        fpsPaint.setTextSize(48f);
        fpsPaint.setAntiAlias(true);
        fpsPaint.setTypeface(Typeface.MONOSPACE);

        // 状态文字背景（半透明圆角）
        statusBgPaint = new Paint();
        statusBgPaint.setStyle(Paint.Style.FILL);
        statusBgPaint.setAntiAlias(true);

        // 状态文字：右中位置，大号加粗
        statusPaint = new Paint();
        statusPaint.setTextSize(56f);
        statusPaint.setAntiAlias(true);
        statusPaint.setTypeface(Typeface.DEFAULT_BOLD);
        statusPaint.setTextAlign(Paint.Align.CENTER);
        statusPaint.setShadowLayer(4f, 2f, 2f, 0xCC000000);
    }

    /** 更新车道线数据 */
    public void setPoints(List<List<int[]>> laneGroups) {
        this.laneGroups = laneGroups;
        postInvalidate();
    }

    /** 设置帧率显示 */
    public void setFps(float fps) {
        this.fpsText = String.format("FPS: %.1f", fps);
    }

    /** 设置状态文字和颜色 */
    public void setStatus(String text, int color) {
        this.statusText = text;
        this.statusColor = color;
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);

        int w = getWidth();
        int h = getHeight();

        // ---- 绘制车道线 ----
        if (laneGroups != null) {
            for (List<int[]> lane : laneGroups) {
                if (lane == null || lane.size() < 2) continue;
                for (int i = 1; i < lane.size(); i++) {
                    int[] prev = lane.get(i - 1);
                    int[] curr = lane.get(i);
                    canvas.drawLine(prev[0], prev[1], curr[0], curr[1], linePaint);
                }
                for (int[] p : lane) {
                    canvas.drawCircle(p[0], p[1], 5, dotPaint);
                }
            }
        }

        // ---- 左中：FPS 显示 ----
        if (!fpsText.isEmpty()) {
            float textY = h / 2f;
            canvas.drawText(fpsText, 30, textY, fpsPaint);
        }

        // ---- 右中：状态显示（安全/警告） ----
        if (!statusText.isEmpty()) {
            statusPaint.setColor(statusColor);
            float textWidth = statusPaint.measureText(statusText);
            float barLeft = w - textWidth - 100f;
            float barTop = h / 2f - 45f;
            float barRight = w - 20f;
            float barBottom = h / 2f + 45f;

            statusBgPaint.setColor(statusColor);
            statusBgPaint.setAlpha(60);
            canvas.drawRoundRect(barLeft, barTop, barRight, barBottom, 16f, 16f, statusBgPaint);

            float textX = (barLeft + barRight) / 2f;
            float textY = h / 2f + 18f;
            canvas.drawText(statusText, textX, textY, statusPaint);
        }
    }
}
