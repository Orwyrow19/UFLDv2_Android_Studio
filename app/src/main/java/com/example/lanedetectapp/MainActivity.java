package com.example.lanedetectapp;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.ImageView;
import android.widget.Toast;
import androidx.appcompat.app.AppCompatActivity;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;
import java.io.InputStream;

public class MainActivity extends AppCompatActivity {
    static {
        OpenCVLoader.initDebug();
    }

    private ImageView imageView;
    private ImageView imgWelcome;
    private View tvWelcome;
    private LaneDetect laneDetect;
    private static final int REQUEST_IMAGE_CODE = 100;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        imageView = findViewById(R.id.imageView);
        imgWelcome = findViewById(R.id.imgWelcome);
        tvWelcome = findViewById(R.id.tvWelcome);

        // 初始化模型
        laneDetect = new LaneDetect();
        laneDetect.loadModelAsync(this, new LaneDetect.LoadCallback() {
            @Override
            public void onSuccess() {
                runOnUiThread(() -> Toast.makeText(MainActivity.this, "模型加载成功", Toast.LENGTH_SHORT).show());
            }
            @Override
            public void onFailed(Exception e) {
                runOnUiThread(() -> Toast.makeText(MainActivity.this, "模型加载失败", Toast.LENGTH_SHORT).show());
            }
        });

        // 按钮1：检测assets里的默认图片
        findViewById(R.id.btn_default).setOnClickListener(v -> {
            hideWelcome();
            loadDefaultImage();
        });

        // 按钮2：打开手机相册选择图片
        findViewById(R.id.btn_gallery).setOnClickListener(v -> {
            hideWelcome();
            openGallery();
        });

        // 按钮3：实时检测
        findViewById(R.id.btn_camera).setOnClickListener(v -> {
            hideWelcome();
            Intent intent = new Intent(MainActivity.this, CameraActivity.class);
            startActivity(intent);
        });
    }

    /** 隐藏欢迎图片和欢迎语 */
    private void hideWelcome() {
        if (imgWelcome.getVisibility() == View.VISIBLE) {
            imgWelcome.setVisibility(View.GONE);
            tvWelcome.setVisibility(View.GONE);
        }
    }

    /** 加载assets内置的测试图片 */
    private void loadDefaultImage() {
        try {
            InputStream inputStream = getAssets().open("test.jpg");
            Bitmap originalBitmap = BitmapFactory.decodeStream(inputStream);
            detectLane(originalBitmap);
            inputStream.close();
        } catch (Exception e) {
            e.printStackTrace();
            Toast.makeText(this, "图片加载失败", Toast.LENGTH_SHORT).show();
        }
    }

    /** 打开手机相册 */
    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK);
        intent.setType("image/*");
        startActivityForResult(intent, REQUEST_IMAGE_CODE);
    }

    /** 接收相册选择的图片 */
    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQUEST_IMAGE_CODE && resultCode == RESULT_OK && data != null) {
            try {
                Uri uri = data.getData();
                InputStream inputStream = getContentResolver().openInputStream(uri);
                Bitmap bitmap = BitmapFactory.decodeStream(inputStream);
                detectLane(bitmap);
            } catch (Exception e) {
                e.printStackTrace();
                Toast.makeText(this, "图片读取失败", Toast.LENGTH_SHORT).show();
            }
        }
    }

    /** 核心：车道线检测 */
    private void detectLane(Bitmap originalBitmap) {
        if (originalBitmap == null) return;

        Mat mat = new Mat();
        org.opencv.android.Utils.bitmapToMat(originalBitmap, mat);

        Bitmap resultBitmap = originalBitmap.copy(Bitmap.Config.ARGB_8888, true);
        Canvas canvas = new Canvas(resultBitmap);

        laneDetect.detect(mat, canvas);

        imageView.setImageBitmap(resultBitmap);
        mat.release();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        laneDetect.release();
    }
}
