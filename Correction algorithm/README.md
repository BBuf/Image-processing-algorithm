# 图像校正

## Gamma 校正

同一张[石板路照片](../image/stone.jpg)，暗处的纹理在[校正后](../docs/gallery/gamma.png)更容易看清。在仓库根目录按[编译说明](../README.md#run-the-examples)构建示例，运行

```sh
./build/gamma image/stone.jpg build/gamma.png
```

读 [GammaCorrection.cpp](GammaCorrection.cpp) 时，有个地方容易混淆。文件开头引用的[原文](https://blog.csdn.net/linqianbi/article/details/78617615)用 256 做归一化，举的是 `gamma = 2.2` 的例子。实际生成上面这张图时，`gammaTransform` 用的是 255，命令行入口传入的指数是 `1.0f / 3.33f`。

函数先算好 256 个表项，再对每个像素的 B、G、R 三个分量查同一张表。以输入值 200 为例，代入代码里的公式

```cpp
float f = (200 + 0.5f) / 255;
f = (float)pow(f, 1.0f / 3.33f);
auto value = cv::saturate_cast<uchar>(f * 255.0f - 0.5f);  // 237
```

代入 0 会得到 39。这也解释了为什么原图里纯黑的地方经过这段代码会变灰。想试试不同的曲线，改 `main` 里 `argc == 3` 分支的指数。下面的 `gamma1`、`gamma2` 只供不带参数的窗口示例使用。

## 直方图均衡化和白平衡

[直方图均衡化](HistograEqualization.cpp) 分别统计 B、G、R 的累计分布。和 Gamma 校正一样，最后一步是查表。区别在于这里同一个输入值在三个通道可能查出三个不同的结果，换张图也得重新算表。[算法笔记](https://blog.csdn.net/just_sort/article/details/85013803)

两种白平衡算法可以对照着读，区别在于拿哪些像素来估计各通道的增益。

- [灰度世界](Gray%20World.cpp) 用整幅图的通道均值。某个通道全为 0 时，要先处理分母为 0 的情况。[算法笔记](https://blog.csdn.net/just_sort/article/details/85638420)
- [完美反射](PerfectReflectionAlgorithm.cpp) 按 `B + G + R` 从亮到暗累加直方图，累计像素超过总数的 10% 时确定阈值。求均值时只选严格高于阈值的像素。拿纯色图试，`cnt` 会是 0，不能直接做后面的除法。[算法笔记](https://blog.csdn.net/just_sort/article/details/85982871)

这里仅 Gamma 加入了示例构建。直方图均衡化和灰度世界各有一个带窗口的 `main`，默认从运行目录读 `../1.jpg`，都会写出 `../result.jpg`。完美反射只给出了函数。
