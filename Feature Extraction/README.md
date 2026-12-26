# 图像特征提取

## 对照看两版 Canny

按[仓库首页的步骤](../README.md#run-the-examples)编译后，在仓库根目录用同一张图跑两次。

```sh
./build/canny image/stone.jpg build/canny.png
./build/canny --corrected image/stone.jpg build/corrected.png
```

| [原版](Canny%20Edge%20Detection.cpp) | [修正版](canny_steps.hpp) |
| --- | --- |
| ![原版边缘图](../docs/gallery/canny.png) | ![修正版边缘图](../docs/gallery/canny-corrected.png) |

[当时写的文章](https://blog.csdn.net/just_sort/article/details/85053157)对应左图。对照源码，先看高斯核的中心。原版取 `gaussCenter + 1`，核大小为 3 时权重最大的元素落在右下角。右图用 `GaussianBlur`，核的中心回到正中间。

再看非极大值抑制。原版的 `0 <= angle <= PI/4` 在 C++ 中先算左边，得到 0 或 1，再跟 `PI/4` 比。修正版的 `suppress` 用两个 Sobel 分量选方向，把结果写到单独的 `peaks` 里。若沿梯度方向的三个幅值依次是 `3, 7, 7`，中间的 7 会保留。换成 `7, 7, 3`，中间的 7 就被抑制了。比较时一边用 `>`，另一边用 `>=`，这样两格宽的平顶只留一格。

最后看 `link`。在[测试用例](../examples/gallery/check_canny.cpp)里，一个强点后面斜着连了四个弱点，另外还有一个孤立的弱点。原版只在每个弱点周围的 3 × 3 邻域里找强点。修正版会把刚连上的弱点也放进队列，沿对角线一直走到第四个弱点，最后一共留下五个点。想单独跑这个测试，可以执行

```sh
./build/check_canny
```

## 其他例子

这些文件没有加入上面的 CMake 工程。带 `main` 的例子使用窗口显示结果，先把 `imread` 里的路径改成自己的图片。相对路径从程序运行时的工作目录算起。

| 源码 | 读代码时可以试什么 | 文章或图片 |
| --- | --- | --- |
| [Sobel](Sobel%20Edge%20Detection.cpp) | 把 `getSmmoothKernel` 和 `getDiffKernel` 生成的一维核写出来，交换平滑和差分的方向，比较 X、Y 两张结果图。 | [Sobel 算子](https://blog.csdn.net/just_sort/article/details/85015054) |
| [Harris](Harris%20Corner%20Detection.cpp) | 对照 `harrisResponse` 和 `MaxLocalValue`。后者用 `(i, j)` 访问第 i 行、第 j 列，画圆时也传了 `Point(i, j)`。若标记位置不对，试试按横纵坐标写成 `Point(j, i)`。 | [Harris 角点](https://blog.csdn.net/just_sort/article/details/85302341) |
| [分水岭](WaterSegment.cpp) | 对比 `watershed` 调用前后的 `marks`，看初始轮廓标记怎样扩展到整片区域。 | [分水岭分割](https://blog.csdn.net/just_sort/article/details/87376355) |
| [矩形检测](Rectangle%20Object%20Detection.cpp) | 把旧的 Windows 路径换成右边的图片路径，观察面积、凸性和夹角余弦各筛掉哪些四边形。 | [示例图](../image/2stickies.jpg) |

下面几份源码只给出了函数。

- [Marr 边缘检测](Marr%20Edge%20Detection.cpp) 用灰度图做卷积，再沿四个方向找过零点。核直径要取奇数。[原文](https://blog.csdn.net/just_sort/article/details/88710341)
- [肤色检测](Skin%20Color%20Detection.cpp) 的两个函数分别按 RGB 和 YCbCr 设阈值。[原文](https://blog.csdn.net/just_sort/article/details/93134960)
- [二次多项式混合模型](Skin%20color%20detection%20based%20on%20quadratic%20polynomial%20mixture%20model.cpp) 和上一份代码都有 `SkinDetection(Mat src)`，放进同一工程前要区分函数名。[原文](https://blog.csdn.net/just_sort/article/details/93191273)
