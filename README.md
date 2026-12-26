# Classical image processing in C++

These are my C++ experiments with OpenCV. I used the same [400 × 300 photo](image/stone.jpg) for gamma correction and both versions of Canny. All three examples run without a display.

中文笔记 · [图像校正](Correction%20algorithm/) · [边缘与角点检测](Feature%20Extraction/)

| Input | [Gamma correction](Correction%20algorithm/GammaCorrection.cpp) |
| --- | --- |
| <img src="image/stone.jpg" alt="Stone pavement" width="320"> | <img src="docs/gallery/gamma.png" alt="Pavement after Gamma correction" width="320"> |

The gamma example applies a 256-entry lookup table to each color channel. With the exponent `1 / 3.33`, an input of 200 maps to 237. Even a zero maps to 39 because the [formula](Correction%20algorithm/README.md) adds half a level before taking the power.

| [Original Canny](Feature%20Extraction/Canny%20Edge%20Detection.cpp) | [Canny with directional suppression and edge linking](Feature%20Extraction/canny_steps.hpp) |
| --- | --- |
| <img src="docs/gallery/canny.png" alt="Original edge map" width="320"> | <img src="docs/gallery/canny-corrected.png" alt="Edge map with the corrected detector" width="320"> |
| 36,053 edge pixels | 21,503 edge pixels |

## Run the examples

You need CMake 3.16 or later, a C++11 compiler and OpenCV development files for `core`, `imgproc` and `imgcodecs`. The [Ubuntu workflow](.github/workflows/gallery.yml) uses `libopencv-dev`. Run these commands from the repository root.

```sh
cmake -S examples/gallery -B build
cmake --build build --parallel
(cd build && ctest --output-on-failure)
```

The [seven tests](examples/gallery/CMakeLists.txt) generate `build/gamma.png`, `build/canny.png` and `build/corrected.png`, compare each with its [reference PNG](docs/gallery/), and check Canny on small synthetic images. The [comparison](examples/gallery/compare_pixels.cpp) checks size, type and every decoded channel value.

On December 26, 2026, all seven tests passed on macOS arm64 with OpenCV 4.11.0 built without HighGUI. Running `ctest -V` in `build/` printed `400 x 300, max channel difference 0` for all three comparisons against the OpenCV 3.4.20 reference images.

To try another photo, substitute its path for `image/stone.jpg` below. These commands assume a single-configuration build such as Make or Ninja.

```sh
./build/gamma image/stone.jpg build/gamma.png
./build/canny image/stone.jpg build/canny.png
./build/canny --corrected image/stone.jpg build/corrected.png
```

Pass both paths even if you have HighGUI installed. With no arguments the old windowed demos look for `../tmp.jpg` and `../lena.jpg`, which aren't in this repository.

## What changed in Canny?

For the two grayscale reference maps `a` and `b`, `cv::countNonZero(a & b)` gives 10,661 shared edge pixels. Another 25,392 positions are white only in the original and 10,842 only in the corrected version. Without labeled edges these counts can’t tell us which map is more accurate.

Both commands convert the color image to grayscale. The default keeps the original call `CannyEdgeDetection(gray, 3, 0.8, 0.5)` described in the [walkthrough](https://blog.csdn.net/just_sort/article/details/85053157). The `--corrected` path starts with a centered 3 × 3 Gaussian and computes the two Sobel derivatives.

- In C++, `0 <= angle <= PI/4` compares a Boolean with `PI/4`. The corrected code compares the absolute Sobel components using the tangent of 22.5°. The sign of `dx * dy` distinguishes the two diagonal directions. Suppression reads both neighbors from the original magnitude image and leaves a one-pixel black border.
- The original uses `resize` to make a single column, which resamples the gradients. The new code collects positive peaks after suppression. For `n` peaks, the high threshold is the value at zero-based rank `floor(0.8 × (n − 1))` in ascending order. The low threshold is half that value. With no peaks the result is all black.
- A weak peak can be several pixels away from a strong one. The [diagonal test](examples/gallery/check_canny.cpp) puts four weak peaks in a chain and one off to the side. The queue follows eight-connected neighbors to the end of the chain and leaves the isolated peak black.

The [OpenCV tutorial](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html) illustrates the four gradient directions. The synthetic tests also cover horizontal and vertical steps, tied magnitudes and both diagonals.

## Harris corners

| Input from the original experiment | Detected corners |
| --- | --- |
| <img src="https://i-blog.csdnimg.cn/blog_migrate/0597d8900147fd9f19f0f9397af8da48.jpeg" alt="Input from the Harris walkthrough" width="200"> | <img src="https://i-blog.csdnimg.cn/blog_migrate/3e7b192f5d97b6d88975118931f9c075.jpeg" alt="Black corner markers in the published result" width="200"> |

Both images come from the [original Harris article](https://blog.csdn.net/just_sort/article/details/85302341). The [standalone source](Feature%20Extraction/Harris%20Corner%20Detection.cpp) computes the response in `harrisResponse` and marks local maxima in `MaxLocalValue`. It expects `../lena.jpg` and a display. The gallery build skips this demo.

## More experiments

[Filtering](Image%20Filtering/) · [Interpolation](Image%20Interpolation/) · [Color spaces](Color%20Space%20Conversion/) · [Algorithm optimization](Algorithm%20optimization/) · [Photo effects](PhotoShop%20Algorithm/) · [License plate recognition](License%20Plate%20Recognition%20System/)
