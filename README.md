# Classical image processing in C++

OpenCV implementations and reading notes on image correction, filtering and feature extraction. Start with an image pair and follow it into the code.

## Three examples

| Algorithm | Input | Output |
| --- | --- | --- |
| **Gamma correction**<br>Raise each channel through a 256-entry lookup table. [C++ and derivation](Correction%20algorithm/GammaCorrection.cpp) | <img src="image/stone.jpg" alt="Original stone pavement" width="200"> | <img src="docs/gallery/gamma.png" alt="The same pavement brightened with gamma 3.33" width="200"> |
| **Canny edges**<br>Follow the gradient, non-maximum suppression and two thresholds. [C++](Feature%20Extraction/Canny%20Edge%20Detection.cpp) · [Walkthrough](https://blog.csdn.net/just_sort/article/details/85053157) | <img src="image/stone.jpg" alt="Original stone pavement" width="200"> | <img src="docs/gallery/canny.png" alt="Binary edge map from the archived Canny implementation" width="200"> |
| **Harris corners**<br>Follow the gradient products, response and local maxima. [C++](Feature%20Extraction/Harris%20Corner%20Detection.cpp) · [Original illustrated experiment](https://blog.csdn.net/just_sort/article/details/85302341) | <img src="https://i-blog.csdnimg.cn/blog_migrate/0597d8900147fd9f19f0f9397af8da48.jpeg" alt="Original input from the Harris walkthrough" width="200"> | <img src="https://i-blog.csdnimg.cn/blog_migrate/3e7b192f5d97b6d88975118931f9c075.jpeg" alt="Black corner markers in the walkthrough's published result" width="200"> |

The first two rows use the repository's own 400 × 300 [stone image](image/stone.jpg). The PNGs were made by compiling the archived functions with OpenCV 3.4.20. Gamma uses the exponent `1 / 3.33`. Canny receives grayscale input and arguments `3, 0.8, 0.5`. The Harris pair is linked from the original author's walkthrough, which identifies its input and output.

## Reproduce the first two images

From the repository root, with CMake, a C++ compiler and OpenCV development libraries installed:

```sh
cmake -S examples/gallery -B build
cmake --build build --parallel
./build/gamma image/stone.jpg build/gamma.png
./build/canny image/stone.jpg build/canny.png
ctest --test-dir build --output-on-failure
```

The binaries accept an input and output path and run without a display. CTest reads both PNGs back and compares their dimensions, type and every channel value against the gallery.

## Where the Canny implementations differ

The original program remains the default so its published output can still be reproduced. Run the second path with the same input after building the examples above.

```sh
./build/canny --corrected image/stone.jpg build/corrected.png
```

| Archived path | Corrected teaching example |
| --- | --- |
| ![Archived Canny edges](docs/gallery/canny.png) | ![Edges after directional suppression and propagation](docs/gallery/canny-corrected.png) |
| 36,053 edge pixels | 21,503 edge pixels |

These counts come from OpenCV 3.4.20 on the 400 × 300 stone image. The two paths use different threshold populations. The counts describe their outputs and give no accuracy ranking without labeled edges.

- **Direction.** The [archived loop](Feature%20Extraction/Canny%20Edge%20Detection.cpp) evaluates chained comparisons such as `0 <= angle <= PI/4` left to right in C++. That compares a boolean with an angle. The [corrected example](Feature%20Extraction/canny_steps.hpp) compares the absolute Sobel components using the tangent of 22.5°, and uses the sign of their product to choose between the two diagonals. It reads both neighbors from an immutable magnitude image.
- **Thresholds.** Resizing a 2D gradient image into a single column resamples the image. The corrected path gathers each positive peak once, selects the value at zero-based rank `floor(0.8 × (count − 1))`, and uses half that value as the low threshold. A flat image has no positive peaks and produces an empty edge map.
- **Hysteresis.** A queue grows each strong edge through eight-connected weak peaks. In the [synthetic test](examples/gallery/check_canny.cpp), a strong pixel reaches four weak pixels along a diagonal. A separate weak peak remains off. The tests also check horizontal and vertical steps, tied magnitudes and both diagonal directions.

The corrected example uses a centered 3 × 3 Gaussian, four direction bins and a one-pixel output border. [OpenCV’s Canny walkthrough](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html) describes the stages.

## Browse the implementations

[Correction](Correction%20algorithm/) · [Feature extraction](Feature%20Extraction/) · [Filtering](Image%20Filtering/) · [Interpolation](Image%20Interpolation/) · [Color spaces](Color%20Space%20Conversion/) · [Algorithm optimization](Algorithm%20optimization/) · [Photo effects](PhotoShop%20Algorithm/)

This historical collection preserves the original experiments and source references.
