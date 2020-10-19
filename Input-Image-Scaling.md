**Problem:** the input images are of different size, even across a single view <br>

Original input: <br>
![og](uploads/3f04163a1f40b84c8f3204091965bf21/og.PNG)

Instead of cropping the images and losing important information, we implement a scaler with different interpolation methodsto scale the input to the same size.<br>
**Scikit-Image resize:** <br>
performs interpolation to up-size or down-size images <br>
[documentation](https://scikit-image.org/docs/dev/api/skimage.transform.html#skimage.transform.resize)<br>
**OpenCV resize:**<br>
resizes image with interpolation <br>
[documentation](https://docs.opencv.org/2.4/modules/imgproc/doc/geometric_transformations.html)<br>
Although we have implemented the same functionality with the OpenCV framework we will only resize using Scikit-Image. The images are read as numpy arrays and Scikit-Image relies on Scipy and Numpy algorithms which are highly optimized for handling this kind of data. This will be especially important later when we deal with higher resolutions and more data.

Below are examples of how the different scalers resize the input image to 512x512: <br>
![l_nn_512](uploads/f641859c1df908ce55a39c9260127fab/l_nn_512.png)
![l_li_512](uploads/8b6e0adf3642a49b639f712d3d749c32/l_li_512.png)

![l_quad_512](uploads/29a7a7d0b33430b4e543cdef3c8a47de/l_quad_512.png)
![l_cubic_512](uploads/edb0440c86cd56da78e50e15d1974b77/l_cubic_512.png)


![f_nn_512](uploads/752a420fad6ab2fd10945608b887fcfe/f_nn_512.png)
![f_li_512](uploads/3a8d05c020107d705d1baecd167fd754/f_li_512.png)

![f_quad_512](uploads/40f7071a42c2023cbae67212df7419f9/f_quad_512.png)
![f_cubic_512](uploads/a4658517ce55d9b8a825c71621869657/f_cubic_512.png)

### Usage
The module is implemented such that we can vary the size of the resized output. [This paper](https://arxiv.org/pdf/1905.06362.pdf) suggests an output size of either 256x256 or 512x512. <br>
We can try out the different interpolation methods and compare, but for a start we can use only bilinear interpolation, as stated in the paper. 
