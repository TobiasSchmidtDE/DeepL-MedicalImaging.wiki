# CRM: Class-selective relevance mapping
[Website](https://github.com/sivaramakrishnan-rajaraman/Detection-and-visualization-of-abnormality-in-chest-radiographs-using-modality-specific-CNNs), [Paper](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7083159/)

Class-selective relevance mapping can be used to visualize the learned behavior of the individual models and their ensembles. It localizes discriminative regions of interest (ROIs) and offers an improved explanation of model predictions. 

The algorithm measures the contributions of both positive and negative spatial elements in the feature maps in the deepest convolutional layer of the network. A prediction score S_c is calculated at each node c in the output layer.
Then the spatial element at (l, m) is substracted to obtain the prediction score Sc(l, m). 

The CRM is defined as a linear sum of incremental MSE between Sc and Sc(l, m).

### Code
The implementation of the CRM can be found [here](https://git.veios.cloud/idp1-radio/idp-radio-1/-/blob/master/src/utils/crm.py) the two methods `generate_crm_combined` and `generate_crm_class` implement the functionality described above.

### Demo application
The demo application allows tho test the visualizations interactively, it's description can be found [here](https://git.veios.cloud/idp1-radio/idp-radio-1/-/wikis/Demo%20Application)

### On our model
Over all classes
![general](uploads/cb3730d266be9892006ae5db2f4d2dda/general.png)



# Grad Cam: Gradient-weighted Class Activation Mapping
[Website](http://gradcam.cloudcv.org/), [Paper](https://arxiv.org/abs/1610.02391)

- a technique for making Convolutional Neural Network based models more transparent by visualizing regions that are "important" for predictions 
- Gradient-weighted Class Activation Mapping (Grad-CAM): uses the class-specific gradient information flowing into the final convolutional layer of a CNN to produce a coarse localization map of the important regions in the image. 
- Requires no re-training and is broadly applicable to any CNN-based architectures. 

![gradcam](uploads/e81624740477ca49398c112da779278b/gradcam.jpg)

## Guided Grad Cam
While Grad-CAM visualizations are class-discriminative and localize relevant image regions well, they lack the ability to show fine-grained importance like pixel-space gradient visualization methods). 
Guided Backpropagation and the Grad-CAM visualizations can be fused via a pointwise multiplication.
![gradcam](uploads/fdc6bc593893f7e48099e64ef18c0edd/gradcam.png)

[Original Source Code (pytorch)](https://github.com/ramprs/grad-cam)

[Keras version](https://github.com/eclique/keras-gradcam)

[Tensorflow](https://github.com/insikk/Grad-CAM-tensorflow) 

## Grad Cam on Our Model

Prediction: 0.75 Cardiomegaly


![Screenshot_from_2020-08-06_13-45-26](uploads/e5aeef7dffb6570677859fa17aa850af/Screenshot_from_2020-08-06_13-45-26.png)


# CNN Fixations - An unraveling approach to visualize the discriminative image regions
[Paper](https://arxiv.org/abs/1708.06670)

- Visualizes regions that are "important" for predictions, via unraveling the forward pass operation
- The method exploits feature dependencies across the layer hierarchy and uncovers the discriminative image locations that guide the network's predictions, these locations are named CNN-Fixations, loosely analogous to human eye fixations.
- Generic method that requires no architectural changes, additional training or gradient computation to compute the important image locations (CNN Fixations)

![sample_alexnet](uploads/cb8d906565bbc6e12838df00058cf550/sample_alexnet.png)

[Code](https://github.com/val-iisc/cnn-fixations)