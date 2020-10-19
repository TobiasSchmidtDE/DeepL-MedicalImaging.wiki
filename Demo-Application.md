The demo application enables evaluating the predictions and visualizations of a single selected model or multiple models together.

# Functionality
## Sidebar
The sidebar allows the user to select whether to use a single model or an ensemble (predictions for the ensemble are averaged without weights) and to select the threshold for the bounding boxes. If the threshold is lower the bounding boxes and visualized areas will be larger and more general.

![Screenshot_from_2020-09-14_16-50-36](uploads/c7b44c89e6301979dfad090b59442c8a/Screenshot_from_2020-09-14_16-50-36.png)

## Main application
The user can select the model(s), that should be used for the prediction and then upload an image.

![Screenshot_from_2020-09-14_16-53-49](uploads/233277dde5df5f27e58cad5001f8bf1a/Screenshot_from_2020-09-14_16-53-49.png)

Once the image is selected the visualizations for the image with the selected models will be shown. Again the user can choose to customize the results by choosing the prediction threshold. All predictions under this threshold will the be ignored for the visualizations.
The type of visualization, class-based or combined, can be chosen to either show separate visualizations for each class, or to get a combined image for all classes.

![Screenshot_from_2020-09-14_16-55-52](uploads/d484ee109a65b2b9f37c7170026f0094/Screenshot_from_2020-09-14_16-55-52.png)

# Using the Application
The application can either be used on http://131.159.94.14:8501/ (only accessible using the University VPN), locally by installing the dependencies and running the application, or using docker (described in the [README](https://git.veios.cloud/idp1-radio/idp-radio-1/-/blob/master/README.md#run-the-demo-application))