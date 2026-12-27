# CNN Image Classification and Streamlit Application

This project has two parts in a single Python file:

- **Part A:** a Convolutional Neural Network (CNN) that recognises handwritten digits (MNIST dataset).
- **Part B:** a Streamlit app that calculates student marks, percentage and grade.

## Dataset
MNIST: 60,000 training and 10,000 test images, 28 x 28 grayscale, digits 0 to 9. It is downloaded automatically by Keras.

## Model
Two convolution layers (32 and 64 filters) with max pooling, dropout (0.5) and a softmax output layer. Trained for 8 epochs with the Adam optimiser.

## Results
| Metric | Value |
|---|---|
| Test accuracy | 98.96% |
| Test loss | 0.030 |
| Wrong predictions | 104 of 10,000 |

Results may differ slightly between computers.

## App features
- Inputs: student name and marks in five subjects
- Outputs: total, percentage, grade, pass or fail message and a bar chart
- Shows an error for an empty name or invalid marks

## How to run
```
pip install tensorflow streamlit matplotlib numpy
python Chinmaya_SD_CNN_Streamlit_Project.py
streamlit run Chinmaya_SD_CNN_Streamlit_Project.py
```
The second command trains the model and saves the charts. The third opens the app.

## Author
Chinmaya SD
