# PDO-Prediction
A research based implementation of a Long Short-Term Memory (LSTM) network to predict the Pacific Decadal Oscillation (PDO) index. This small side-project demonstrates uses Recurrent Neural Networks (RNNs) on high-dimensional, longitudinal oceanic data.


## What it do
The Pacific Decadal Oscillation (PDO) is a long-term ocean-atmosphere climate variability. Because the PDO index is non-stationary and exhibits long-range temporal dependencies, traditional linear models often fail to capture its complexity. Hence, why I chose to work with LSTM

This project uses PyTorch to build a deep learning pipeline that learns from 100 years of historical climate data to forecast future oceanic states.

## Maths behind it
The core of this project is a multi-layer Long Short-Term Memory (LSTM) network. Normal feed-forward networks struggle with Vanishing Gradient Problem (where they forget the correlations between far away points), LSTMs are designed to mitigate this during backpropagation through time (BPTT). I used Adam Optimizer for this project.

### Loss Function

```math
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
```

## Dataset Used
PDO Data (1900 - 2000) from:
1. NOAA NOAA (Physical Sciences Laboratory)
2. University of Washington (JISAO)

# Install / Run
0. Install Python
1. Install dependencies:
- Torch -> `pip install torch`
- Matplotlib -> `pip install matplotlib`
2. Download the main script `PDOPrediction.py` and the data file `PDO_data.py`
3. Run `PDOPRediction.py`

# Images
<img width="1115" height="628" alt="image" src="https://github.com/user-attachments/assets/6edffb62-9683-4648-9d77-3309249530b2" />

### Notes
I made this for a small school project
