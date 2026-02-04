'''
Reference websites used:
https://www.simplilearn.com/tutorials/artificial-intelligence-tutorial/lstm
https://en.wikipedia.org/wiki/Feedforward_neural_network
Data: 
    https://psl.noaa.gov/gcos_wgsp/Timeseries/PDO/
    http://research.jisao.washington.edu/pdo/PDO.latest
    https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/pdo.long.data

    Format: https://psl.noaa.gov/gcos_wgsp/Timeseries/standard/

'''

# Imports
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from PDO_data import L



# Training Data
data = torch.tensor(L, dtype=torch.float32)

# LSTM model [Long Short-Term Memory]
class ClimateLSTM(nn.Module):
    def __init__(self, input_size=12, hidden_size=50, num_layers=2, output_size=12): 
        super(ClimateLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # fully connected layer to map LSTM outputs to output size
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x):
        # Hidden State and Cell State
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # hidden state
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)  # cell state
        
        # Forward propagate
        out, _ = self.lstm(x, (h0, c0))
        
        # Latest output into fully connected layer
        out = self.fc(out[:, -1, :])
        return out

# Model, Loss Function, and Optimizer
model = ClimateLSTM()
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Sequenceing
def create_sequences(data, seq_length):
    xs = []
    ys = []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]    # Sequence of years
        y = data[i+seq_length]      # Next year’s data (target)
        xs.append(x)
        ys.append(y)
    return torch.stack(xs), torch.stack(ys)

# Training loop
def train(epochs, X, y, show):
    for epoch in range(epochs):
        optimizer.zero_grad()
        predictions = model(X)
        loss = loss_fn(predictions, y)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 10 == 0 and show:     # Every 10 epochs
            print(f'Epoch {epoch+1}/{epochs}, Loss: {loss.item()}')

def predict(yr, X):
    with torch.no_grad():
        future_prediction = model(X[yr].unsqueeze(0))
        print(f"Predicted PDO Data\n{future_prediction.tolist()[0]}")
        return future_prediction

def grapher(opt, future_prediction, year, actual_values=None):
    if opt == 'M' or opt == 'Yes':
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        predicted_values = future_prediction.squeeze(0).tolist()
        if __name__ == '__main__':
            actual_values = eval(input("Enter actual PDO data in list format\n/> "))

        # Line Graph
        plt.plot(months, actual_values, label='Actual Values', color='blue', marker='o', linestyle='-') # type: ignore
        plt.plot(months, predicted_values, label='Predicted Values', color='red', marker='x', linestyle='--')

        plt.xlabel("Months")
        plt.ylabel("Values")
        plt.title(f"Predicted vs Actual Climate Data for {year}")

        plt.legend()

        plt.grid(True)
        plt.show()

# Run the file independently
if __name__ == '__main__':

    print(
    f'''
    ——————————————————————Pacific Decadal Oscillation——————————————————————
    Welcome to the Pacific Decadal Oscillation (PDO) Prediction Interface.

    This program uses the dataset from 1900 till 2000 to predict upcoming 
    year's PDO Values.
    ''')
    while True:
        print(
        f'''
        [P]redict Future PDO Value
        [M]easure deviation from actual value
        [I]nfo
        [Q]uit
        ''')
        opt = input("/> ").upper()
        if opt == 'P' or opt == 'M':
            year = int(input("Enter Year (Above 2000)\n/> "))
            yr = 2000 - year
            print("————Configurations————")
            show = eval(input("Show Loss Function? [True/False]\n/> "))
            seq_length = eval(input("Sequence Length (A value around 50 is optimal)\n/> "))
            epochs = eval(input("Epochs (A value around 10000 is optimal)\n/> "))
            print("Processing...\n\n")
            X, y = create_sequences(data, seq_length)
            train(epochs, X, y, show)
        
            # Prediction
            future_prediction = predict(yr, X)
        
            grapher(opt, future_prediction, year)
            input()
        elif opt == 'I':
            print(f'''
            ————————————Pacific Decadal Oscillation (PDO)—————————————

            The Pacific Decadal Oscillation is a long-term oceanic phenomenon
            characterized by alternating warm and cool sea surface temperatures
            in the Pacific Ocean. It shifts between positive (warm) and negative
            (cool) phases, influencing global climate patterns.

            During a "warm", or "positive", phase, the west Pacific becomes cooler 
            and part of the eastern ocean warms; during a "cool", or "negative", phase, 
            the opposite pattern occurs.

            Understanding and predicting the PDO is crucial for assessing the
            future impacts of climate change, including temperature shifts,
            altered weather patterns, and their potential environmental impacts.

            This program uses historical PDO data from 1900 to 2000 to predict
            future values. By analyzing past trends with machine learning, it
            aims to offer insights into possible future deviations.
            ''')
            input()
        elif opt == 'Q':
            exit()

#  [0.44, 0.81, 1.36, 1.03, 1.86, 1.17, 0.66, 0.25, -0.46, -1.32, -1.50, 0.20] -- 2005
