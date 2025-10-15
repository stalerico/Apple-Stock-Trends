#libraries used
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn #nn layers and losses
import numpy as np



# p.s: all comments are my own for my own reference and knowledge.



df = yf.download("AAPL", start="2020-01-01", end="2024-01-01", auto_adjust=False)
# print(df.head())

#creating my features for the model
df["Close_moving_avg10"] = df["Close"].rolling(window=10).mean() #smooth noise with a 10 day moving average
df["Close_Std_avg10"]= df['Close'].rolling(window=10).std() #smooths with a 10 day window for standard deviation.
df['Close_lag1'] = df['Close'].shift(1) #creates a column for past data 1 day behind
df['Close_lag2'] = df['Close'].shift(2) #creates a column for past data 2 days behind

df = df.dropna() #dropping the first 9 days to account for the moving average and other missing data

if df.empty:    #error handling just incase .dropna() gets rid of all values and features werent properly defined.
    raise ValueError("DataFrame is empty")

scaler = MinMaxScaler()
cols_to_scale = ['Open','High','Low','Close','Volume',
                 'Close_moving_avg10','Close_Std_avg10','Close_lag1','Close_lag2']
df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale]) #scaling to values btw 0 and 1 to help normalize training

print(df.head())

plt.figure(figsize=(12,6)) # plotting the graph of closing price and 10 day moving average on time series graph
plt.plot(df.index, df['Close'], label="Close Price")
plt.plot(df.index, df['Close_moving_avg10'], label="10 Day MA")
plt.xlabel("Date")
plt.ylabel("Scaled Price")
plt.title("AAPL Closing Price & 10-Day Moving Average")
plt.legend()
plt.show()


#converts 2d array of rows into supervised training examples.
class StockDataset(Dataset): # subclassing pytorch's Dataset interface so DataLoader can iterate
    def __init__(self, data, seq_length=10): #data expected as np array, seq_length is how many timesteps (days) the model looks back.
        self.data = data #attributes
        self.seq_length = seq_length
        self.x = [] #building lists of sequences and labels before conversion
        self.y = []
        for i in range(len(data) - seq_length): #loops through the data
            self.x.append(data[i:i+seq_length]) #appends slice of 10-day sequence
            self.y.append(data[i+seq_length, 3]) #appends close value on the day right after 10 day sequence
        self.x = torch.tensor(np.array(self.x), dtype=torch.float32) #convert to np arr, then tensor
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32).unsqueeze(1) #unsqueeze shapes so matches the model output shape.

    
    def __len__(self): #dataset length
        return len(self.x)
    
    def __getitem__(self, idx): #picks a batch size x,y pair for dataloader
        return self.x[idx], self.y[idx]

feature_cols = ['Open','High','Low','Close','Volume','Close_moving_avg10','Close_Std_avg10','Close_lag1','Close_lag2']
data_array = df[feature_cols].values #raw rows

seq_length = 10 #to change if needed later on
dataset = StockDataset(data_array, seq_length=seq_length) #creating sliding window dataset (above)

train_size = int(len(dataset) * 0.8) #sizes 80% of the sequences are used for training (can be changed later possibly)
test_size = len(dataset) - train_size  #the other 20% used for testing

train_data = data_array[:train_size + seq_length] #actual training data
test_data = data_array[train_size:] #testing data

#fixed previous code to prevent data leakage/overlap and redid slicing
n_rows = data_array.shape[0]
n_sequences = n_rows - seq_length
train_seq = int(n_sequences * 0.8) #sizing training data
train_raw_end = train_seq + seq_length

train_data = data_array[:train_raw_end] #training data array
test_data  = data_array[train_raw_end:] #testing data array

train_dataset = StockDataset(train_data, seq_length=seq_length) #training dataset
test_dataset = StockDataset(test_data, seq_length=seq_length) #testing dataset

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=False) #uses batch size of 16 sequences in order (since its a time series)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False) #can change batch size btw 8-32


class StockLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=50, num_layers=2, output_size=1):
        super(StockLSTM, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x): #forward pass
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :]) #chooses hidden state at last times step
        return out

input_size = len(feature_cols)
model = StockLSTM(input_size)

criterion = nn.MSELoss() #for regression
optimizer = torch.optim.Adam(model.parameters(), lr=0.001) #optimizer 

num_epochs = 500 #can change too

for epoch in range(num_epochs): #training the model iterating through num of epochs
    model.train() #sets training mode
    for x_batch, y_batch in train_loader:
        optimizer.zero_grad() #clears gradients from prev loop/batch
        outputs = model(x_batch) #forward pass
        loss = criterion(outputs, y_batch)
        loss.backward() #computes gradients
        optimizer.step() #updates
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.6f}") #prints the last batch loss of the epoch


model.eval() #evaluation mode
preds = []
actuals = []

with torch.no_grad(): #stops gradient computation
    for x_batch, y_batch in test_loader: #collects batches of tensors in lists
        output = model(x_batch)
        preds.append(output)
        actuals.append(y_batch)

#concatenates+converts to numpy
preds = torch.cat(preds).numpy()
actuals = torch.cat(actuals).numpy()

#-->1d array
preds = np.concatenate(preds).ravel() 
actuals = np.concatenate(actuals).ravel()


#plot results
plt.figure(figsize=(14,6))
plt.plot(actuals, label='Actual Close Price', color='blue')
plt.plot(preds, label='Predicted Close Price', color='red', alpha=0.7)
plt.title("AAPL Closing Price Prediction")
plt.xlabel("Time Step")
plt.ylabel("Scaled Price")
plt.legend()
plt.show()