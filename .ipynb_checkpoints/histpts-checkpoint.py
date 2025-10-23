import matplotlib.pyplot as py
import numpy as np
import pandas as pd

# Sample data
data = pd.read_excel('./baseline/sim/simulate-p-5.xlsx')
data1 = pd.read_excel('./baseline/sim/simulate-p-10.xlsx')
data2 = pd.read_excel('./baseline/sim/simulate-p-18.xlsx')
data = data.to_dict(orient='list')
X = data['x']
X1 = data1['x']
X2 = data2['x']
# Define bin edges
bins = [i/10  for i in range(10)]+[np.inf]
count= np.zeros(10)
for i in range(10):
    for j in X:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
    for j in X1:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
    for j in X2:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
# Create histogram
py.stairs(count,bins)

# Add labels and title
py.xlabel('x')
py.ylabel('number of datapoints')
py.ylim(0,8000)
# Show plot
py.savefig('./baseline/gallery/histpts.png')
