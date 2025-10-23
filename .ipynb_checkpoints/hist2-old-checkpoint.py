import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True
# Sample data
data = pd.read_excel('./baseline/sim/simulate-p-5-old.xlsx')
data1 = pd.read_excel('./baseline/sim/simulate-p-10-old.xlsx')
data2 = pd.read_excel('./baseline/sim/simulate-p-18-old.xlsx')
data = data.to_dict(orient='list')
data = abs(100*np.array(data['stat_u'])/np.array(data['stdev']))
data1 = abs(100*np.array(data1['stat_u'])/np.array(data1['stdev']))
data2 = abs(100*np.array(data2['stat_u'])/np.array(data2['stdev']))
# Define bin edges
bins = [i * 100 for i in range(11)]+[1000]+[np.inf]
bins1 = [(bins[i]+bins[i+1])/2 for i in range(len(bins)-2)]+[1050]
count= np.zeros(12)
for i in range(12):
    for j in data:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
    for j in data1:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
    for j in data2:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
# Create histogram
py.bar(bins1,count,width=100,color='green',edgecolor='black')

# Add labels and title
py.xlabel(r'\boldmath{$stat\_u/stdev(\%)$}', fontsize=15)
py.ylabel(r'\textbf{number of datapoints}', fontsize=15)
py.ylim(0,8000)
# Show plot
py.savefig('./baseline/gallery/hist2-old.png')
