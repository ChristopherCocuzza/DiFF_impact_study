import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True
# Sample data
data = pd.read_excel('./baseline/sim/simulate-p-5.xlsx')
data1 = pd.read_excel('./baseline/sim/simulate-p-10.xlsx')
data2 = pd.read_excel('./baseline/sim/simulate-p-18.xlsx')
data = data.to_dict(orient='list')
data1 = data1.to_dict(orient='list')
data2 = data2.to_dict(orient='list')
v=0.3
l=[j>v for j in data['x']]
l1=[j>v for j in data1['x']]
l2=[j>v for j in data2['x']]
data['stat_u'] = [data['stat_u'][j] for j in range(len(data['stat_u'])) if l[j]]
data['value'] = [data['value'][j] for j in range(len(data['value'])) if l[j]]
data1['stat_u'] = [data1['stat_u'][j] for j in range(len(data1['stat_u'])) if l1[j]]
data1['value'] = [data1['value'][j] for j in range(len(data1['value'])) if l1[j]]
data2['stat_u'] = [data2['stat_u'][j] for j in range(len(data2['stat_u'])) if l2[j]]
data2['value'] = [data2['value'][j] for j in range(len(data2['value'])) if l2[j]]
data = abs(100*np.array(data['stat_u'])/np.array(data['value']))
data1 = abs(100*np.array(data1['stat_u'])/np.array(data1['value']))
data2 = abs(100*np.array(data2['stat_u'])/np.array(data2['value']))
print(len(data)+len(data1)+len(data2))
# Define bin edges
n=50
bins = [i for i in range(n)]+[np.inf]
bins1 = [(bins[i]+bins[i+1])/2 for i in range(len(bins)-2)]+[n+0.5]
count= np.zeros(n)
count1= np.zeros(n)
count2= np.zeros(n)
for i in range(n):
    for j in data:
        if j>=bins[i] and j<bins[i+1]:
            count[i]+=1
    for j in data1:
        if j>=bins[i] and j<bins[i+1]:
            count1[i]+=1
    for j in data2:
        if j>=bins[i] and j<bins[i+1]:
            count2[i]+=1
# Create histogram
py.bar(bins1,count,width=1,color='green',edgecolor='black',label=2113,zorder=1,alpha=0.7)
py.bar(bins1,count1,width=1,color='blue',edgecolor='black',label=2114,zorder=2,alpha=0.5)
py.bar(bins1,count2,width=1,color='red',edgecolor='black',label=2115,zorder=3,alpha=0.2)
py.legend()

# Add labels and title
py.xlabel(r'\boldmath{$stat\_u/A_{{UT}}(\%)$}', fontsize=15)
py.ylabel(r'\textbf{number of datapoints}', fontsize=15)
py.ylim(0,100)
# Show plot
py.savefig('./baseline/gallery/hist.png')
