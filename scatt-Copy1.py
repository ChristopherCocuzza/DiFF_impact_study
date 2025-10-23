import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True


data = pd.read_csv('./dihadron_IFF_24.05.0_4d.csv')
data = data.to_dict(orient='list')
c=0
for i in data['N_18x275']:
    if i!= 0:
        c+=1
    
print(c)


data1 = pd.read_csv('./dihadron_IFF_23.11.0_4d.csv')
data1 = data1.to_dict(orient='list')
c=0
for i in data1['N_5x41']:
    if i!= 0:
        c+=1
    
print(c)

for i in range(10000):
    if data['N_5x41'][i]!=data1['N_5x41'][i] and data['N_5x41'][i] == 0:
        print(data1['N_5x41'][i])
        print(i)