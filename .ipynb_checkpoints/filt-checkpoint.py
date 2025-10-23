import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True
# Sample data
data = pd.read_excel('./baseline/sim/simulate-p-5.xlsx')
data1 = pd.read_excel('./baseline/sim/simulate-p-10.xlsx')
data2 = pd.read_excel('./baseline/sim/simulate-p-18.xlsx')
data['ratio'] = data['stat_u']/data['stdev']
data1['ratio'] = data1['stat_u']/data1['stdev']
data2['ratio'] = data2['stat_u']/data2['stdev']
data = data[data['ratio']<2]
data1 = data1[data1['ratio']<2]
data2 = data2[data2['ratio']<2]
data.to_excel('./baseline-2/sim/simulate-p-5.xlsx', index=False)
data1.to_excel('./baseline-2/sim/simulate-p-10.xlsx', index=False)
data2.to_excel('./baseline-2/sim/simulate-p-18.xlsx', index=False)