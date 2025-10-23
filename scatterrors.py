import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True


data = pd.read_excel('./baseline/sim/simulate-p-5.xlsx')
data1 = pd.read_excel('./baseline/sim/simulate-p-10.xlsx')
data2 = pd.read_excel('./baseline/sim/simulate-p-18.xlsx')
data = data.to_dict(orient='list')
data1 = data1.to_dict(orient='list')
data2 = data2.to_dict(orient='list')
X = data['x']
stat = np.array(data['stat_u'])
syst = np.array(data['syst_c'])
err = np.sqrt(stat**2+syst**2)
X1 = data1['x']
stat1 = np.array(data1['stat_u'])
syst1 = np.array(data1['syst_c'])
err1 = np.sqrt(stat1**2+syst1**2)
X2 = data2['x']
stat2 = np.array(data2['stat_u'])
syst2 = np.array(data2['syst_c'])
err2 = np.sqrt(stat2**2+syst2**2)

print(len(X))
print(len(stat1))
py.scatter(X,stat,color='blue',s=5, label = '5x41')
py.scatter(X1,stat1,color='red',s=5, label = '10x100')
py.scatter(X2,stat2,color='green',s=5,label = '18x275')
py.legend()
py.xlabel(r'$\mathbf{x}$')
py.semilogx()
py.semilogy()
py.ylabel(r'$\mathbf{\sqrt{\sigma_{stat}^2+\sigma_{syst}^2}}$')
py.ylim(1e-4,1e5)
py.xlim(1e-5,1)
py.savefig('./baseline/gallery/scatterr.png')
