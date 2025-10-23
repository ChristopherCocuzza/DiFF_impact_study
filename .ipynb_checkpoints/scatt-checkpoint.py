import matplotlib.pyplot as py
import numpy as np
import pandas as pd
py.rcParams['text.usetex'] = True


data = pd.read_excel('./dihadron_kinematics_5x41.xlsx')
data1 = pd.read_excel('./dihadron_kinematics_10x100.xlsx')
data2 = pd.read_excel('./dihadron_kinematics_18x275.xlsx')
data = data.to_dict(orient='list')
data1 = data1.to_dict(orient='list')
data2 = data2.to_dict(orient='list')
X = data['X']
Q2 = data['Q2']
X1 = data1['X']
Q21 = data1['Q2']
X2 = data2['X']
Q22 = data2['Q2']


py.scatter(X,Q2,color='red',s=5)
py.xlabel(r'$\mathbf{x}$')
py.semilogx()
py.semilogy()
py.ylabel(r'$\mathbf{Q^2(GeV^2)}$')
py.ylim(1,8000)
py.xlim(1e-5,1)
py.savefig('./baseline/gallery/scatt5.png')
py.clf()

py.scatter(X1,Q21,color='blue',s=5)
py.xlabel(r'$\mathbf{x}$')
py.semilogx()
py.semilogy()
py.ylabel(r'$\mathbf{Q^2(GeV^2)}$')
py.ylim(1,8000)
py.xlim(1e-5,1)
py.savefig('./baseline/gallery/scatt10.png')
py.clf()

py.scatter(X2,Q22,color='green',s=5)
py.xlabel(r'$\mathbf{x}$')
py.semilogx()
py.semilogy()
py.ylabel(r'$\mathbf{Q^2(GeV^2)}$')
py.ylim(1,8000)
py.xlim(1e-5,1)
py.savefig('./baseline/gallery/scatt18.png')
py.clf()

data = pd.read_excel('./dihadron_kinematics.xls')
data = data.to_dict(orient='list')
X = data['X']
Q2 = data['Q2']


py.scatter(X,Q2,s=5)

py.xlabel(r'$\mathbf{x}$')
py.ylabel(r'$\mathbf{Q^2(GeV^2)}$')
py.semilogx()
py.semilogy()
py.ylim(1,8000)
py.xlim(1e-5,1)
py.savefig('./baseline/gallery/scatt.png')