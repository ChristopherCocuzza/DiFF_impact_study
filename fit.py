import scipy
import numpy as np
import scipy.special as sc
from tools.tools import load
import matplotlib.pylab as plt
import pylab as py


def M(a,b,c,d):
    return sc.beta(a+1,b+1) +c*sc.beta(a+3/2,b+1)+d*sc.beta(a+2,b+1)


def get_xh1(x,params):
    N=params[0]
    a=params[1]
    b=params[2]
    c=params[3]
    d=params[4]
    return (N/M(a,b,c,d))*(x**(a+1))*((1-x)**b)*(1+c*np.sqrt(x)+d*x)


nrep=350
filename='/w/jam-sciwork18/yorgosaw/DiFF_impact_study/baseline/data/tpdf-Q2=4.00000.dat'
data=load(filename)
X=data['X']
mean = np.mean(data['XF']['uv'],axis=0)
mean1 = mean

error = 0.1*np.ones(len(X))
error1 = 0.00001*np.ones(len(X))



meanshuff = mean
meanshuff1 = mean1
def res(params):
    return np.sqrt(((get_xh1(X,params)-meanshuff)/error)**2+((get_xh1(X,params)-meanshuff1)/error1)**2)

guess=0.1*np.ones(5)

pred=[]

fit=[]

for rep in range(nrep):
    if rep>0:
        meanshuff = np.random.normal(meanshuff, error, len(X))
        meanshuff1 = np.random.normal(meanshuff1, error1, len(X))
    fit.append(scipy.optimize.least_squares(res,guess,ftol=1e-10,gtol=1e-4))
    print('chi2/npts = '+str(2*fit[rep]['cost']/len(X)))
    pred.append(np.array([get_xh1(x,fit[rep]['x']) for x in X]))
    meanshuff = mean
    meanshuff1 = mean1

pred = np.array(pred)

plt.fill_between(X, mean-error, mean+error, color='blue', label='mean')
plt.plot(X, mean1, color='green', label='mean1')
plt.plot(X, mean1-error1, color='green',linestyle='dashed')
plt.plot(X, mean1+error1, color='green',linestyle='dashed')

meanrep = np.mean(pred,axis=0)
rres = (abs(meanrep-mean)+abs(meanrep-mean1))/np.sqrt(error**2+error1**2)
rchi2 = np.sum(rres**2)
print('rchi2/npts = '+str(rchi2/len(X)))
std = np.std(pred,axis=0)
plt.fill_between(X, meanrep-std, meanrep+std, color='red', label='fit')

plt.xlabel('x')
plt.legend() 

plt.grid(True)
plt.savefig('mean-pred-6.png')
