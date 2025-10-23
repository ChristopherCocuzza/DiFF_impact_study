#!/usr/bin/env python

import sys,os
import numpy as np
import copy

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))

#--matplotlib
import matplotlib
matplotlib.use('Agg')
matplotlib.rc('text',usetex=True)
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import cm
import matplotlib.patches as patches
from matplotlib import colors
import pylab as py

from scipy.spatial import ConvexHull

#--from tools
from tools.tools     import load,save,checkdir,lprint
from tools.config    import conf,load_config

#--from fitpack
from obslib.dihadron_sia.reader      import READER as SIAREADER
from obslib.dihadron_sidis.reader    import READER as SIDISREADER
from obslib.dihadron_pp.reader       import READER as PPREADER
from qcdlib import aux

conf['aux']=aux.AUX()

cwd = 'plots/prd'
#--make kinematic plot

def get_kin_Z(data,process):
    #--get Z, M, Q2
    if  process=='SIDIS':
        if 'z' in data:
            Z  = data['z']
        else:
            Z  = 0.5*(data['zmin'] + data['zmax'])
        if 'M' in data:
            M  = data['M']
        else:
            M  = 0.5*(data['Mmin'] + data['Mmax'])
        Q2 = data['Q2']

    elif process=='SIA':
        if 'z' in data:
            Z  = data['z']
            M  = data['M']
            Q2 = data['RS']**2
        elif 'z1' in data:
            Z  = data['z1']
            M  = data['M1']
            Q2 = data['RS']**2
            Z  = np.append(Z, data['z2'])
            M  = np.append(M, data['M2'])
            Q2 = np.append(Q2,data['RS']**2)

    elif process=='pp':
        M = data['M']
        PhT = data['PhT']
        Q2  = PhT**2
        RS  = data['RS'][0]
        eta = data['eta']
        _xamin = lambda PhT, eta: PhT*np.exp(eta)/(RS - PhT*np.exp(-eta))
        _xbmin = lambda PhT, eta, xa: xa*PhT*np.exp(eta)/(xa*RS - PhT*np.exp(eta))
        _z     = lambda PhT, eta, xa, xb: PhT/RS*(xa*np.exp(-eta) + xb*np.exp(eta))/xa/xb
        L  = len(PhT)
        N  = 5
        Z = []
        for i in range(L):
            xamin = _xamin(PhT[i], eta[i])
            xa    = np.linspace(xamin, 1, N)
            xbmin = _xbmin(PhT[i], eta[i], xa)
            xb    = np.linspace(xbmin, 1, N).T
            xa = np.repeat(xa,N).reshape((N,N))
            z  = _z(PhT[i], eta[i], xa, xb)
            #Z.append(np.min(z))
            Z.extend(z.flatten())

        M = np.repeat(M,N**2)

    return Z,M,Q2

def get_kin_X(data,process):
    #--get X, Q2
    if  process=='SIDIS':
        if 'x' in data:
            X  = data['x']
        else:
            X  = 0.5*(data['xmin'] + data['xmax'])
        Q2 = data['Q2']

    elif process=='pp':
        RS  = data['RS']
        eta = data['eta']
        PhT = data['PhT']
        #--we only care about transversity X values, so take positive eta
        #X   = PhT/RS * np.exp(eta)
        #--get minimum value
        X = PhT*np.exp(eta)/(RS - PhT*np.exp(-eta))
        Q2 = PhT**2
        
    
    return X,Q2

def get_W2cut(xmin,xmax):
    XW = np.linspace(xmin,xmax)
    M = 0.938
    W2cut = (4-M**2)*XW/(1-XW)
    
    return XW, W2cut

def load_data():

    conf['datasets'] = {}
    data = {}

    ##--SIA dihadron (pi+,pi-)
    # conf['datasets']['dihadron_sia']={}
    # conf['datasets']['dihadron_sia']['filters']=[]
    # #--filters for single pion pair
    # #--filter out points near kinematic limit
    # conf['datasets']['dihadron_sia']['filters'].append("gamma<0.7")
    # conf['datasets']['dihadron_sia']['filters'].append("gamma_belle<0.7")
    # #--filter out Kaon peak
    # conf['datasets']['dihadron_sia']['filters'].append("M>0.495 or M<0.485")
    # #--filter out D0 peak
    # conf['datasets']['dihadron_sia']['filters'].append("M>1.875 or M<1.865")
    # conf['datasets']['dihadron_sia']['filters'].append("M<2.00")
    # #--filter low z
    # conf['datasets']['dihadron_sia']['filters'].append("z>0.25")
    # #--filters for double pion pair
    # conf['datasets']['dihadron_sia']['filters'].append("gamma1<0.7")
    # conf['datasets']['dihadron_sia']['filters'].append("gamma2<0.7")
    # conf['datasets']['dihadron_sia']['filters'].append("M1>0.495 or M1<0.485")
    # conf['datasets']['dihadron_sia']['filters'].append("M2>0.495 or M2<0.485")
    # conf['datasets']['dihadron_sia']['filters'].append("M1>1.875 or M1<1.865")
    # conf['datasets']['dihadron_sia']['filters'].append("M2>1.875 or M2<1.865")
    # conf['datasets']['dihadron_sia']['filters'].append("z1>0.25")
    # conf['datasets']['dihadron_sia']['filters'].append("z2>0.25")
    # conf['datasets']['dihadron_sia']['filters'].append("M1<2.00")
    # conf['datasets']['dihadron_sia']['filters'].append("M2<2.00")
    # conf['datasets']['dihadron_sia']['xlsx']={}
    # conf['datasets']['dihadron_sia']['xlsx'][1000]='dihadron_sia/expdata/1000.xlsx'  # BELLE SIA unpolarized
    # #-----------------------------------------------------------------------------------------------------------------------
    # conf['datasets']['dihadron_sia']['xlsx'][2000]='dihadron_sia/expdata/2000.xlsx'  # BELLE SIA transverse, binned in z1, M1
    # conf['datasets']['dihadron_sia']['xlsx'][2001]='dihadron_sia/expdata/2001.xlsx'  # BELLE SIA transverse, binned in M1, M2
    # conf['datasets']['dihadron_sia']['xlsx'][2002]='dihadron_sia/expdata/2002.xlsx'  # BELLE SIA transverse, binned in z1, z2
    # #-----------------------------------------------------------------------------------------------------------------------
    # conf['datasets']['dihadron_sia']['norm']={}
    # conf['datasets']['dihadron_sia']['norm'][1000]={'value':    1.00000e+00,'fixed':False,'min':0.95,'max':1.05}
    
    
    ##--SIDIS dihadron (pi+,pi-)
    conf['datasets']['dihadron_sidis']={}
    conf['datasets']['dihadron_sidis']['filters']=[]
    #--filter out Kaon peak
    conf['datasets']['dihadron_sidis']['filters'].append("M>0.495 or M<0.485")
    #--filter out D0 peak
    conf['datasets']['dihadron_sidis']['filters'].append("M>1.875 or M<1.865")
    conf['datasets']['dihadron_sidis']['filters'].append("M<2.00")
    #--very difficult to fit lowest z bin
    conf['datasets']['dihadron_sidis']['filters'].append("z>0.25")
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_sidis']['xlsx']={}
    conf['datasets']['dihadron_sidis']['xlsx'][2000]='dihadron_sidis/expdata/2000.xlsx'  # HERMES SIDIS p , binned in x
    conf['datasets']['dihadron_sidis']['xlsx'][2001]='dihadron_sidis/expdata/2001.xlsx'  # HERMES SIDIS p , binned in M
    conf['datasets']['dihadron_sidis']['xlsx'][2002]='dihadron_sidis/expdata/2002.xlsx'  # HERMES SIDIS p , binned in z
    conf['datasets']['dihadron_sidis']['xlsx'][2100]='dihadron_sidis/expdata/2100.xlsx'  # COMPASS SIDIS p, binned in x
    conf['datasets']['dihadron_sidis']['xlsx'][2101]='dihadron_sidis/expdata/2101.xlsx'  # COMPASS SIDIS p, binned in M
    conf['datasets']['dihadron_sidis']['xlsx'][2102]='dihadron_sidis/expdata/2102.xlsx'  # COMPASS SIDIS p, binned in z
    conf['datasets']['dihadron_sidis']['xlsx'][2110]='dihadron_sidis/expdata/2110.xlsx'  # COMPASS SIDIS D, binned in x
    conf['datasets']['dihadron_sidis']['xlsx'][2111]='dihadron_sidis/expdata/2111.xlsx'  # COMPASS SIDIS D, binned in M
    conf['datasets']['dihadron_sidis']['xlsx'][2112]='dihadron_sidis/expdata/2112.xlsx'  # COMPASS SIDIS D, binned in z

    conf['datasets']['dihadron_sidis']['xlsx'][2113]='./baseline/sim/simulate-p-5.xlsx' #Pseudo-Data COMPASS SIDIS p
    conf['datasets']['dihadron_sidis']['xlsx'][2114]='./baseline/sim/simulate-p-10.xlsx' #Pseudo-Data COMPASS SIDIS p
    conf['datasets']['dihadron_sidis']['xlsx'][2115]='./baseline/sim/simulate-p-18.xlsx' #Pseudo-Data COMPASS SIDIS p
    
    conf['datasets']['dihadron_sidis']['xlsx'][2116]='./baseline/sim/simulate-p-c.xlsx' #Pseudo-Data COMPASS SIDIS p
    conf['datasets']['dihadron_sidis']['xlsx'][2117]='./baseline/sim/simulate-n-s.xlsx' #Pseudo-Data COMPASS SIDIS p
    
    conf['datasets']['dihadron_sidis']['xlsx'][2118]='./baseline/sim/simulate-p-c22.xlsx' #Pseudo-Data COMPASS SIDIS p
    # conf['datasets']['dihadron_sidis']['xlsx'][2119]='./baseline/sim/simulate-d-c.xlsx' #Pseudo-Data COMPASS SIDIS p
    # conf['datasets']['dihadron_sidis']['xlsx'][2120]='./baseline/sim/simulate-p-cb.xlsx' #Pseudo-Data COMPASS SIDIS p
    
    conf['datasets']['dihadron_sidis']['xlsx'][2123]='./baseline/sim/simulate-n-5.xlsx' #Pseudo-Data COMPASS SIDIS p
    conf['datasets']['dihadron_sidis']['xlsx'][2124]='./baseline/sim/simulate-n-10.xlsx' #Pseudo-Data COMPASS SIDIS p
    conf['datasets']['dihadron_sidis']['xlsx'][2125]='./baseline/sim/simulate-n-18.xlsx' #Pseudo-Data COMPASS SIDIS p
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_sidis']['norm']={}
    conf['datasets']['dihadron_sidis']['norm'][2000]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2001]={'value':    1.00000e+00,'fixed':2000,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2002]={'value':    1.00000e+00,'fixed':2000,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2100]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2101]={'value':    1.00000e+00,'fixed':2100,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2102]={'value':    1.00000e+00,'fixed':2100,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2110]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2111]={'value':    1.00000e+00,'fixed':2110,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2112]={'value':    1.00000e+00,'fixed':2110,'min':0.5,'max':1.5}
    
    conf['datasets']['dihadron_sidis']['norm'][2113]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2114]={'value':    1.00000e+00,'fixed':2113,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2115]={'value':    1.00000e+00,'fixed':2113,'min':0.5,'max':1.5}
    
    conf['datasets']['dihadron_sidis']['norm'][2123]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2124]={'value':    1.00000e+00,'fixed':2123,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_sidis']['norm'][2125]={'value':    1.00000e+00,'fixed':2123,'min':0.5,'max':1.5}
    
    conf['datasets']['dihadron_sidis']['norm'][2116]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}

    conf['datasets']['dihadron_sidis']['norm'][2117]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    
    conf['datasets']['dihadron_sidis']['norm'][2118]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    #-----------------------------------------------------------------------------------------------------------------------
    ##--pp dihadron (pi+,pi-)
    conf['datasets']['dihadron_pp']={}
    conf['datasets']['dihadron_pp']['filters']=[]
    #--filter out Kaon peak
    conf['datasets']['dihadron_pp']['filters'].append("M>0.495 or M<0.485")
    #--filter out D0 peak
    conf['datasets']['dihadron_pp']['filters'].append("M>1.875 or M<1.865")
    conf['datasets']['dihadron_pp']['filters'].append("M<2.00")
    #--very difficult to fit lowest z bin
    conf['datasets']['dihadron_pp']['filters'].append("z>0.25")
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['xlsx']={}
    conf['datasets']['dihadron_pp']['xlsx'][1000]='dihadron_pp/expdata/1000.xlsx'  # STAR, RS=200, R<0.7, binned in M, cross section
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['xlsx'][2100]='dihadron_pp/expdata/2100.xlsx'  # STAR, RS=200, R<0.3, binned in PhT, eta < 0
    conf['datasets']['dihadron_pp']['xlsx'][2101]='dihadron_pp/expdata/2101.xlsx'  # STAR, RS=200, R<0.3, binned in PhT, eta > 0
    conf['datasets']['dihadron_pp']['xlsx'][2102]='dihadron_pp/expdata/2102.xlsx'  # STAR, RS=200, R<0.3, binned in M,   eta < 0
    conf['datasets']['dihadron_pp']['xlsx'][2103]='dihadron_pp/expdata/2103.xlsx'  # STAR, RS=200, R<0.3, binned in M,   eta > 0
    conf['datasets']['dihadron_pp']['xlsx'][2104]='dihadron_pp/expdata/2104.xlsx'  # STAR, RS=200, R<0.3, binned in eta
    #-----------------------------------------------------------------------------------------------------------------------
    #conf['datasets']['dihadron_pp']['xlsx'][2300]='dihadron_pp/expdata/2300.xlsx'  # STAR, RS=200, R<0.3, binned in PhT, eta < 0
    #conf['datasets']['dihadron_pp']['xlsx'][2301]='dihadron_pp/expdata/2301.xlsx'  # STAR, RS=200, R<0.3, binned in PhT, eta > 0
    #conf['datasets']['dihadron_pp']['xlsx'][2302]='dihadron_pp/expdata/2302.xlsx'  # STAR, RS=200, R<0.3, binned in M,   eta < 0
    #conf['datasets']['dihadron_pp']['xlsx'][2303]='dihadron_pp/expdata/2303.xlsx'  # STAR, RS=200, R<0.3, binned in M,   eta > 0
    #conf['datasets']['dihadron_pp']['xlsx'][2304]='dihadron_pp/expdata/2304.xlsx'  # STAR, RS=200, R<0.3, binned in eta
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['xlsx'][3001]='dihadron_pp/expdata/3001.xlsx'  # STAR, RS=500, binned in PhT,eta > 0
    conf['datasets']['dihadron_pp']['xlsx'][3002]='dihadron_pp/expdata/3002.xlsx'  # STAR, RS=500, binned in M,  eta < 0
    conf['datasets']['dihadron_pp']['xlsx'][3003]='dihadron_pp/expdata/3003.xlsx'  # STAR, RS=500, binned in M,  eta > 0
    conf['datasets']['dihadron_pp']['xlsx'][3004]='dihadron_pp/expdata/3004.xlsx'  # STAR, RS=500, binned in eta
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['norm']={}
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['norm'][1000]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['norm'][2100]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2101]={'value':    1.00000e+00,'fixed':2100 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2102]={'value':    1.00000e+00,'fixed':2100 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2103]={'value':    1.00000e+00,'fixed':2100 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2104]={'value':    1.00000e+00,'fixed':2100 ,'min':0.5,'max':1.5}
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['norm'][2300]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2301]={'value':    1.00000e+00,'fixed':2300 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2302]={'value':    1.00000e+00,'fixed':2300 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2303]={'value':    1.00000e+00,'fixed':2300 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][2304]={'value':    1.00000e+00,'fixed':2300 ,'min':0.5,'max':1.5}
    #-----------------------------------------------------------------------------------------------------------------------
    conf['datasets']['dihadron_pp']['norm'][3001]={'value':    1.00000e+00,'fixed':False,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][3002]={'value':    1.00000e+00,'fixed':3001 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][3003]={'value':    1.00000e+00,'fixed':3001 ,'min':0.5,'max':1.5}
    conf['datasets']['dihadron_pp']['norm'][3004]={'value':    1.00000e+00,'fixed':3001 ,'min':0.5,'max':1.5}
    #-----------------------------------------------------------------------------------------------------------------------
    
    data = {}
    # data['dihadron_sia']   = SIAREADER()  .load_data_sets('dihadron_sia')  
    data['dihadron_sidis'] = SIDISREADER().load_data_sets('dihadron_sidis')  
    data['dihadron_pp']    = PPREADER()   .load_data_sets('dihadron_pp')  
 
    return data

def plot_kinv0(data):

    nrows,ncols=1,1
    fig = py.figure(figsize=(ncols*14,nrows*8))
    ax11=py.subplot(nrows,ncols,1)
    ax12=py.subplot(nrows,ncols,2)

    hand = {}

    #--plot z and Mh
    for reaction in data:
        for idx in data[reaction]:
            process = data[reaction][idx]['process'][0]
            if process=='pp': continue
            Z,M,Q2 = get_kin_Z(data[reaction][idx],process)
              
            if reaction=='dihadron_sia':
                if idx in [1000]:
                    marker,color,s,label = 'o','darkcyan',35, 'Belle sig'
                elif idx in [2000,2001,2002]:
                    marker,color,s,label = 's','orange',35, 'Belle a12R'
                else: continue
            if reaction=='dihadron_sidis':
                if idx in [2000,2001,2002]:
                    marker,color,s,label = 'D','blue',35, 'HERMES SIDIS'
                elif idx in [2100,2101,2102]:
                    marker,color,s,label = 'o','red',35, 'COMPASS SIDIS p'
                elif idx in [2110,2111,2112]:
                    marker,color,s,label = 'o','red',35, 'COMPASS SIDIS D'
                else: continue

            zorder,edgecolors,linewidths = 1,'face',1.5
            hand[label] = ax11.scatter(Z,M,c=color,s=s,marker=marker,zorder=zorder,edgecolors=edgecolors,linewidths=linewidths)


    #--plot x and Q2
    for reaction in data:
        for idx in data[reaction]:
            process = data[reaction][idx]['process'][0]
            if process=='SIA': continue
            X,Q2 = get_kin_X(data[reaction][idx],process)

            if reaction=='dihadron_sidis':
                if idx in [2000,2001,2002]:
                    marker,color,s,label = 'D','blue',35, 'HERMES SIDIS'
                elif idx in [2100,2101,2102]:
                    marker,color,s,label = 'o','red',35, 'COMPASS SIDIS p'
                elif idx in [2110,2111,2112]:
                    marker,color,s,label = 'o','red',35, 'COMPASS SIDIS D'
                else: continue
            if reaction=='dihadron_pp':
                if idx in [2100,2101,2102,2103,2104]:
                    marker,color,s,label = '*','magenta',45, 'STAR RS200'
                elif idx in [2300,2301,2302,2303,2304]:
                    marker,color,s,label = '*','magenta',45, 'STAR RS200'
                elif idx in [3001,3002,3003,3004]:
                    marker,color,s,label = '*','green',45, 'STAR RS500'
                else: continue


            zorder,edgecolors,linewidths = 1,'face',1.5
            hand[label] = ax12.scatter(X ,Q2,c=color,s=s,marker=marker,zorder=zorder,edgecolors=edgecolors,linewidths=linewidths)
        


    #--Plot cuts
    z = np.linspace(0,1,100)
    M = 2*np.ones(len(z))
    #ax11.plot(z,M)

    RS    = 10.58
    M = 0.70*RS/2*(z+0.025)
    #hand['Belle limit'] ,= ax11.plot(z,M,ls=':',color='black')

    #ax11.text(0.05,0.05,r'$M = %1.2f %3.2f z/2$'%(alpha,RS),transform=ax11.transAxes,size=20)

 
    ax11.set_ylim(0.2,2.1)
    ax11.set_yticks([0.5,1.0,1.5,2.0])
    minorLocator = MultipleLocator(0.1)
    ax11.yaxis.set_minor_locator(minorLocator)

    ax11.set_xlim(0.2,1.0)
    ax11.set_xticks([0.4,0.6,0.8])
    minorLocator = MultipleLocator(0.05)
    ax11.xaxis.set_minor_locator(minorLocator)


    ax11 .tick_params(axis='both',which='both',top=True,right=True,direction='in',labelsize=35)

    ax11 .tick_params(axis='x',which='major',pad=8)

    ax11 .tick_params(axis='both',which='minor',size=4)
    ax11 .tick_params(axis='both',which='major',size=8)


    ax11.set_xlabel(r'\boldmath$z$',size=50)
    ax11.xaxis.set_label_coords(0.95,0.00)
    ax11.set_ylabel(r'\boldmath$M_h~[\rm{GeV}]$', size=40)

    minorLocator = MultipleLocator(0.1)
    #ax11.xaxis.set_minor_locator(minorLocator)

    ax12 .tick_params(axis='both',which='both',top=True,right=True,direction='in',labelsize=35)

    ax12 .tick_params(axis='x',which='major',pad=8)

    ax12 .tick_params(axis='both',which='minor',size=4)
    ax12 .tick_params(axis='both',which='major',size=8)

    ax12.set_xscale('log')
    ax12.set_yscale('log')

    ax12. set_xlim(4e-3,0.9)
    #ax12. set_xticks([1e-2])
    #ax12. set_xticklabels([r'$10^{-2}$'])
    ax12.set_ylim(1,400)
    #ax11.set_yticks([0,0.5,1.0,1.5,2.0])
    #minorLocator = MultipleLocator(0.1)
    #ax11.yaxis.set_minor_locator(minorLocator)

    ax12.set_xlabel(r'\boldmath$x$',size=50)
    ax12.xaxis.set_label_coords(0.95,0.00)
    ax12.set_ylabel(r'\boldmath$\mu^2~[\rm{GeV}^2]$', size=40)

    #ax13. text( 0.50,0.90,r'\textrm{\textbf{FFs}}'               ,transform = ax13 .transAxes, size=30)


    hand['blank'] ,= ax11.plot(0,0,alpha=0)

    fs = 30


    handles,labels = [], []
    handles.append(hand['Belle sig'])
    handles.append(hand['Belle a12R'])
    #handles.append(hand['Belle limit'])
    labels.append(r'\textbf{\textrm{Belle d\boldmath$\sigma$}}')
    labels.append(r'\textbf{\textrm{Belle \boldmath$A^{e^+e^-}$}}')
    #labels.append(r'\textbf{\textrm{Belle limit}}')
    ax11.legend(handles,labels,loc='upper left',fontsize=fs,frameon=False, handlelength = 1.0, handletextpad = 0.1, ncol = 1, columnspacing = 1.0)


    handles,labels = [], []
    handles.append(hand['HERMES SIDIS'])
    handles.append(hand['COMPASS SIDIS p'])
    handles.append(hand['STAR RS200'])
    handles.append(hand['STAR RS500'])
    labels.append(r'\textbf{\textrm{HERMES}}')
    labels.append(r'\textbf{\textrm{COMPASS}}')
    labels.append(r'\textbf{\textrm{STAR (200 GeV)}}')
    labels.append(r'\textbf{\textrm{STAR (500 GeV)}}')
    ax12.legend(handles,labels,loc='upper right',fontsize=fs,frameon=False, handlelength = 1.0, handletextpad = 0.1, ncol = 1, columnspacing = 1.0)



    py.tight_layout()
    py.subplots_adjust(wspace=0.11,left=0.10)
    filename='%s/gallery/fig_kin_dihadron'%cwd
    filename+='.png'
    #filename+='.pdf'

    ax11.set_rasterized(True)
    ax12.set_rasterized(True)

    checkdir('%s/gallery'%cwd)
    py.savefig(filename)
    print ('Saving figure to %s'%filename)

def plot_kin(data):

    xmin, xmax = 4e-5 , 1.0

    nrows,ncols=1,1
    fig = py.figure(figsize=(ncols*14,nrows*8))
    # ax11=py.subplot(nrows,ncols,1)
    ax12=py.subplot(nrows,ncols,1)

    hand = {}

    #--plot z and Mh
    for reaction in data:
        for idx in data[reaction]:
            process = data[reaction][idx]['process'][0]
            Z,M,Q2 = get_kin_Z(data[reaction][idx],process)
              
            if reaction=='dihadron_sia':
                if idx in [1000]:
                    marker,color,s,label = 'o','green',35, 'Belle sig'
                elif idx in [2000,2001,2002]:
                    marker,color,s,label = 's','orange',35, 'Belle a12R'
                else: continue
            if reaction=='dihadron_sidis':
                if idx in [2000,2001,2002]:
                    marker,color,s,label = 'D','c',50, 'HERMES SIDIS'
                elif idx in [2100,2101,2102]:
                    marker,color,s,label = 'o','magenta',50, 'COMPASS SIDIS p'
                elif idx in [2110,2111,2112]:
                    marker,color,s,label = 'o','magenta',50, 'COMPASS SIDIS D'
                else: continue
            if reaction=='dihadron_pp':
                if idx in [2100,2101,2102,2103,2104]:
                    marker,color,s,label = '*','magenta',45, 'STAR RS200'
                elif idx in [2300,2301,2302,2303,2304]:
                    marker,color,s,label = '*','magenta',45, 'STAR RS200'
                elif idx in [3001,3002,3003,3004]:
                    marker,color,s,label = '*','green',45, 'STAR RS500'
                else: continue

            zorder,edgecolors,linewidths = 1,'face',1.5
            if reaction=='dihadron_pp': continue
            # hand[label] = ax11.scatter(Z,M,c=color,s=s,marker=marker,zorder=zorder,edgecolors=edgecolors,linewidths=linewidths)


    #--plot x and Q2
    #--plot x and Q2
      #--plot x and Q2
    X_pp  = {}
    Q2_pp = {}
    X_pp[200], X_pp[500] = [], []
    Q2_pp[200], Q2_pp[500] = [], []

    # Collect points for EIC and CLAS for shading
    X_eic, Q2_eic = [], []
    X_clas, Q2_clas = [], []

    for reaction in data:
        for idx in data[reaction]:
            process = data[reaction][idx]['process'][0]
            if process == 'SIA': 
                continue

            X, Q2 = get_kin_X(data[reaction][idx], process)

            #------------------------
            # OLD DATA (fade out)
            #------------------------
            if reaction == 'dihadron_sidis' and idx in [2000,2001,2002]: # HERMES
                marker, color, s, label = 'D', 'c', 45, 'HERMES SIDIS'
                hand[label] = ax12.scatter(X, Q2, c=color, s=s, marker=marker, zorder=1, 
                             edgecolors='face', linewidths=1.5, alpha=0.4)

            elif reaction == 'dihadron_sidis' and idx in [2100,2101,2102,2110,2111,2112]: # COMPASS
                marker, color, s, label = 'o', 'magenta', 45, 'COMPASS SIDIS'
                hand[label] = ax12.scatter(X, Q2, c=color, s=s, marker=marker, zorder=1, 
                             edgecolors='face', linewidths=1.5, alpha=0.4)

            elif reaction == 'dihadron_pp':
                # STAR RS200
                if idx in [2100,2101,2102,2103,2104,2300,2301,2302,2303,2304]:
                    marker, color, s, label = '*', 'red', 45, 'STAR'
                    X_pp[200].extend(X); Q2_pp[200].extend(Q2)
                    hand[label] = ax12.scatter(X, Q2, c=color, s=s, marker=marker, zorder=1,
                                 edgecolors='face', linewidths=1.5, alpha=0.4)

                # STAR RS500
                elif idx in [3001,3002,3003,3004]:
                    marker, color, s, label = '*', 'red', 45, 'STAR'
                    X_pp[500].extend(X); Q2_pp[500].extend(Q2)
                    hand[label] = ax12.scatter(X, Q2, c=color, s=s, marker=marker, zorder=1,
                                 edgecolors='face', linewidths=1.5, alpha=0.4)


            elif reaction == 'dihadron_sidis' and idx in [2113,2114,2115]: # EIC 5/10/18 GeV
                marker, color, s, label = 's', 'blue', 80, 'EIC'
                hand[label] = ax12.scatter(X, Q2, facecolors=color, edgecolors='black', 
                             s=s, marker=marker, zorder=5, linewidths=1.5)
                XW, W2cut = get_W2cut(xmin,xmax)
                hand['W2cut'], = ax12.plot(XW,W2cut, linestyle='--', color='blue')
                X_eic.extend(X); Q2_eic.extend(Q2)


            elif reaction == 'dihadron_sidis' and idx in [2116,2118]: # CLAS
                marker, color, s, label = '^', 'red', 80, 'CLAS'
                hand[label] = ax12.scatter(X, Q2, facecolors=color, edgecolors='black', 
                             s=s, marker=marker, zorder=5, linewidths=1.5)
                X_clas.extend(X); Q2_clas.extend(Q2)
                

            elif reaction == 'dihadron_sidis' and idx == 2117:
                marker, color, s, label = 'v', 'goldenrod', 80, 'SoLID'
                hand[label] = ax12.scatter(X, Q2, facecolors=color, edgecolors='black', 
                             s=s, marker=marker, zorder=5, linewidths=1.5)
                X_clas.extend(X); Q2_clas.extend(Q2)

    #------------------------------------------------
    # Shaded areas for EIC and CLAS
    #------------------------------------------------
    # def shaded_area(X_points, Q_points, color, alpha, zorder):
    #     if len(X_points) > 2:
    #         points = np.column_stack((X_points, Q_points))
    #         hull = ConvexHull(points)
    #         ax12.fill(points[hull.vertices,0], points[hull.vertices,1],
    #                   color=color, alpha=alpha, zorder=zorder)

    # shaded_area(X_eic, Q2_eic, 'skyblue', 0.2, 1)
    # shaded_area(X_clas, Q2_clas, 'lightcoral', 0.2, 1)

    # Remove STAR shading completely


    
    #--method 1: no gradient    
    # for RS in X_pp:
    #     #continue
    #     if RS==200: color, alpha, zorder = 'blue', 0.05, 2
    #     if RS==500: color, alpha, zorder = 'red',  0.05, 1
    #     Q2min, Q2max = np.min(Q2_pp[RS]), np.max(Q2_pp[RS])
    #     X_pp[RS] .extend([1,1])
    #     Q2_pp[RS].extend([Q2min,Q2max])
    #     points = np.column_stack((X_pp[RS],Q2_pp[RS]))
    #     hull = ConvexHull(points)

    #     ax12.fill(points[hull.vertices,0],points[hull.vertices,1], color=color, alpha=alpha, zorder=zorder)

    # #--method 2: with gradient
    # for RS in X_pp:
    #     continue
    #     if RS==200: cmap, alpha, zorder = 'Blues', 0.5, 2
    #     if RS==500: cmap, alpha, zorder = 'Reds',  0.3, 1
    #     Q2min, Q2max = np.min(Q2_pp[RS]), np.max(Q2_pp[RS])
    #     X_pp[RS] .extend([1])
    #     Q2_pp[RS].extend([Q2max])
    #     points = np.column_stack((X_pp[RS],Q2_pp[RS]))
    #     hull = ConvexHull(points)

    #     x = points[hull.vertices,0]
    #     y = points[hull.vertices,1]
    #     x,y = zip(*sorted(zip(x,y)))
    #     x,y = list(x), list(y)
    #     ymin = np.min(y)*np.ones(len(y))
    #     ymin, ymax = [], []
    #     for i in range(len(x)):
    #         if i==0:
    #             ymin.append(y[i])
    #         else:
    #             if y[i] >= np.min(ymin): 
    #                 ymin.append(np.min(ymin))
    #             else: 
    #                 ymin.append(y[i])


    #         if i==0 or i==len(x)-1: 
    #             ymax.append(y[i])
    #         else:
    #             if y[i] <= y[i-1]: 
    #                 #y = y0 + m*dx
    #                 m = (y[i+1] - y[i-1])/(x[i+1] - x[i-1])
    #                 y0 = y[i-1]
    #                 dx = x[i] - x[i-1]
    #                 ynew = y0 + m*dx
    #                 ymax.append(ynew)
    #             else:              
    #                 ymax.append(y[i])
           
    #     polygon = ax12.fill_between(x,ymin, ymax,color=color, alpha=0.0)
        

    #     verts = np.vstack([p.vertices for p in polygon.get_paths()])
    #     extent = [verts[:,0].min(), verts[:,0].max(), verts[:,1].min(), verts[:,1].max()]
    #     #X = np.linspace(1,0,256).reshape(1,-1)
    #     X = np.geomspace(1,0.1,1000).reshape(1,-1)**6
    #     gradient = ax12.imshow(X, cmap=cmap, aspect='auto', extent = extent, alpha = alpha, zorder=5)
    #     paths = polygon.get_paths()[0]
    #     gradient.set_clip_path(paths, transform=py.gca().transData) 






    #--Plot cuts
    z = np.linspace(0,1,100)
    M = 2*np.ones(len(z))
    #ax11.plot(z,M)

    RS    = 10.58
    M = 0.70*RS/2*(z+0.025)
    #hand['Belle limit'] ,= ax11.plot(z,M,ls=':',color='black')

 
    # ax11.set_ylim(0.2,2.3)
    # ax11.set_yticks([0.5,1.0,1.5,2.0])
    # minorLocator = MultipleLocator(0.1)
    # ax11.yaxis.set_minor_locator(minorLocator)

    # ax11.set_xlim(0.2,1.0)
    # ax11.set_xticks([0.4,0.6,0.8])
    # minorLocator = MultipleLocator(0.05)
    # ax11.xaxis.set_minor_locator(minorLocator)


    # ax11 .tick_params(axis='both',which='both',top=True,right=True,direction='in',labelsize=35)

    # ax11 .tick_params(axis='x',which='major',pad=8)

    # ax11 .tick_params(axis='both',which='minor',size=4)
    # ax11 .tick_params(axis='both',which='major',size=8)


    # ax11.set_xlabel(r'\boldmath$z$',size=50)
    # ax11.xaxis.set_label_coords(0.95,0.00)
    # ax11.set_ylabel(r'\boldmath$M_h~[\rm{GeV}]$', size=40)

    # minorLocator = MultipleLocator(0.1)
    # #ax11.xaxis.set_minor_locator(minorLocator)

    ax12 .tick_params(axis='both',which='both',top=True,right=True,direction='in',labelsize=35)

    ax12 .tick_params(axis='x',which='major',pad=8)

    ax12 .tick_params(axis='both',which='minor',size=4)
    ax12 .tick_params(axis='both',which='major',size=8)

    ax12.set_xscale('log')
    ax12.set_yscale('log')

    ax12. set_xlim(xmin,xmax)
    ax12. set_xticks([1e-4,1e-3,1e-2,1e-1,1])
    ax12. set_xticklabels([r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$',r'$10^{-1}$',r'$1$'])
    ax12.set_ylim(1,400)
    #ax11.set_yticks([0,0.5,1.0,1.5,2.0])
    #minorLocator = MultipleLocator(0.1)
    #ax11.yaxis.set_minor_locator(minorLocator)

    ax12.set_xlabel(r'\boldmath$x$',size=50)
    ax12.xaxis.set_label_coords(0.95,0.00)
    ax12.set_ylabel(r'\boldmath$\mu^2~[\rm{GeV}^2]$', size=40)



    # hand['blank'] ,= ax11.plot(0,0,alpha=0)

    handles,labels = [], []
    # handles.append(hand['Belle sig'])
    # handles.append(hand['Belle a12R'])
    handles.append(hand['STAR'])
    handles.append(hand['HERMES SIDIS'])
    handles.append(hand['COMPASS SIDIS'])
    handles.append(hand['EIC'])
    handles.append(hand['CLAS'])
    handles.append(hand['SoLID'])
    handles.append(hand['W2cut'])
    
    # labels.append(r'\textbf{\textrm{Belle d\boldmath$\sigma$}}')
    # labels.append(r'\textbf{\textrm{Belle \boldmath$A^{e^+e^-}$}}')
    labels.append(r'\textbf{\textrm{STAR}}')
    labels.append(r'\textbf{\textrm{HERMES}}')
    labels.append(r'\textbf{\textrm{COMPASS}}')
    labels.append(r'\textbf{\textrm{EIC}}')
    labels.append(r'\textbf{\textrm{CLAS}}')
    labels.append(r'\textbf{\textrm{SoLID}}')
    labels.append(r'$\mathbf{W^2=4}$' + r' ' + r'$\mathbf{ GeV^2}$')
    # ax11.legend(handles,labels,loc='upper left',fontsize=fs,frameon=False, handlelength = 1.0, handletextpad = 0.1, ncol = 1, columnspacing = 1.0)

    # ax12.text(0.70,0.90,r'\textrm{\textbf{STAR (500 GeV)}}', transform = ax12.transAxes, size = 30, zorder=10, color = 'red')
    # ax12.text(0.70,0.72,r'\textrm{\textbf{STAR (200 GeV)}}', transform = ax12.transAxes, size = 30, zorder=10, color = 'blue')

    ax12.legend(handles,labels,loc='upper left',fontsize=30,frameon=False, handlelength = 1.0, handletextpad = 0.1, ncol = 1, columnspacing = 1.0)



    py.tight_layout()
    # py.subplots_adjust(wspace=0.11,left=0.10, right = 0.99)
    filename='%s/gallery/fig_kin'%cwd
    #filename+='.png'
    filename+='.png'

    # ax11.set_rasterized(True)
    ax12.set_rasterized(True)

    checkdir('%s/gallery'%cwd)
    py.savefig(filename)
    print ('Saving figure to %s'%filename)

if __name__ == "__main__":

    data = load_data()

    plot_kin(data)





