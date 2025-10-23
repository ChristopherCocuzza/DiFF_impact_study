import sys,os
import numpy as np
import pandas as pd
import copy
from subprocess import Popen, PIPE, STDOUT

#--matplotlib
import matplotlib
matplotlib.use('Agg')
import pylab as py
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
matplotlib.rc('text',usetex=True)
matplotlib.rcParams['text.latex.preamble']=r'\usepackage{amsmath}'



#--from scipy stack 
from scipy.integrate import fixed_quad
from scipy import interpolate

#--from tools
from tools.tools     import load,save,checkdir,lprint
from tools.config    import conf,load_config

#-- from qcdlib
from qcdlib import aux

#--from local
from analysis.corelib import core
from analysis.corelib import classifier

#--from obslib
from obslib.dihadron_sidis.reader import READER

import kmeanconf as kc

reaction = 'dihadron_sidis'

def plot_obs(wdir,mode=1):

    plot_sidis_x(wdir,mode)
    plot_sidis_M(wdir,mode)
    plot_sidis_z(wdir,mode)
    plot_mult(wdir,mode)

def plot_sidis_x(wdir,mode):

    print('\ngenerating dihadron SIDIS plot from %s'%(wdir))
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
    if reaction not in predictions['reactions']: return
    flag = True
    if 2000 in predictions['reactions'][reaction]: flag = False 
    if 2100 in predictions['reactions'][reaction]: flag = False 
    if 2110 in predictions['reactions'][reaction]: flag = False 
    if flag: return

    conf['aux']=aux.AUX()
    replicas=core.get_replicas(wdir)
    core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   
   
    jar=load('%s/data/jar-%d.dat'%(wdir,istep))
    replicas=jar['replicas']

    data = predictions['reactions'][reaction]

    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc)

    #--get theory by seperating solutions and taking mean
    for idx in data:
        predictions = copy.copy(data[idx]['prediction-rep'])
        for ic in range(nc):
            predictions_ic = [predictions[i] for i in range(len(predictions)) if cluster[i] == ic]
            data[idx]['thy-%d'%ic]  = np.mean(predictions_ic,axis=0)
            data[idx]['dthy-%d'%ic] = np.std(predictions_ic,axis=0)


    nrows,ncols=1,2
    fig = py.figure(figsize=(ncols*8,nrows*5))
    ax = {}
    for i in range(2):
        ax[i+1] = py.subplot(nrows,ncols,i+1)

    #######################
    #--plot absolute values
    #######################

    hand = {}
    #--plot data
    for idx in data:
        if   idx==2000: i,color = 1,'darkgreen'
        elif idx==2100: i,color = 2,'firebrick'
        elif idx==2110: i,color = 2,'darkblue'
        else: continue        
    
        x   = data[idx]['x']
        xdo = data[idx]['xdo']
        xup = data[idx]['xup']
        M = data[idx]['M']
        values = data[idx]['value']
        alpha  = data[idx]['alpha']
        thy = data[idx]['thy-%d'%ic]
        std = data[idx]['dthy-%d'%ic]
        xerr = [x-xdo,xup-x]

        hand[idx] = ax[i].errorbar(x,values,yerr=alpha,color=color,fmt='o',ms=2.0,capsize=3.0)
 
        if mode==0:
            for k in range(len(predictions_ic)):
                thy_plot ,= ax[i].plot(x,predictions_ic[k],color='black',lw=1.0,alpha=0.5)

        if mode==1:
            down = thy - std
            up   = thy + std
            thy_plot ,= ax[i].plot(x,thy,color=color)
            thy_band  = ax[i].fill_between(x,down,up,color=color,alpha=0.4)


    ax[1].set_xlim(0.00,0.19)
    ax[1].set_xticks([0.05,0.10,0.15])
    minorLocator = MultipleLocator(0.01)
    ax[1].xaxis.set_minor_locator(minorLocator)

    ax[2].semilogx()
    ax[2].set_xlim(2e-3,0.40)
    for i in range(2):
        ax[i+1].tick_params(axis='both',which='both',top=True,right=True,labelbottom=False,direction='in',labelsize=30)
        ax[i+1].xaxis.set_tick_params(which='major',length=6)
        ax[i+1].xaxis.set_tick_params(which='minor',length=3)
        ax[i+1].yaxis.set_tick_params(which='major',length=6)
        ax[i+1].yaxis.set_tick_params(which='minor',length=3)

    for i in range(2):
        ax[i+1].tick_params(labelbottom=True)
        ax[i+1].set_xlabel(r'\boldmath$x$',size=30)
        ax[i+1].xaxis.set_label_coords(0.95,-0.02)
        ax[i+1].tick_params(axis='x',which='major',pad=8)

    ax[1].set_ylim(-0.02,0.07)
    minorLocator = MultipleLocator(0.01)
    majorLocator = MultipleLocator(0.02)
    ax[1].yaxis.set_minor_locator(minorLocator)
    ax[1].yaxis.set_major_locator(majorLocator)


    ax[2].set_ylim(-0.19,0.11)
    ax[2].set_yticks([-0.15,-0.10,-0.05,0.00,0.05,0.10])
    minorLocator = MultipleLocator(0.01)
    ax[2].yaxis.set_minor_locator(minorLocator)


    ax[1] .text(0.05, 0.80, r'\boldmath$A_{U \perp}^{\sin(\phi_{R \perp} + \phi_S) \sin(\theta)}$',transform=ax[1].transAxes,size=35)

    ax[1].axhline(0,0,1,color='black',ls='--',alpha=0.5)
    ax[2].axhline(0,0,1,color='black',ls='--',alpha=0.5)

    handles,labels = [], []
    if 2000 in hand: handles.append(hand[2000])
    handles.append((thy_band,thy_plot))
    if 2000 in hand: labels.append(r'\textbf{\textrm{HERMES}}') 
    labels.append(r'\textbf{\textrm{JAM}}') 
    ax[1].legend(handles,labels,frameon=False,fontsize=22,loc='upper right',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    handles,labels = [], []
    if 2100 in hand: handles.append(hand[2100])
    if 2110 in hand: handles.append(hand[2110])
    if 2100 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$p$}}') 
    if 2110 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$D$}}') 
    ax[2].legend(handles,labels,frameon=False,fontsize=22,loc='lower left',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    py.tight_layout()
    py.subplots_adjust(hspace=0,wspace=0.20)


    checkdir('%s/gallery'%wdir)
    filename='%s/gallery/sidis-x'%wdir
    if mode==1: filename+='-bands'
    filename+='.png'

    py.savefig(filename)
    print('Saving SIDIS plot to %s'%filename)

def plot_sidis_M(wdir,mode):

    print('\ngenerating dihadron SIDIS plot from %s'%(wdir))
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
    if reaction not in predictions['reactions']: return
    flag = True
    if 2001 in predictions['reactions'][reaction]: flag = False 
    if 2101 in predictions['reactions'][reaction]: flag = False 
    if 2111 in predictions['reactions'][reaction]: flag = False 
    if flag: return

    conf['aux']=aux.AUX()
    replicas=core.get_replicas(wdir)
    core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   
   
    jar=load('%s/data/jar-%d.dat'%(wdir,istep))
    replicas=jar['replicas']

    data = predictions['reactions'][reaction]

    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc)

    #--get theory by seperating solutions and taking mean
    for idx in data:
        predictions = copy.copy(data[idx]['prediction-rep'])
        for ic in range(nc):
            predictions_ic = [predictions[i] for i in range(len(predictions)) if cluster[i] == ic]
            data[idx]['thy-%d'%ic]  = np.mean(predictions_ic,axis=0)
            data[idx]['dthy-%d'%ic] = np.std(predictions_ic,axis=0)


    nrows,ncols=1,2
    fig = py.figure(figsize=(ncols*8,nrows*5))
    ax = {}
    for i in range(2):
        ax[i+1] = py.subplot(nrows,ncols,i+1)

    #######################
    #--plot absolute values
    #######################

    hand = {}
    #--plot data
    for idx in data:
        if   idx==2001: i,color = 1,'darkgreen'
        elif idx==2101: i,color = 2,'firebrick'
        elif idx==2111: i,color = 2,'darkblue'
        else: continue        
    
        x   = data[idx]['x']
        xdo = data[idx]['xdo']
        xup = data[idx]['xup']
        M = data[idx]['M']
        values = data[idx]['value']
        alpha  = data[idx]['alpha']
        thy = data[idx]['thy-%d'%ic]
        std = data[idx]['dthy-%d'%ic]

        if idx==3012: M += 0.02

        hand[idx] = ax[i].errorbar(M,values,yerr=alpha,color=color,fmt='o',ms=2.0,capsize=3.0)
 
        if mode==0:
            for k in range(len(predictions_ic)):
                thy_plot ,= ax[i].plot(M,predictions_ic[k],color='black',lw=1.0,alpha=0.5)

        if mode==1:
            down = thy - std
            up   = thy + std
            thy_plot ,= ax[i].plot(M,thy,color=color)
            thy_band  = ax[i].fill_between(M,down,up,color=color,alpha=0.4)


    ax[1].set_xlim(0.00,2.00)
    #ax[1].set_xticks([0.05,0.10,0.15])
    #minorLocator = MultipleLocator(0.01)
    #ax[1].xaxis.set_minor_locator(minorLocator)

    ax[2].set_xlim(0.00,2.00)
    for i in range(2):
        ax[i+1].tick_params(axis='both',which='both',top=True,right=True,labelbottom=False,direction='in',labelsize=30)
        ax[i+1].xaxis.set_tick_params(which='major',length=6)
        ax[i+1].xaxis.set_tick_params(which='minor',length=3)
        ax[i+1].yaxis.set_tick_params(which='major',length=6)
        ax[i+1].yaxis.set_tick_params(which='minor',length=3)

    for i in range(2):
        ax[i+1].tick_params(labelbottom=True)
        ax[i+1].set_xlabel(r'\boldmath$M_h$',size=30)
        ax[i+1].xaxis.set_label_coords(0.95,-0.02)
        ax[i+1].tick_params(axis='x',which='major',pad=8)

    ax[1].set_ylim(-0.02,0.07)
    minorLocator = MultipleLocator(0.01)
    majorLocator = MultipleLocator(0.02)
    ax[1].yaxis.set_minor_locator(minorLocator)
    ax[1].yaxis.set_major_locator(majorLocator)


    ax[2].set_ylim(-0.19,0.11)
    ax[2].set_yticks([-0.15,-0.10,-0.05,0.00,0.05,0.10])
    minorLocator = MultipleLocator(0.01)
    ax[2].yaxis.set_minor_locator(minorLocator)


    ax[1] .text(0.05, 0.80, r'\boldmath$A_{U \perp}^{\sin(\phi_{R \perp} + \phi_S) \sin(\theta)}$',transform=ax[1].transAxes,size=35)

    ax[1].axhline(0,0,1,color='black',ls='--',alpha=0.5)
    ax[2].axhline(0,0,1,color='black',ls='--',alpha=0.5)

    handles,labels = [], []
    if 2001 in hand: handles.append(hand[2001])
    handles.append((thy_band,thy_plot))
    if 2001 in hand: labels.append(r'\textbf{\textrm{HERMES}}') 
    labels.append(r'\textbf{\textrm{JAM}}') 
    ax[1].legend(handles,labels,frameon=False,fontsize=22,loc='upper right',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    handles,labels = [], []
    if 2101 in hand: handles.append(hand[2101])
    if 2111 in hand: handles.append(hand[2111])
    if 2101 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$p$}}') 
    if 2111 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$D$}}') 
    ax[2].legend(handles,labels,frameon=False,fontsize=22,loc='lower left',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    py.tight_layout()
    py.subplots_adjust(hspace=0,wspace=0.20)


    checkdir('%s/gallery'%wdir)
    filename='%s/gallery/sidis-M'%wdir
    if mode==1: filename+='-bands'
    filename+='.png'

    py.savefig(filename)
    print('Saving SIDIS plot to %s'%filename)

def plot_sidis_z(wdir,mode):

    print('\ngenerating dihadron SIDIS plot from %s'%(wdir))
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
    if reaction not in predictions['reactions']: return
    flag = True
    if 2002 in predictions['reactions'][reaction]: flag = False 
    if 2102 in predictions['reactions'][reaction]: flag = False 
    if 2112 in predictions['reactions'][reaction]: flag = False 
    if flag: return

    conf['aux']=aux.AUX()
    replicas=core.get_replicas(wdir)
    core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   
   
    jar=load('%s/data/jar-%d.dat'%(wdir,istep))
    replicas=jar['replicas']

    data = predictions['reactions'][reaction]

    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc)

    #--get theory by seperating solutions and taking mean
    for idx in data:
        predictions = copy.copy(data[idx]['prediction-rep'])
        for ic in range(nc):
            predictions_ic = [predictions[i] for i in range(len(predictions)) if cluster[i] == ic]
            data[idx]['thy-%d'%ic]  = np.mean(predictions_ic,axis=0)
            data[idx]['dthy-%d'%ic] = np.std(predictions_ic,axis=0)


    nrows,ncols=1,2
    fig = py.figure(figsize=(ncols*8,nrows*5))
    ax = {}
    for i in range(2):
        ax[i+1] = py.subplot(nrows,ncols,i+1)

    #######################
    #--plot absolute values
    #######################

    hand = {}
    #--plot data
    for idx in data:
        if   idx==2002: i,color = 1,'darkgreen'
        elif idx==2102: i,color = 2,'firebrick'
        elif idx==2112: i,color = 2,'darkblue'
        else: continue        
    
        x   = data[idx]['x']
        z   = data[idx]['z']
        xdo = data[idx]['xdo']
        xup = data[idx]['xup']
        M = data[idx]['M']
        values = data[idx]['value']
        alpha  = data[idx]['alpha']
        thy = data[idx]['thy-%d'%ic]
        std = data[idx]['dthy-%d'%ic]

        hand[idx] = ax[i].errorbar(z,values,yerr=alpha,color=color,fmt='o',ms=2.0,capsize=3.0)
 
        if mode==0:
            for k in range(len(predictions_ic)):
                thy_plot ,= ax[i].plot(z,predictions_ic[k],color='black',lw=1.0,alpha=0.5)

        if mode==1:
            down = thy - std
            up   = thy + std
            thy_plot ,= ax[i].plot(z,thy,color=color)
            thy_band  = ax[i].fill_between(z,down,up,color=color,alpha=0.4)


    ax[1].set_xlim(0.00,1.00)
    #ax[1].set_xticks([0.05,0.10,0.15])
    #minorLocator = MultipleLocator(0.01)
    #ax[1].xaxis.set_minor_locator(minorLocator)

    ax[2].set_xlim(0.00,1.00)
    for i in range(2):
        ax[i+1].tick_params(axis='both',which='both',top=True,right=True,labelbottom=False,direction='in',labelsize=30)
        ax[i+1].xaxis.set_tick_params(which='major',length=6)
        ax[i+1].xaxis.set_tick_params(which='minor',length=3)
        ax[i+1].yaxis.set_tick_params(which='major',length=6)
        ax[i+1].yaxis.set_tick_params(which='minor',length=3)

    for i in range(2):
        ax[i+1].tick_params(labelbottom=True)
        ax[i+1].set_xlabel(r'\boldmath$z$',size=30)
        ax[i+1].xaxis.set_label_coords(0.95,-0.02)
        ax[i+1].tick_params(axis='x',which='major',pad=8)

    ax[1].set_ylim(-0.02,0.07)
    minorLocator = MultipleLocator(0.01)
    majorLocator = MultipleLocator(0.02)
    ax[1].yaxis.set_minor_locator(minorLocator)
    ax[1].yaxis.set_major_locator(majorLocator)


    ax[2].set_ylim(-0.19,0.11)
    ax[2].set_yticks([-0.15,-0.10,-0.05,0.00,0.05,0.10])
    minorLocator = MultipleLocator(0.01)
    ax[2].yaxis.set_minor_locator(minorLocator)


    ax[1] .text(0.05, 0.80, r'\boldmath$A_{U \perp}^{\sin(\phi_{R \perp} + \phi_S) \sin(\theta)}$',transform=ax[1].transAxes,size=35)

    ax[1].axhline(0,0,1,color='black',ls='--',alpha=0.5)
    ax[2].axhline(0,0,1,color='black',ls='--',alpha=0.5)

    handles,labels = [], []
    if 2002 in hand: handles.append(hand[2002])
    handles.append((thy_band,thy_plot))
    if 2002 in hand: labels.append(r'\textbf{\textrm{HERMES}}') 
    labels.append(r'\textbf{\textrm{JAM}}') 
    ax[1].legend(handles,labels,frameon=False,fontsize=22,loc='upper right',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    handles,labels = [], []
    if 2102 in hand: handles.append(hand[2102])
    if 2112 in hand: handles.append(hand[2112])
    if 2102 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$p$}}') 
    if 2112 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$D$}}') 
    ax[2].legend(handles,labels,frameon=False,fontsize=22,loc='lower left',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    py.tight_layout()
    py.subplots_adjust(hspace=0,wspace=0.20)


    checkdir('%s/gallery'%wdir)
    filename='%s/gallery/sidis-z'%wdir
    if mode==1: filename+='-bands'
    filename+='.png'

    py.savefig(filename)
    print('Saving SIDIS plot to %s'%filename)


#--for predictions
def plot_mult(wdir,mode):

    print('\ngenerating dihadron SIDIS plot from %s'%(wdir))
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
    if reaction not in predictions['reactions']: return
    flag = True
    if 7000 in predictions['reactions'][reaction]: flag = False 
    if 7001 in predictions['reactions'][reaction]: flag = False 
    if flag: return

    conf['aux']=aux.AUX()
    replicas=core.get_replicas(wdir)
    core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   
   
    jar=load('%s/data/jar-%d.dat'%(wdir,istep))
    replicas=jar['replicas']

    data = predictions['reactions'][reaction]

    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc)

    #--get theory by seperating solutions and taking mean
    for idx in data:
        predictions = copy.copy(data[idx]['prediction-rep'])
        for ic in range(nc):
            predictions_ic = [predictions[i] for i in range(len(predictions)) if cluster[i] == ic]
            data[idx]['thy-%d'%ic]  = np.mean(predictions_ic,axis=0)
            data[idx]['dthy-%d'%ic] = np.std(predictions_ic,axis=0)


    nrows,ncols=2,3
    fig = py.figure(figsize=(ncols*8,nrows*5))
    ax = {}
    for i in range(6):
        ax[i+1] = py.subplot(nrows,ncols,i+1)

    #######################
    #--plot absolute values
    #######################

    hand = {}
    #--plot data
    for idx in data:

        BIN = data[idx]['binning']
        bins = np.unique(BIN)
 
        Q2 = data[idx]['Q2']
        z  = data[idx]['z']
        x  = data[idx]['x']
        M  = data[idx]['M']
        values = data[idx]['value']
        alpha  = data[idx]['alpha']
        thy = data[idx]['thy-%d'%ic]
        std = data[idx]['dthy-%d'%ic]

        #hand[idx] = ax[i].errorbar(x,values,yerr=alpha,color=color,fmt='o',ms=2.0,capsize=3.0)
 
        #if mode==0:
        #    for k in range(len(predictions_ic)):
        #        thy_plot ,= ax[i].plot(z,predictions_ic[k],color='black',lw=1.0,alpha=0.5)

        if mode==1:
            down = thy - std
            up   = thy + std
            for j in bins:
                if idx==7001 and j == 1: i,color = 1, 'black'
                if idx==7001 and j == 2: i,color = 1, 'red'
                if idx==7001 and j == 3: i,color = 1, 'green'
                if idx==7001 and j == 4: i,color = 2, 'black'
                if idx==7001 and j == 5: i,color = 2, 'red'
                if idx==7001 and j == 6: i,color = 2, 'green'
                if idx==7001 and j == 7: i,color = 3, 'black'
                if idx==7001 and j == 8: i,color = 3, 'red'
                if idx==7001 and j == 9: i,color = 3, 'green'
                if idx==7000 and j == 1: i,color = 4, 'black'
                if idx==7000 and j == 2: i,color = 4, 'red'
                if idx==7000 and j == 3: i,color = 4, 'green'
                if idx==7000 and j == 4: i,color = 5, 'black'
                if idx==7000 and j == 5: i,color = 5, 'red'
                if idx==7000 and j == 6: i,color = 5, 'green'
                if idx==7000 and j == 7: i,color = 6, 'black'
                if idx==7000 and j == 8: i,color = 6, 'red'
                if idx==7000 and j == 9: i,color = 6, 'green'
                thy_plot ,= ax[i].plot(z[BIN==j],thy[BIN==j],color=color)
                thy_band  = ax[i].fill_between(z[BIN==j],down[BIN==j],up[BIN==j],color=color,alpha=0.4)


    for i in range(6):
        ax[i+1].tick_params(axis='both',which='both',top=True,right=True,labelbottom=False,direction='in',labelsize=30)
        ax[i+1].xaxis.set_tick_params(which='major',length=6)
        ax[i+1].xaxis.set_tick_params(which='minor',length=3)
        ax[i+1].yaxis.set_tick_params(which='major',length=6)
        ax[i+1].yaxis.set_tick_params(which='minor',length=3)

    for i in range(6):
        ax[i+1].tick_params(labelbottom=True)
        ax[i+1].set_xlabel(r'\boldmath$z$',size=30)
        ax[i+1].xaxis.set_label_coords(0.95,-0.02)
        ax[i+1].tick_params(axis='x',which='major',pad=8)
        ax[i+1].set_xlim(0.20,1.00)
        ax[i+1].set_xticks([0.4,0.6,0.8])
        minorLocator = MultipleLocator(0.1)
        ax[i+1].xaxis.set_minor_locator(minorLocator)
        ax[i+1].semilogy()
        ax[i+1].set_ylim(2e-3,5)

    for i in [2,3,5,6]:
        ax[i].tick_params(labelleft=False)

    for i in [1,2,3]:
        ax[i].tick_params(labelbottom=False)

    ax[1].set_ylabel(r'\boldmath$M_D^{\pi^+ \pi^-} ~ [1/{\rm GeV}]$',size=30)
    ax[4].set_ylabel(r'\boldmath$M_p^{\pi^+ \pi^-} ~ [1/{\rm GeV}]$',size=30)
    

    #minorLocator = MultipleLocator(0.01)
    #majorLocator = MultipleLocator(0.02)
    #ax[1].yaxis.set_minor_locator(minorLocator)
    #ax[1].yaxis.set_major_locator(majorLocator)

    #ax[1] .text(0.05, 0.80, r'\boldmath$A_{U \perp}^{\sin(\phi_{R \perp} + \phi_S) \sin(\theta)}$',transform=ax[1].transAxes,size=35)


    #handles,labels = [], []
    #if 3000 in hand: handles.append(hand[3000])
    #handles.append((thy_band,thy_plot))
    #if 3000 in hand: labels.append(r'\textbf{\textrm{HERMES}}') 
    #labels.append(r'\textbf{\textrm{JAM}}') 
    #ax[1].legend(handles,labels,frameon=False,fontsize=22,loc='upper right',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    #handles,labels = [], []
    #if 3001 in hand: handles.append(hand[3001])
    #if 3002 in hand: handles.append(hand[3002])
    #if 3001 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$p$}}') 
    #if 3002 in hand: labels.append(r'\textbf{\textrm{COMPASS \boldmath$D$}}') 
    #ax[2].legend(handles,labels,frameon=False,fontsize=22,loc='lower left',handletextpad = 0.2, handlelength = 1.0, labelspacing=0.7)

    py.tight_layout()
    py.subplots_adjust(hspace=0.01,wspace=0.01)


    checkdir('%s/gallery'%wdir)
    filename='%s/gallery/sidis_mult'%wdir
    if mode==1: filename+='-bands'
    filename+='.png'

    py.savefig(filename)
    print('Saving SIDIS multiplicity plot to %s'%filename)

    
def plot_EIC_4D(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating EIC 4D %s pion plot from %s'%(obs,wdir))
        nrows,ncols=10,7
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
            idx = 2110000
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue

            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            Q2 = data[idx]['Q2']
            sQ2 = np.sort(np.unique(Q2))
            print(sQ2)
            for _Q2 in sQ2:
                fig = py.figure(figsize=(ncols*5.0,nrows*4.0))
                axs,axLs = {},{}
                for i in range(N):
                    axs[i+1]=py.subplot(nrows,ncols,i+1)
                    divider = make_axes_locatable(axs[i+1])
    #                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
    #                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                    axs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].set_xlim(0.15,0.9)
    #                     axLs[i+1].spines['left'].set_visible(False)
    #                     axLs[i+1].yaxis.set_ticks_position('right')
    #                     py.setp(axLs[i+1].get_xticklabels(),visible=True)

                    axs[i+1].spines['right'].set_visible(False)
                hand = {}
                thy  = {}
                thy2 = {}
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
    #             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',3.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                sX = np.sort(X)
                sZ = np.sort(np.unique(Z))
                sQ2 = np.sort(np.unique(Q2))
                sMh = np.sort(np.unique(Mh))
                j = 1
                for _Mh in sMh:
                    for _z in sZ:
                        npts = len(data[idx]['x'])
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy,= axs[j].plot(_X,mean,color='darkblue',zorder=10)
#                         axLs[j].plot(_X,mean,color='red')
        
                        thy2 = axs[j].fill_between(_X,do,up,color='blue',edgecolor='none',alpha=0.5,zorder=10)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        hand = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        if j in range(1,ncols+1):
                            title=r'\boldmath$ z = %0.2f$'%(_z)
                            axs[j].set_title(title, fontsize=25)
                        if j in [ncols*(i+1) for i in range(nrows)]:
                            ylabel = r'\boldmath$ M_h = %.2f$'%(_Mh)
                            
                            axs[j].set_ylabel(ylabel, fontsize=25, rotation=270, verticalalignment='bottom')
                            axs[j].yaxis.set_label_position('right')
                            axs[j].yaxis.set_label_coords(1.1, 0.5)
                        j += 1
            
            
        ##############################################
   
                if flag: continue
                for i in range(N):
                    axs[i+1].set_xlim(1e-5,1)
                    axs[i+1].semilogx()

                    axs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
                    axs[i+1].tick_params(axis='both', which='minor', top=True, direction='in',labelsize=30,length=4)
                    axs[i+1].tick_params(axis='x',    which='major', pad = 8,)
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8, right=False)
                    
#                     axLs[i+1].set_xlim(0.15,0.9)
                    axs[i+1].set_ylim(-6,6)
#                     axLs[i+1].set_ylim(-15,15)
                    minorLocator = MultipleLocator(1)
                    axs[i+1].yaxis.set_minor_locator(minorLocator)
                    majorLocator = MultipleLocator(5)
                    axs[i+1].yaxis.set_major_locator(majorLocator)
                    l=[]
                    for j in range(21):
                        if j == 6:
                            l.append(-25)
                        elif j == 16:
                            l.append(25)
                        else:
                            l.append('')
                    axs[i+1].set_yticklabels(l)
                    
        ##################################################################
                print(_Q2)
                wdir1 = wdir
                wdir = wdir2
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                print(data[idx]['M'])
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',9.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                j=1
                npts = len(X)
                for _Mh in sMh:
                    for _z in sZ:
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy3 ,= axs[j].plot(_X,mean,color='red')
#                         axLs[j].plot(_X,mean,color='red')
                        thy4 = axs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        # hand1 = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        j += 1
                wdir = wdir1
                    
                    
                    
                    
                    
                    
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8)
#                     axLs[i+1].set_xticks([0.3,0.5,0.7])
#                     axLs[i+1].set_xticklabels([])
                    #axLs[i+1].set_xticklabels([r'$0.2$',r'$0.3$'])
#                     minorLocator = MultipleLocator(0.05)
#                     axLs[i+1].xaxis.set_minor_locator(minorLocator)

                for i in range(1,N+1):
                    if i not in [ncols*i+1 for i in range(nrows)]: 
                        axs[i].tick_params(labelleft=False)

                for i in range(1,N+1):
                    if i not in range(ncols*(nrows-1)+1,N+1):
                        axs[i].tick_params(labelbottom=False)

                for i in range(ncols*(nrows-1)+1,N+1): 
                    axs[i].set_xlabel(r'\boldmath{$x$}',size=35)
                    axs[i].xaxis.set_label_coords(0.93, -0.02)
                    axs[i].set_xticks([0.01,0.1])
                    axs[i].set_xticklabels([r'$10^{-2}$',r'$0.1$'])
        
                for i in [ncols*j for j in range(1,nrows+1)]:
                    axs[i].spines['right'].set_visible(True)
                

                axs[1].text(0.05,0.07,r'\boldmath$A_{UT}  (\%)$', size=40, transform=axs[1].transAxes)
                handles=[(thy,thy2),hand,(thy3,thy4)]
                labels=['JAMDiFF+EIC','EIC pseudo-data','JAMDiFF']
                ##############################################
                py.tight_layout()
                py.subplots_adjust(bottom = 0.05, left=None, right=0.97, top=None, wspace=0.02, hspace=0.02)


                filename = '%s/gallery/EIC-dihadron_sidis/%i/Q2=%.2f.png'%(wdir1,idx,_Q2)
                checkdir('%s/gallery'%wdir1)
                try: 
                    py.savefig(filename)
                except:
                    try:
                        os.mkdir('%s/gallery/EIC-dihadron_sidis'%(wdir1))
                    except:
                        pass
                    try:
                        os.mkdir('%s/gallery/EIC-dihadron_sidis/%i'%(wdir1,idx))
                    except:
                        pass
                py.savefig(filename)
                print('Saving SIDIS EIC 4D %s plot to %s'%(obs,filename))


# For 1D Binning such as CLAS

def plot_CLAS(wdir,wdir2,mode=1):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating CLAS  %s proton plot from %s'%(obs,wdir))
        nrows,ncols=1,1
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
            load_config('%s/input.py'%wdir2)
            istep2=core.get_istep()
            predictions2 = load('%s/data/predictions-%d.dat'%(wdir2,istep2))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
#             idx = 90000
            idx = 2116
            idx2 = idx
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue
            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            data2 = predictions2['reactions'][reaction]
            #--get theory by seperating solutions and taking mean
            predictions_ = copy.copy(data[idx]['prediction-rep'])
            predictions2 = copy.copy(data2[idx2]['prediction-rep'])
            
            data[idx]['thy']  = np.mean(predictions_,axis=0)
            data[idx]['dthy'] = np.std(predictions_,axis=0)
            data2[idx2]['thy']  = np.mean(predictions2,axis=0)
            data2[idx2]['dthy'] = np.std(predictions2,axis=0)
            values = predictions['reactions'][reaction][idx]['value']

            color2,fmt,mfc,ms  = 'red', 'o', 'red',9.0
            color,fmt2,mfc2,ms2  = 'blue', 's', 'blue',9.0
        
            
            X = data[idx]['x']
            sX = np.sort(X)

            fig = py.figure(figsize=(70,40))
            axs,axLs = {},{}
            for i in range(N):
                axs[i+1]=py.subplot(nrows,ncols,i+1)
                divider = make_axes_locatable(axs[i+1])
#                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
#                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                axs[i+1].axhline(y=0,linestyle='--',color='0.2')
            hand = {}
            hand2 = {}
            thy  = {}
            thy2 = {}
            thy_f = {}
            thy_f2 = {}

            npts = len(data[idx]['x'])
            mean  = 100*data[idx]['thy']
            std  = 100*data[idx]['dthy']
            values  = 100*values
            alpha  = 100*data[idx]['alpha']
            alpha2 = 100*data2[idx2]['alpha']
            print(alpha/alpha2)
            up = mean + std
            do = mean - std
            
            npts2 = len(data2[idx2]['x'])
            mean2  = 100*data2[idx2]['thy']
            std2  = 100*data2[idx2]['dthy']
            alpha2  = 100*data2[idx2]['alpha']
            up2 = mean2 + std2
            do2 = mean2 - std2
            j=1

            # thy[had] ,= axs[j].plot(X,mean,color=color,zorder=3)
#                         axLs[j].plot(_X,mean,color='red')
            if mode==1:
                thy_f[had] = axs[j].fill_between(X,do,up,color=color,edgecolor='none',alpha=0.5,zorder=3)
        
            # thy2[had] ,= axs[j].plot(X,mean2,color=color2,zorder=2)

                thy_f2[had] = axs[j].fill_between(X,do2,up2,color=color2,edgecolor='none',alpha=0.6,zorder=2)
            elif mode==0:
                for rep in predictions_:
                    thy_f[had] = axs[j].plot(X,rep*100,color=color,alpha=0.5,zorder=3)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                for rep in predictions2:
                    thy_f2[had] = None

            hand2[had] = axs[j].errorbar(X,values,alpha,fmt=fmt,color='black',alpha=1, markerfacecolor='black',markersize=40,capsize=20.0,elinewidth=5.0,zorder=4)
            axs[j].set_ylabel('', fontsize=200, rotation=90)
            # axs[j].yaxis.set_label_position('left')
            # axs[j].yaxis.set_label_coords(-0.06,0.83)

            minorLocator = MultipleLocator(0.25)
            axs[j].yaxis.set_minor_locator(minorLocator)
            majorLocator = MultipleLocator(1)
            axs[i+1].yaxis.set_major_locator(majorLocator)

           

    ##############################################

            if flag: continue
            for i in range(N):
                axs[i+1].set_xlim(0.105,0.45)

                
                # axs[i+1].set_xlim(1e-4,0.09)
                # axs[i+1].semilogx()
                # axs[i+1].set_ylim(-5,1)

                
                axs[i+1].tick_params(axis='both', which='major', top=True, left = True, right=True, direction='in',labelsize=190,length=60,width=3)
                axs[i+1].tick_params(axis='both', which='minor', top=True, left = True, right=True, direction='in',labelsize=190,length=30,width=2)
                axs[i+1].tick_params(axis='x',    which='major', pad = 25,)

                minorLocator = MultipleLocator(0.02)
                axs[i+1].xaxis.set_minor_locator(minorLocator)
                majorLocator = MultipleLocator(0.1)
                axs[i+1].xaxis.set_major_locator(majorLocator)
                i = 1
            
            axs[i].set_xlabel(r'\boldmath{$x_{\text{bj}}$}',size=300)
            axs[i].xaxis.set_label_coords(0.96,0)
       
            for spine in axs[1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(3)

            handles,labels = [],[]
            handles.append(thy_f2[had])
            handles.append(thy_f[had])
            handles.append(hand2[had])
            labels.append(r'\textrm{\textbf{JAMDiFF}}')
            labels.append(r'\textrm{\textbf{+CLAS12(p)}}')
            labels.append(r'\textrm{\textbf{CLAS12 Pseudo-data}}')
            axs[1].legend(handles,labels,loc='upper left',fontsize=160,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0,bbox_to_anchor=(0,0.97))
            axs[1].text(0.77,0.1,r'$\boldsymbol{A_{UT}^p(\%)}$',transform=axs[1].transAxes, size=220)
            ##############################################
            py.tight_layout()
            axs[1].set_ylim(-8,-2.2)
            py.subplots_adjust(bottom = 0.1, left=0.1,right=0.95, top=None, wspace=0.02, hspace=0.02)


            filename = '%s/gallery/CLAS-A_UT-%s.png'%(wdir,mode)
            checkdir('%s/gallery'%wdir)
            py.savefig(filename)
            print('Saving SIDIS HERMES 3D %s plot to %s'%(obs,filename))


def plot_ratio(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating CLAS  %s proton plot from %s'%(obs,wdir))
        nrows,ncols=1,1
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
            load_config('%s/input.py'%wdir2)
            istep2=core.get_istep()
            predictions2 = load('%s/data/predictions-%d.dat'%(wdir2,istep2))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
#             idx = 90000
            idx = 2116
            idx2 = idx
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue
            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            data2 = predictions2['reactions'][reaction]
            #--get theory by seperating solutions and taking mean
            predictions_ = copy.copy(data[idx]['prediction-rep'])
            predictions2 = copy.copy(data2[idx2]['prediction-rep'])
            data[idx]['thy']  = np.mean(predictions_,axis=0)
            data[idx]['dthy'] = np.std(predictions_,axis=0)
            data2[idx2]['thy']  = np.mean(predictions2,axis=0)
            data2[idx2]['dthy'] = np.std(predictions2,axis=0)
            values = predictions['reactions'][reaction][idx]['value']

            color2,fmt,mfc,ms  = 'red', 'o', 'red',9.0
            color,fmt2,mfc2,ms2  = 'blue', 's', 'blue',9.0
        
            
            X = data[idx]['x']
            sX = np.sort(X)

            fig = py.figure(figsize=(70,40))
            axs,axLs = {},{}
            for i in range(N):
                axs[i+1]=py.subplot(nrows,ncols,i+1)
                divider = make_axes_locatable(axs[i+1])
#                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
#                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                axs[i+1].axhline(y=0,linestyle='--',color='0.2')
            hand = {}
            hand2 = {}
            thy  = {}
            thy2 = {}
            thy_f = {}
            thy_f2 = {}

            npts = len(data[idx]['x'])
            mean  = 100*data[idx]['thy']
            std  = 100*data[idx]['dthy']
            values  = 100*values
            alpha  = 100*data[idx]['alpha']
            alpha2 = 100*data2[idx2]['alpha']
            print(alpha/alpha2)
            up = mean + std
            do = mean - std
            
            npts2 = len(data2[idx2]['x'])
            mean2  = 100*data2[idx2]['thy']
            std2  = 100*data2[idx2]['dthy']
            alpha2  = 100*data2[idx2]['alpha']
            up2 = mean2 + std2
            do2 = mean2 - std2
            j=1

            # thy[had] ,= axs[j].plot(X,mean,color=color,zorder=3)
#                         axLs[j].plot(_X,mean,color='red')

            thy_f[had] = axs[j].plot(X,std/std2,color=color,alpha=0.5,zorder=3)

            hand2[had] = axs[j].plot(X,alpha/alpha2,color=color,alpha=0.5,zorder=3,linestyle='--')
            axs[j].set_ylabel('', fontsize=200, rotation=90)
            # axs[j].yaxis.set_label_position('left')
            # axs[j].yaxis.set_label_coords(-0.06,0.83)

            # minorLocator = MultipleLocator(0.25)
            # axs[j].yaxis.set_minor_locator(minorLocator)
            # majorLocator = MultipleLocator(1)
            # axs[i+1].yaxis.set_major_locator(majorLocator)

           

    ##############################################

            if flag: continue
            for i in range(N):
                axs[i+1].set_xlim(0.105,0.45)

                
                # axs[i+1].set_xlim(1e-4,0.09)
                # axs[i+1].semilogx()
                # axs[i+1].set_ylim(-5,1)

                
                axs[i+1].tick_params(axis='both', which='major', top=True, left = True, right=True, direction='in',labelsize=190,length=60,width=3)
                axs[i+1].tick_params(axis='both', which='minor', top=True, left = True, right=True, direction='in',labelsize=190,length=30,width=2)
                axs[i+1].tick_params(axis='x',    which='major', pad = 25,)

                minorLocator = MultipleLocator(0.02)
                axs[i+1].xaxis.set_minor_locator(minorLocator)
                majorLocator = MultipleLocator(0.1)
                axs[i+1].xaxis.set_major_locator(majorLocator)
                i = 1
            
            axs[i].set_xlabel(r'\boldmath{$x_{\text{bj}}$}',size=300)
            axs[i].xaxis.set_label_coords(0.96,0)
       
            for spine in axs[1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(3)

            handles,labels = [],[]
            # handles.append(thy_f2[had])
            handles.append(thy_f[had])
            handles.append(hand2[had])
            labels.append(r'\textrm{\textbf{bands}}')
            labels.append(r'\textrm{\textbf{errorbars}}')
            axs[1].legend(handles,labels,loc='best',fontsize=160,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0)
            # axs[1].text(0.77,0.1,r'$\boldsymbol{A_{UT}^p(\%)}$',transform=axs[1].transAxes, size=220)
            ##############################################
            py.tight_layout()
            # axs[1].set_ylim(-8,-2.2)
            py.subplots_adjust(bottom = 0.1, left=0.1,right=0.95, top=None, wspace=0.02, hspace=0.02)


            filename = '%s/gallery/ratio-A_UT.png'%(wdir)
            checkdir('%s/gallery'%wdir)
            py.savefig(filename)
            print('Saving SIDIS HERMES 3D %s plot to %s'%(obs,filename))

            

# For 4D binning to plot 1D only
def plot_SoLID(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating CLAS  %s proton plot from %s'%(obs,wdir))
        nrows,ncols=1,1
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
            load_config('%s/input.py'%wdir2)
            istep2=core.get_istep()
            predictions2 = load('%s/data/predictions-%d.dat'%(wdir2,istep2))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
#             idx = 90000
            idx = 2117
            idx2 = idx
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue
            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            data2 = predictions2['reactions'][reaction]
            #--get theory by seperating solutions and taking mean
            predictions_ = copy.copy(data[idx]['prediction-rep'])
            predictions2_ = copy.copy(data2[idx2]['prediction-rep'])
            data[idx]['thy']  = np.mean(predictions_,axis=0)
            data[idx]['dthy'] = np.std(predictions_,axis=0)
            data2[idx2]['thy']  = np.mean(predictions2_,axis=0)
            data2[idx2]['dthy'] = np.std(predictions2_,axis=0)
            values = predictions2['reactions'][reaction][idx]['value']

            color2,fmt,mfc,ms  = 'red', 'o', 'red',9.0
            color,fmt2,mfc2,ms2  = 'blue', 's', 'blue',9.0
        
            
            X = data[idx]['x']
            Z = data[idx]['z']
            Q2 = data[idx]['Q2']
            Mh = data[idx]['M']
            sX = np.sort(X)
            sZ = np.sort(np.unique(Z))
            sQ2 = np.sort(np.unique(Q2))
            sMh = np.sort(np.unique(Mh))
            j = 1
            _Q2 = 1.625
            _Mh = 0.325
            _z = 0.445
            print(_Q2,_Mh,_z)
            npts = len(data[idx]['x'])
            mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            up = mean + std
            do = mean - std

            X = data2[idx2]['x']
            Z = data2[idx2]['z']
            Q2 = data2[idx2]['Q2']
            Mh = data2[idx2]['M']
            sX = np.sort(X)
            sZ = np.sort(np.unique(Z))
            sQ2 = np.sort(np.unique(Q2))
            sMh = np.sort(np.unique(Mh))
            npts = len(data2[idx]['x'])
            value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            mean2  = 100*np.array([data2[idx2]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            std2  = 100*np.array([data2[idx2]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            alpha2  = 100*np.array([data2[idx2]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            _X2  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
            up2 = mean2 + std2
            do2 = mean2 - std2

            fig = py.figure(figsize=(70,40))
            axs,axLs = {},{}
            for i in range(N):
                axs[i+1]=py.subplot(nrows,ncols,i+1)
                divider = make_axes_locatable(axs[i+1])
#                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
#                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                axs[i+1].axhline(y=0,linestyle='--',color='0.2')
            hand = {}
            hand2 = {}
            thy  = {}
            thy2 = {}
            thy_f = {}
            thy_f2 = {}

            

            j=1

            # thy[had] ,= axs[j].plot(_X,mean,color=color,zorder=3)

            thy_f[had] = axs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5,zorder=3)
        
            # thy2[had] ,= axs[j].plot(_X2,mean2,color=color2,zorder=2)

            thy_f2[had] = axs[j].fill_between(_X2,do2,up2,color=color2,edgecolor='none',alpha=0.6,zorder=2)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)

            hand2[had] = axs[j].errorbar(_X2,value,alpha2,fmt=fmt,color='black',alpha=1, markerfacecolor='black',markersize=40,capsize=20.0,elinewidth=5.0,zorder=4)
            
            axs[j].set_ylabel('', fontsize=200, rotation=90)
            # axs[j].yaxis.set_label_position('left')
            # axs[j].yaxis.set_label_coords(-0.02,0.85)

            minorLocator = MultipleLocator(0.25)
            axs[j].yaxis.set_minor_locator(minorLocator)
            majorLocator = MultipleLocator(1)
            axs[i+1].yaxis.set_major_locator(majorLocator)
            

    ##############################################

            if flag: continue
            for i in range(N):
                axs[i+1].set_xlim(0.085,0.347)

                axs[i+1].tick_params(axis='both', which='major', top=True, left = True, right=True, direction='in',labelsize=190,length=60,width=3)
                axs[i+1].tick_params(axis='both', which='minor', top=True, left = True, right=True, direction='in',labelsize=190,length=30,width=2)
                axs[i+1].tick_params(axis='x',    which='major', pad = 25,)

                minorLocator = MultipleLocator(0.01)
                axs[i+1].xaxis.set_minor_locator(minorLocator)
                majorLocator = MultipleLocator(0.05)
                axs[i+1].xaxis.set_major_locator(majorLocator)
                i = 1
            
            axs[i].set_xlabel(r'$\boldsymbol{x_{\text{bj}}}$',size=300)
            axs[i].xaxis.set_label_coords(0.95,0.01)
            axs[i].text(0.151,-1.8 ,r'$\mu^2 = 1.625$ \textrm{GeV}' + r'$^2$',fontweight='bold',size=120)
            axs[i].text(0.1485,-2.1 ,r'$M_h = 0.325$ \textrm{GeV}',fontweight='bold',size=120)
            axs[i].text(0.1545,-2.4 ,r'$z=0.445$',fontweight='bold',size=120)

            axs[i].text(0.7,0.1 ,r'$\boldsymbol{A_{UT}^{^3\mathrm{He}}(\%)}$',fontweight='bold',size=200,transform=axs[i].transAxes)
            
            for spine in axs[1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(3)

            handles,labels = [],[]
            handles.append(thy_f2[had])
            handles.append(thy_f[had])
            handles.append(hand2[had])
            labels.append(r'\textrm{\textbf{JAMDiFF}}')
            labels.append(r'$\boldsymbol{\mathrm{+SoLID\ (^{3}He)}}$')
            labels.append(r'\textrm{\textbf{SoLID Pseudo-data}}')
            axs[1].legend(handles,labels,loc='upper left',fontsize=130,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0,bbox_to_anchor=(0.04,1))
            # axs[1].text(0.5,0.85,r'\textbf{\textrm{Helium}}',transform=axs[1].transAxes, size=130)
            ##############################################
            py.tight_layout()
            # axs[1].set_ylim(-7.6,-2.2)
            py.subplots_adjust(bottom = 0.1, left=0.1,right=0.95, top=None, wspace=0.02, hspace=0.02)


            filename = '%s/gallery/SoLID-A_UT.png'%(wdir)
            checkdir('%s/gallery'%wdir)
            py.savefig(filename)
            print('Saving SIDIS SoLID 1D %s plot to %s'%(obs,filename))




# --------------------------------------------------------------------------------------------------------------------
# def plot_chi2(wdir):
#     OBS  = ['A_UT']
#     HADS = ['had']

#     for obs in OBS:
#         print('generating SIDIS HERMES 3D %s pion plot from %s'%(obs,wdir))
#         nrows,ncols=10,8
#         N = nrows*ncols
        
#         for had in HADS:
#             load_config('%s/input.py'%wdir)
#             istep=core.get_istep()
# #             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
#             predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

#             if reaction not in predictions['reactions']: return
#             flag = True
#             idx = 2114
#             if idx in predictions['reactions'][reaction]: flag = False 
#             if flag: continue

#             conf['aux']=aux.AUX()
#             replicas=core.get_replicas(wdir)
#             core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

#             data = predictions['reactions'][reaction]
# #             print(np.mean(data[idx]['shift-rep'],axis=0))
#             #--get theory by seperating solutions and taking mean
#             predictions = copy.copy(data[idx]['prediction-rep'])
#             data[idx]['thy']  = np.mean(predictions,axis=0)
#             data[idx]['dthy'] = np.std(predictions,axis=0)
#             values = data[idx]['value']
# #             values = np.mean(predictions,axis=0)
#             color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',9.0 
# #             chi2 = np.mean(data[idx]['shift-rep'],axis=0)/data[idx]['alpha']
#             chi2 = ((data[idx]['thy']-values)/data[idx]['alpha'])**2
#             print(len(chi2))
#             X = data[idx]['x']
#             Z = data[idx]['z']
#             Q2 = data[idx]['Q2']
#             Mh = data[idx]['M']
#             sX = np.sort(X)
#             schi2 = np.sort(chi2)
#             sZ = np.sort(np.unique(Z))
#             sQ2 = np.sort(np.unique(Q2))
#             sMh = np.sort(np.unique(Mh))
#             dQ2 = int(len(Q2)/9)-1
# #             create lists of 10 equally spaced elements of kinematics

# #             Q2s = np.array([sQ2[dQ2*i]for i in range(10)])
#             dZ = int(len(Z)/9)-1
# #             Zs = np.array([sZ[dZ*i]for i in range(10)])
#             dMh = int(len(Mh)/9)-1
# #             Mhs = np.array([sMh[dMh*i]for i in range(10)])
#             for _Q2 in sQ2:
#                 print(_Q2)
#                 j = 1
#                 fig = py.figure(figsize=(ncols*5.0,nrows*4.0))
#                 axs,axLs = {},{}
#                 for i in range(N):
#                     axs[i+1]=py.subplot(nrows,ncols,i+1)
#                     divider = make_axes_locatable(axs[i+1])
# #                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
# #                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
#                     axs[i+1].axhline(y=0,linestyle='--',color='0.2')
# #                     axLs[i+1].axhline(y=0,linestyle='--',color='0.2')
# #                     axLs[i+1].set_xlim(0.15,0.9)
# #                     axLs[i+1].spines['left'].set_visible(False)
# #                     axLs[i+1].yaxis.set_ticks_position('right')
# #                     py.setp(axLs[i+1].get_xticklabels(),visible=True)

#                     axs[i+1].spines['right'].set_visible(False)
#                 hand = {}
#                 thy  = {}
#                 thy2 = {}

#                 for _Mh in sMh:
#                     for _z in sZ:
#                         npts = len(data[idx]['x'])
#                         mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
#                         chi2s = np.array([chi2[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh] )
#                         std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
#                         value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
#                         alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
#                         _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
#                         up = mean + std
#                         do = mean - std
#                         print(j)
# #                         for i in range(npts):
# #                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
# #                                 print([_Q2,_Mh,_z])
# #                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
#                         thy[had] ,= axs[j].plot(_X,chi2s,color='red')
# #                         axLs[j].plot(_X,mean,color='red')
        
# #                         thy2[had] = axs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
# #                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
# #                         hand[had] = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
# #                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
#                         if j in range(1,11):
#                             title=r'\boldmath$ z = %0.2f$'%(_z)
#                             axs[j].set_title(title, fontsize=25)
#                         if j in [10,20,30,40,50,60,70,80,90,100]:
#                             ylabel = r'\boldmath$ M_h = %.2f$'%(_Mh)
                            
#                             axs[j].set_ylabel(ylabel, fontsize=25, rotation=270, verticalalignment='bottom')
#                             axs[j].yaxis.set_label_position('right')
#                             axs[j].yaxis.set_label_coords(1.1, 0.5)
#                         j += 1
            
            
#         ##############################################
   
#                 if flag: continue
#                 for i in range(N):
#                     axs[i+1].set_xlim(1e-5,1)
#                     axs[i+1].semilogx()

#                     axs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
#                     axs[i+1].tick_params(axis='both', which='minor', top=True, direction='in',labelsize=30,length=4)
#                     axs[i+1].tick_params(axis='x',    which='major', pad = 8,)
# #                     axLs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
# #                     axLs[i+1].tick_params(axis='both', which='minor', top=False, direction='in',labelsize=30,length=4)
# #                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8, right=False)
                    
# #                     axLs[i+1].set_xlim(0.15,0.9)
#                     axs[i+1].set_ylim(0,150)
# #                     axLs[i+1].set_ylim(-15,15)
#                     minorLocator = MultipleLocator(1)
#                     axs[i+1].yaxis.set_minor_locator(minorLocator)
#                     majorLocator = MultipleLocator(25)
#                     axs[i+1].yaxis.set_major_locator(majorLocator)
                    
                    
# #                     axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=8)
# #                     axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=4)
# #                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8)
# #                     axLs[i+1].set_xticks([0.3,0.5,0.7])
# #                     axLs[i+1].set_xticklabels([])
#                     #axLs[i+1].set_xticklabels([r'$0.2$',r'$0.3$'])
# #                     minorLocator = MultipleLocator(0.05)
# #                     axLs[i+1].xaxis.set_minor_locator(minorLocator)

#                 for i in range(1,101):
#                     if i not in [1,11,21,31,41,51,61,71,81,91]: 
#                         axs[i].tick_params(labelleft=False)

#                 for i in range(1,101):
#                     if i not in range(91,101):
#                         axs[i].tick_params(labelbottom=False)

#                 for i in range(91,101): 
#                     axs[i].set_xlabel(r'\boldmath{$x$}',size=35)
#                     axs[i].xaxis.set_label_coords(0.93, -0.02)
#                     axs[i].set_xticks([0.01,0.1])
#                     axs[i].set_xticklabels([r'$10^{-2}$',r'$0.1$'])
        
#                 for i in [10*j for j in range(1,11)]:
#                     axs[i].spines['right'].set_visible(True)
                

#                 axs[1].text(0.05,0.07,r'\boldmath$A_{UT}  (\%)$', size=40, transform=axs[1].transAxes)

#                 ##############################################
#                 py.tight_layout()
#                 py.subplots_adjust(bottom = 0.05, left=None, right=0.97, top=None, wspace=0.02, hspace=0.02)


#                 filename = '%s/gallery/EIC-dihadron_sidis/%i/chi2-Q2=%.2f.png'%(wdir,idx,_Q2)
#                 checkdir('%s/gallery'%wdir)
#                 py.savefig(filename)
#                 print('Saving SIDIS HERMES 3D %s plot to %s'%(obs,filename))


def plot_solid_4D(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating SIDIS SOLID 3D %s pion plot from %s'%(obs,wdir))
        nrows,ncols=6,5
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
            idx = 21170
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue

            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            Q2 = data[idx]['Q2']
            sQ2 = np.sort(np.unique(Q2))
            for _Q2 in sQ2:
                fig = py.figure(figsize=(ncols*5.0,nrows*4.0))
                axs,axLs = {},{}
                for i in range(N):
                    axs[i+1]=py.subplot(nrows,ncols,i+1)
                    divider = make_axes_locatable(axs[i+1])
    #                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
    #                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                    axs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].set_xlim(0.15,0.9)
    #                     axLs[i+1].spines['left'].set_visible(False)
    #                     axLs[i+1].yaxis.set_ticks_position('right')
    #                     py.setp(axLs[i+1].get_xticklabels(),visible=True)

                    axs[i+1].spines['right'].set_visible(False)
                hand = {}
                thy  = {}
                thy2 = {}
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
    #             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',3.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                sX = np.sort(X)
                sZ = np.sort(np.unique(Z))
                sQ2 = np.sort(np.unique(Q2))
                sMh = np.sort(np.unique(Mh))
                print(sMh)
                print(sZ)
                j = 1
                for _Mh in sMh:
                    for _z in sZ:
                        npts = len(data[idx]['x'])
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy ,= axs[j].plot(_X,mean,color='darkblue',zorder=10)
#                         axLs[j].plot(_X,mean,color='red')
        
                        thy2 = axs[j].fill_between(_X,do,up,color='blue',edgecolor='none',alpha=0.5,zorder=10)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        hand = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        if j in range(1,ncols+1):
                            title=r'\boldmath$ z = %0.2f$'%(_z)
                            axs[j].set_title(title, fontsize=25)
                        if j in [ncols*(i+1) for i in range(nrows)]:
                            ylabel = r'\boldmath$ M_h = %.2f$'%(_Mh)
                            
                            axs[j].set_ylabel(ylabel, fontsize=25, rotation=270, verticalalignment='bottom')
                            axs[j].yaxis.set_label_position('right')
                            axs[j].yaxis.set_label_coords(1.1, 0.5)
                        j += 1
            
            
        ##############################################
   
                if flag: continue
                for i in range(N):
                    axs[i+1].set_xlim(0.05,0.6)
                    axs[i+1].semilogx()
                    axs[i+1].set_xticks([0.1])
                    axs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
                    axs[i+1].tick_params(axis='both', which='minor', top=True, direction='in',labelsize=30,length=4)
                    axs[i+1].tick_params(axis='x',    which='major', pad = 8,)
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8, right=False)
                    
#                     axLs[i+1].set_xlim(0.15,0.9)
                    axs[i+1].set_ylim(-10,2)
                    if _Q2 >3:
                        axs[i+1].set_ylim(-15,2)
#                     axLs[i+1].set_ylim(-15,15)
                    minorLocator = MultipleLocator(1)
                    axs[i+1].yaxis.set_minor_locator(minorLocator)
                    majorLocator = MultipleLocator(5)
                    axs[i+1].yaxis.set_major_locator(majorLocator)
                    l=[]
                    # for j in range(21):
                    #     if j == 6:
                    #         l.append(-25)
                    #     elif j == 16:
                    #         l.append(25)
                    #     else:
                    #         l.append('')
                    # axs[i+1].set_yticklabels(l)
                    
        ##################################################################
                print(_Q2)
                wdir1 = wdir
                wdir = wdir2
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',9.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                j=1
                npts = len(X)
                for _Mh in sMh:
                    for _z in sZ:
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        # value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy3 ,= axs[j].plot(_X,mean,color='red')
#                         axLs[j].plot(_X,mean,color='red')
        
                        thy4 = axs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        # hand[had] = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        j += 1
                wdir = wdir1
                    
                    
                    
                    
                    
                    
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8)
#                     axLs[i+1].set_xticks([0.3,0.5,0.7])
#                     axLs[i+1].set_xticklabels([])
                    #axLs[i+1].set_xticklabels([r'$0.2$',r'$0.3$'])
#                     minorLocator = MultipleLocator(0.05)
#                     axLs[i+1].xaxis.set_minor_locator(minorLocator)

                for i in range(1,N+1):
                    if i not in [ncols*i+1 for i in range(nrows)]: 
                        axs[i].tick_params(labelleft=False)

                for i in range(1,N+1):
                    if i not in range(ncols*(nrows-1)+1,N+1):
                        axs[i].tick_params(labelbottom=False)

                for i in range(ncols*(nrows-1)+1,N+1): 
                    axs[i].set_xlabel(r'\boldmath{$x$}',size=35)
                    axs[i].xaxis.set_label_coords(0.93, -0.02)
                    # axs[i].set_xticks([0.01,0.1])
                    # axs[i].set_xticklabels([r'$10^{-2}$',r'$0.1$'])
        
                for i in [ncols*j for j in range(1,nrows+1)]:
                    axs[i].spines['right'].set_visible(True)
                

                axs[1].text(0.05,0.07,r'\boldmath$A_{UT}  (\%)$', size=40, transform=axs[1].transAxes)
                handles=[(thy,thy2),hand,(thy3,thy4)]
                labels=['JAMDiFF+SoLID','SoLID pseudo-data','JAMDiFF']
                axs[1].legend(handles,labels,loc='best')
                ##############################################
                py.tight_layout()
                py.subplots_adjust(bottom = 0.05, left=None, right=0.97, top=None, wspace=0.02, hspace=0.02)


                filename = '%s/gallery/EIC-dihadron_sidis/%i/Q2=%.2f.png'%(wdir1,idx,_Q2)
                checkdir('%s/gallery'%wdir1)
                try: 
                    py.savefig(filename)
                except:
                    os.mkdir('%s/gallery/EIC-dihadron_sidis'%(wdir1))
                    os.mkdir('%s/gallery/EIC-dihadron_sidis/%i'%(wdir1,idx))
                py.savefig(filename)
                print('Saving SIDIS EIC 4D %s plot to %s'%(obs,filename))

def plot_EIC_4D_nc(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating EIC 4D %s pion plot from %s'%(obs,wdir))
        nrows,ncols=10,7
        N = nrows*ncols
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
            idx = 2113
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue

            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            Q2 = data[idx]['Q2']
            sQ2 = np.sort(np.unique(Q2))
            for _Q2 in sQ2:
                fig = py.figure(figsize=(ncols*5.0,nrows*4.0))
                axs,axLs = {},{}
                for i in range(N):
                    axs[i+1]=py.subplot(nrows,ncols,i+1)
                    divider = make_axes_locatable(axs[i+1])
    #                     axLs[i+1] = divider.append_axes("right",size=1,pad=0,sharey=axs[i+1])
    #                     axLs[i+1].axvline(x=0.15, linestyle='--',color='0.2')
                    axs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].axhline(y=0,linestyle='--',color='0.2')
    #                     axLs[i+1].set_xlim(0.15,0.9)
    #                     axLs[i+1].spines['left'].set_visible(False)
    #                     axLs[i+1].yaxis.set_ticks_position('right')
    #                     py.setp(axLs[i+1].get_xticklabels(),visible=True)

                    axs[i+1].spines['right'].set_visible(False)
                hand = {}
                thy  = {}
                thy2 = {}
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
    #             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',3.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                sX = np.sort(X)
                sZ = np.sort(np.unique(Z))
                sQ2 = np.sort(np.unique(Q2))
                sMh = np.sort(np.unique(Mh))
                print(len(sZ))
                print(len(sMh))
                j = 1
                for _Mh in sMh:
                    for _z in sZ:
                        npts = len(data[idx]['x'])
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy,= axs[j].plot(_X,mean,color='darkblue',zorder=10)
#                         axLs[j].plot(_X,mean,color='red')
        
                        thy2 = axs[j].fill_between(_X,do,up,color='blue',edgecolor='none',alpha=0.5,zorder=10)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        hand = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        if j in range(1,ncols+1):
                            title=r'\boldmath$ z = %0.2f$'%(_z)
                            axs[j].set_title(title, fontsize=25)
                        if j in [ncols*(i+1) for i in range(nrows)]:
                            ylabel = r'\boldmath$ M_h = %.2f$'%(_Mh)
                            
                            axs[j].set_ylabel(ylabel, fontsize=25, rotation=270, verticalalignment='bottom')
                            axs[j].yaxis.set_label_position('right')
                            axs[j].yaxis.set_label_coords(1.1, 0.5)
                        j += 1
                idx1=idx
                idx=2121            
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                # color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',3.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                sX = np.sort(X)
                sZ = np.sort(np.unique(Z))
                sQ2 = np.sort(np.unique(Q2))
                sMh = np.sort(np.unique(Mh))
                j = 1
                for _Mh in sMh:
                    for _z in sZ:
                        print(j)
                        npts = len(data[idx]['x'])
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy5,= axs[j].plot(_X,mean,color='green',zorder=10)
#                         axLs[j].plot(_X,mean,color='red')
        
                        thy6 = axs[j].fill_between(_X,do,up,color='green',edgecolor='none',alpha=0.5,zorder=10)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        # hand = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        j += 1
                idx=idx1
        ##############################################
   
                if flag: continue
                for i in range(N):
                    axs[i+1].set_xlim(1e-5,1)
                    axs[i+1].semilogx()

                    axs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
                    axs[i+1].tick_params(axis='both', which='minor', top=True, direction='in',labelsize=30,length=4)
                    axs[i+1].tick_params(axis='x',    which='major', pad = 8,)
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8, right=False)
                    
#                     axLs[i+1].set_xlim(0.15,0.9)
                    axs[i+1].set_ylim(-15,1)
#                     axLs[i+1].set_ylim(-15,15)
                    minorLocator = MultipleLocator(1)
                    axs[i+1].yaxis.set_minor_locator(minorLocator)
                    majorLocator = MultipleLocator(5)
                    axs[i+1].yaxis.set_major_locator(majorLocator)
                    l=[]
                    for j in range(21):
                        if j == 6:
                            l.append(-25)
                        elif j == 16:
                            l.append(25)
                        else:
                            l.append('')
                    axs[i+1].set_yticklabels(l)
                    
        ##################################################################
                print(_Q2)
                wdir1 = wdir
                wdir = wdir2
                load_config('%s/input.py'%wdir)
                istep=core.get_istep()
#             predictions = load('%s/data/predictions-%d-simulate-p-5.dat'%(wdir,istep))
                predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))
                if reaction not in predictions['reactions']: return
                flag = True
                if idx in predictions['reactions'][reaction]: flag = False 
                if flag: continue

                conf['aux']=aux.AUX()
                replicas=core.get_replicas(wdir)
                core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

                data = predictions['reactions'][reaction]
                #--get theory by seperating solutions and taking mean
                predictions = copy.copy(data[idx]['prediction-rep'])
                data[idx]['thy']  = np.mean(predictions,axis=0)
                print(data[idx]['M'])
                data[idx]['dthy'] = np.std(predictions,axis=0)
                values = data[idx]['value']
    #             values = np.mean(predictions,axis=0)
                color,fmt,mfc,ms  = 'firebrick', 'o', 'firebrick',9.0 


                X = data[idx]['x']
                Z = data[idx]['z']
                Q2 = data[idx]['Q2']
                Mh = data[idx]['M']
                j=1
                npts = len(X)
                for _Mh in sMh:
                    for _z in sZ:
                        mean  = 100*np.array([data[idx]['thy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        std  = 100*np.array([data[idx]['dthy'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        value  = 100*np.array([values[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        alpha  = 100*np.array([data[idx]['alpha'][i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        _X  = np.array([X[i] for i in range(npts) if Q2[i]==_Q2 and Z[i]==_z and Mh[i]==_Mh ])
                        up = mean + std
                        do = mean - std
                        print(j)
#                         for i in range(npts):
#                             if abs(data[idx]['thy'][i] - data[idx]['value'][i]) > 0.01:
#                                 print([_Q2,_Mh,_z])
#                                 print(data[idx]['thy'][i] - data[idx]['value'][i])
                        thy3 ,= axs[j].plot(_X,mean,color='red')
#                         axLs[j].plot(_X,mean,color='red')
                        thy4 = axs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
#                         axLs[j].fill_between(_X,do,up,color=color,edgecolor='none',alpha=0.5)
                
                        # hand1 = axs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=3,capsize=3.0)
#                         axLs[j].errorbar(_X,value,alpha,fmt=fmt,color='blue',markerfacecolor='blue',markersize=ms,capsize=3.0)
                        j += 1
                wdir = wdir1
                    
                    
                    
                    
                    
                    
#                     axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=8)
#                     axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, direction='in',labelsize=30,length=4)
#                     axLs[i+1].tick_params(axis='x',    which='major', pad = 8)
#                     axLs[i+1].set_xticks([0.3,0.5,0.7])
#                     axLs[i+1].set_xticklabels([])
                    #axLs[i+1].set_xticklabels([r'$0.2$',r'$0.3$'])
#                     minorLocator = MultipleLocator(0.05)
#                     axLs[i+1].xaxis.set_minor_locator(minorLocator)

                for i in range(1,N+1):
                    if i not in [ncols*i+1 for i in range(nrows)]: 
                        axs[i].tick_params(labelleft=False)

                for i in range(1,N+1):
                    if i not in range(ncols*(nrows-1)+1,N+1):
                        axs[i].tick_params(labelbottom=False)

                for i in range(ncols*(nrows-1)+1,N+1): 
                    axs[i].set_xlabel(r'\boldmath{$x$}',size=35)
                    axs[i].xaxis.set_label_coords(0.93, -0.02)
                    axs[i].set_xticks([0.01,0.1])
                    axs[i].set_xticklabels([r'$10^{-2}$',r'$0.1$'])
        
                for i in [ncols*j for j in range(1,nrows+1)]:
                    axs[i].spines['right'].set_visible(True)
                

                axs[1].text(0.05,0.07,r'\boldmath$A_{UT}  (\%)$', size=40, transform=axs[1].transAxes)
                handles=[(thy,thy2),hand,(thy5,thy6),(thy3,thy4)]
                labels=['JAMDiFF+EIC','EIC pseudo-data','JAMDiFF+EIC-evaluated w/o corr''JAMDiFF']
                ##############################################
                py.tight_layout()
                py.subplots_adjust(bottom = 0.05, left=None, right=0.97, top=None, wspace=0.02, hspace=0.02)


                filename = '%s/gallery/EIC-dihadron_sidis/%i/Q2=%.2f.png'%(wdir1,idx,_Q2)
                checkdir('%s/gallery'%wdir1)
                try: 
                    py.savefig(filename)
                except:
                    try:
                        os.mkdir('%s/gallery/EIC-dihadron_sidis'%(wdir1))
                    except:
                        pass
                    try:
                        os.mkdir('%s/gallery/EIC-dihadron_sidis/%i'%(wdir1,idx))
                    except:
                        pass
                py.savefig(filename)
                print('Saving SIDIS EIC 4D %s plot to %s'%(obs,filename))

def plot_EIC_1D(wdir,wdir2):

    OBS  = ['A_UT']
    HADS = ['had']

    for obs in OBS:
        print('generating CLAS  %s proton plot from %s'%(obs,wdir))
        nrows,ncols=1,2
        N = 1
        
        for had in HADS:
            load_config('%s/input.py'%wdir)
            istep=core.get_istep()
            load_config('%s/input.py'%wdir2)
            istep2=core.get_istep()
            predictions2 = load('%s/data/predictions-%d.dat'%(wdir2,istep2))
            predictions = load('%s/data/predictions-%d.dat'%(wdir,istep))

            if reaction not in predictions['reactions']: return
            flag = True
#             idx = 90000
            idx = 2114
            idx2 = idx
            if idx in predictions['reactions'][reaction]: flag = False 
            if flag: continue
            conf['aux']=aux.AUX()
            replicas=core.get_replicas(wdir)
            core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

            data = predictions['reactions'][reaction]
            data2 = predictions2['reactions'][reaction]
            #--get theory by seperating solutions and taking mean
            predictions_ = copy.copy(data[idx]['prediction-rep'])
            predictions2 = copy.copy(data2[idx2]['prediction-rep'])
            data[idx]['thy']  = np.mean(predictions_,axis=0)
            data[idx]['dthy'] = np.std(predictions_,axis=0)
            data2[idx2]['thy']  = np.mean(predictions2,axis=0)
            data2[idx2]['dthy'] = np.std(predictions2,axis=0)
            values = predictions['reactions'][reaction][idx]['value']

            color2,fmt,mfc,ms  = 'red', 'o', 'red',9.0
            color,fmt2,mfc2,ms2  = 'blue', 's', 'blue',9.0
        
            
            X = data[idx]['x']
            sX = np.sort(X)

            fig = py.figure(figsize=(90,40))
            axs,axLs = {},{}
            # for i in range(N):
            #     axs[i+1]=py.subplot(nrows,ncols,i+1)
            #     divider = make_axes_locatable(axs[i+1])
            #     axLs[i+1] = divider.append_axes("right",size='100%',pad=0)
            #     axLs[i+1].axvline(x=0.1, linestyle='--',color='0.2')

            axs[1] = py.subplot(nrows,ncols,1)
            axLs[1] = py.subplot(nrows,ncols,2)
            
            hand = {}
            hand2 = {}
            thy  = {}
            thy2 = {}
            thy_f = {}
            thy_f2 = {}

            npts = len(data[idx]['x'])
            mean  = 100*data[idx]['thy']
            std  = 100*data[idx]['dthy']
            values  = 100*values
            alpha  = 100*data[idx]['alpha']
            alpha2 = 100*data2[idx2]['alpha']
            print(alpha/alpha2)
            up = mean + std
            do = mean - std
            
            npts2 = len(data2[idx2]['x'])
            mean2  = 100*data2[idx2]['thy']
            std2  = 100*data2[idx2]['dthy']
            alpha2  = 100*data2[idx2]['alpha']
            up2 = mean2 + std2
            do2 = mean2 - std2
            j=1

            mask = X<= 2.3e-2
            maskL = X>= 2.3e-2 
            
            # thy[had] ,= axs[j].plot(X,mean,color=color,zorder=3)
            #             axLs[j].plot(_X,mean,color='red')

            thy_f[had] = axs[j].fill_between(X[mask],do[mask],up[mask],color=color,edgecolor='none',alpha=0.5,zorder=3)
            axLs[j].fill_between(X[maskL],do[maskL],up[maskL],color=color,edgecolor='none',alpha=0.5,zorder=3)
        
            # thy2[had] ,= axs[j].plot(X,mean2,color=color2,zorder=2)

            thy_f2[had] = axs[j].fill_between(X[mask],do2[mask],up2[mask],color=color2,edgecolor='none',alpha=0.6,zorder=2)     
            axLs[j].fill_between(X[maskL],do2[maskL],up2[maskL],color=color2,edgecolor='none',alpha=0.6,zorder=2)

            hand2[had] = axs[j].errorbar(X[mask],values[mask],alpha[mask],fmt=fmt,color='black',alpha=1, markerfacecolor='black',markersize=40,capsize=20.0,elinewidth=5.0,zorder=4)
            axLs[j].errorbar(X[maskL],values[maskL],alpha[maskL],fmt=fmt,color='black',alpha=1, markerfacecolor='black',markersize=40,capsize=20.0,elinewidth=5.0,zorder=4)

            ########################################################
            axs[j].set_ylabel('', fontsize=200, rotation=90)
            # axs[j].yaxis.set_label_position('left')
            # axs[j].yaxis.set_label_coords(-0.1,0.83)

            minorLocator = MultipleLocator(0.05)
            axs[j].yaxis.set_minor_locator(minorLocator)
            majorLocator = MultipleLocator(0.2)
            axs[1].yaxis.set_major_locator(majorLocator)

            minorLocator = MultipleLocator(1)
            axLs[j].yaxis.set_minor_locator(minorLocator)
            majorLocator = MultipleLocator(5)
            axLs[1].yaxis.set_major_locator(majorLocator)

            minorLocator = MultipleLocator(0.05)
            axLs[1].xaxis.set_minor_locator(minorLocator)
            majorLocator = MultipleLocator(0.1)
            axLs[1].xaxis.set_major_locator(majorLocator)
           

    ##############################################

            if flag: continue
            for i in range(N):
                axs[i+1].set_xlim(3e-4,3e-2)
                axs[i+1].semilogx()
                axs[i+1].set_ylim(-0.9,0.25)

                axLs[i+1].set_xlim(1.5e-2,0.76)
                axLs[i+1].set_ylim(-22,3.4)
                
                axs[i+1].tick_params(axis='both', which='major', top=True, left = True, right=True, labelright=False, direction='in',labelsize=170,length=60,width=3)
                axs[i+1].tick_params(axis='both', which='minor', top=True, left = True, right=True, direction='in',labelsize=150,length=30,width=2)
                axs[i+1].tick_params(axis='x',    which='major', pad = 45)

                axLs[i+1].tick_params(axis='both', which='major', top=True, left = True, right=True, labelright=False, direction='in',labelsize=170,length=60,width=3)
                axLs[i+1].tick_params(axis='both', which='minor', top=True, left = True, right=True, direction='in',labelsize=150,length=30,width=2)
                axLs[i+1].tick_params(axis='x',    which='major', pad = 45)
                axLs[i+1].tick_params(axis='y',    which='major', pad = 25)
                
                axLs[i+1].get_xticklabels()[-2].set_visible(False)


                i = 1
            
            axLs[i].set_xlabel(r'\boldmath{$x_{\text{bj}}$}',size=325)
            axLs[i].xaxis.set_label_coords(0.93,0.01)

            axs[i].text(0.15,0.4,r'$\boldsymbol{\mathrm{low} \ x}$',transform=axs[i].transAxes,size=100)
            axLs[i].text(0.1,0.3,r'$\boldsymbol{\mathrm{high} \ x}$',transform=axLs[1].transAxes,size=100)

            axLs[1].text(0.2,0.1,r'$\boldsymbol{A_{UT}^p(\%)}$',transform=axLs[i].transAxes,size=220)
            
            axs[i].set_xlabel(r'\boldmath{$x_{\text{bj}}$}',size=325)
            axs[i].xaxis.set_label_coords(0.93,0.01)
       
            for spine in axs[1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(3)

            for spine in axLs[1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(3)
            # axs[i].spines['right'].set_visible(False)
            # axLs[i].spines['left'].set_visible(False)

            handles,labels = [],[]
            handles.append(thy_f2[had])
            handles.append(thy_f[had])
            handles.append(hand2[had])
            labels.append(r'\textrm{\textbf{JAMDiFF}}')
            labels.append(r'\textrm{\textbf{+EIC(p)}}')
            labels.append(r'\textrm{\textbf{EIC Pseudo-data}}')
            axs[1].legend(handles,labels,loc='lower left',fontsize=150,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0,bbox_to_anchor=(0,0))
            # axs[1].text(0.45,0.85,r'\textbf{\textrm{Proton}}',transform=axs[1].transAxes, size=130)
            ##############################################
            py.tight_layout()
            # axs[1].set_ylim(-8,-2.2)
            py.subplots_adjust(bottom = 0.1, top = 0.9, left=0.1,right=0.95, wspace=0.15, hspace=0)


            filename = '%s/gallery/EIC1D-A_UT.png'%(wdir)
            checkdir('%s/gallery'%wdir)
            py.savefig(filename)
            print('Saving SIDIS HERMES 3D %s plot to %s'%(obs,filename))

