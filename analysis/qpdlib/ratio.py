import sys,os
import numpy as np
import copy

#--matplotlib
import matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import cm
import pylab as py

import pandas as pd

#--from scipy stack 
from scipy.integrate import quad, cumulative_trapezoid

#--from tools
from tools.tools     import load,save,checkdir,lprint
from tools.config    import conf,load_config

#--from fitlib
from fitlib.resman import RESMAN

#--from local
from analysis.qpdlib.qpdcalc import QPDCALC
from analysis.corelib import core
from analysis.corelib import classifier

import kmeanconf as kc

import warnings
warnings.filterwarnings("ignore")

import lhapdf

FLAV=[]
FLAV.append('u')
FLAV.append('d')
FLAV.append('uv')
FLAV.append('dv')
FLAV.append('ub')
FLAV.append('db')


cmap = matplotlib.cm.get_cmap('plasma')

def gen_xf(wdir,Q2):
    
    print('\ngenerating tpdf at Q2 = %s from %s'%(Q2,wdir))
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    replicas=core.get_replicas(wdir)
    core.mod_conf(istep,replicas[0]) #--set conf as specified in istep   

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    if Q2==None: Q2 = conf['Q20']

    conf['SofferBound'] = True
    resman=RESMAN(nworkers=1,parallel=False,datasets=False)
    parman=resman.parman
    parman.order=replicas[0]['order'][istep]

    jar=load('%s/data/jar-%d.dat'%(wdir,istep))
    replicas=jar['replicas']
    tpdf=conf['tpdf']
    #--setup kinematics
    X=10**np.linspace(-6,-1,200)
    X=np.append(X,np.linspace(0.1,0.99,200))

    Q2 = Q2 * np.ones(len(X))

    tpdf.evolve(Q2)

    #--compute XF for all replicas        
    XF={}
    cnt=0
    for par in replicas:
#         core.mod_conf(istep,core.get_replicas(wdir)[cnt])   
        cnt+=1
        lprint('%d/%d'%(cnt,len(replicas)))

        parman.set_new_params(par,initial=True)

        for flav in FLAV:
            if flav not in XF:  XF[flav]=[]
            if flav=='uv':
                 func=lambda x: tpdf.get_xF(x,Q2,'uv')
            elif flav=='dv':
                 func=lambda x: tpdf.get_xF(x,Q2,'dv')
            elif flav=='d/u':
                 func=lambda x: tpdf.get_xF(x,Q2,'d')/tpdf.get_xF(x,Q2,'u')
            elif flav=='db+ub':
                 func=lambda x: tpdf.get_xF(x,Q2,'db') + tpdf.get_xF(x,Q2,'ub')
            elif flav=='db-ub':
                 func=lambda x: tpdf.get_xF(x,Q2,'db') - tpdf.get_xF(x,Q2,'ub')
            elif flav=='db/ub':
                 func=lambda x: tpdf.get_xF(x,Q2,'db') / tpdf.get_xF(x,Q2,'ub')
            elif flav=='s+sb':
                 func=lambda x: tpdf.get_xF(x,Q2,'s') + tpdf.get_xF(x,Q2,'sb')
            elif flav=='s-sb':
                 func=lambda x: tpdf.get_xF(x,Q2,'s') - tpdf.get_xF(x,Q2,'sb')
            elif flav=='Rs':
                 func=lambda x: (tpdf.get_xF(x,Q2,'s') + tpdf.get_xF(x,Q2,'sb'))\
                                /(tpdf.get_xF(x,Q2,'db') + tpdf.get_xF(x,Q2,'ub'))
            else:
                 func=lambda x: tpdf.get_xF(x,Q2,flav) 

            #XF[flav].append(np.array([func(x) for x in X]))
            XF[flav].append(func(X))
    print()

    #--also save SB
    tpdf.setup_soffer_bound(Q2=Q2[0])
    SB      = {}
    SB['X']  = tpdf.X
    SB['u']  = tpdf.X*(tpdf.SB['mean']['u']  + tpdf.SB['std']['u'])
    SB['d']  = tpdf.X*(tpdf.SB['mean']['d']  + tpdf.SB['std']['d'])
    SB['ub'] = tpdf.X*(tpdf.SB['mean']['ub'] + tpdf.SB['std']['ub'])
    SB['db'] = tpdf.X*(tpdf.SB['mean']['db'] + tpdf.SB['std']['db'])
    SB['uv'] = tpdf.X*(tpdf.SB['mean']['uv'] + tpdf.SB['std']['uv'])
    SB['dv'] = tpdf.X*(tpdf.SB['mean']['dv'] + tpdf.SB['std']['dv'])
 
    checkdir('%s/data'%wdir)
    filename='%s/data/tpdf-Q2=%3.5f.dat'%(wdir,Q2[0])

    save({'X':X,'Q2':Q2,'XF':XF,'SB':SB},filename)
    print ('Saving data to %s'%filename)


    
def plot_ratio(wdir1,wdir2,Q2=4):
    load_config('%s/input.py'%wdir1)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 
    N = 1
    fig = py.figure(figsize=(30,20))
    axLs,ax = {},{}
    axs,axLs = {},{}
    for i in range(N):
        axLs[i+1] = py.subplot(1,1,i+1)
        axs[i+1] = py.subplot(1,1,i+1)
        divider = make_axes_locatable(axs[i+1])
        axLs[i+1] = divider.append_axes("right",size='100%',pad=0,sharey=axs[i+1])
    
    hand={}

    if Q2==None: Q2 = conf['Q20']

    filename1='%s/data/tpdf-Q2=%3.5f.dat'%(wdir1,Q2)
    #--load data if it exists
    try:
        data1=load(filename1)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir1,Q2)
        data1=load(filename1)    
    filename2='%s/data/tpdf-Q2=%3.5f.dat'%(wdir2,Q2)
    #--load data if it exists
    try:
        data2=load(filename2)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir2,Q2)
        data2=load(filename2)
    
        
    replicas1=core.get_replicas(wdir1)
    replicas2=core.get_replicas(wdir2)

    X=data1['X']
    handles,labels = [],[]
    for flav in data1['XF']:
        std1  = np.std (data1['XF'][flav],axis=0)
        value1 = np.mean(data1['XF'][flav],axis=0)
        std2  = np.std (data2['XF'][flav],axis=0)
        value2 = np.mean(data2['XF'][flav],axis=0)
        rel1 = abs(std1/value1)
        rel2 = abs(std2/value2)
        if   flav=='uv':
            ax,axL,color = axs[1],axLs[1],'red'
            hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        elif flav=='dv':
            ax,axL,color = axs[1],axLs[1],'blue'
            hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        else: continue
        
        handles.append(hand['rat%s'%flav])
        if   flav=='uv': labels.append(r'\boldmath{$u_v$}')
        elif flav=='dv': labels.append(r'\boldmath{$d_v$}')
        else: continue
    for i in range(N):
        axLs[i+1].set_ylim(0,1.15)
        axs[i+1].set_ylim(0,1.15)
        axLs[i+1].set_xlim(0.01,0.9)
        
        axLs[i+1].spines['left'].set_visible(False)
        axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=30)
        axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=15)
        axLs[i+1].tick_params(axis='x',    which='major', pad = 8)
        
        axLs[i+1].set_xticks([0.1,0.3,0.5,0.7,0.9])
        axLs[i+1].set_xticklabels(['',r'$0.3$','$0.5$',r'$0.7$',''])
        
        minorLocator = MultipleLocator(0.05)
        # axLs[i+1].xaxis.set_minor_locator(minorLocator)
        minorLocator = MultipleLocator(0.05)
        axLs[i+1].yaxis.set_minor_locator(minorLocator)
        axs[i+1].yaxis.set_minor_locator(minorLocator)        
        axLs[i+1].axhline(0.0,ls='--',color='black',alpha=0.5,zorder=5)
        axs[i+1].axhline(0.0,ls='--',color='black',alpha=0.5,zorder=5)
        axs[i+1].axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)

       
        # py.setp(axLs[i+1].get_xticklabels(),visible=True)

        
        axs[i+1].spines['right'].set_visible(False)
        # axs[i+1].semilogx()
        
        # axs[i+1].set_xlim(1e-4,0.1)
        axs[i+1].set_xticks([ 1e-4,1e-3,1e-2,0.1])
        axs[i+1].set_xticklabels(['',r'$10^{-3}$','',r'$10^{-1}$'])

        axs[i+1].tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=30)
        axs[i+1].tick_params(axis='both', which='minor', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=15)
        axs[i+1].tick_params(axis='x',    which='major', pad = 17)

        for spine in axs[i+1].spines.values():
            spine.set_color("black")  # Change color to dark
            spine.set_linewidth(2)    # Make it thicker
    
        for spine in axLs[i+1].spines.values():
            spine.set_color("black")
            spine.set_linewidth(2)
            
        axLs[i+1].axhline(1.0,ls='-',color='black',alpha=0.5,zorder=5)
        axs[i+1].axhline(1.0,ls='-',color='black',alpha=0.5,zorder=5)




    axLs[1].set_xlabel(r'\boldmath$x$',size=140)
    axLs[1].xaxis.set_label_coords(0.98,0)
    
    axs[1].set_ylabel(r'\boldmath$\delta^{\rm SoLID}/\delta^{\rm CLAS/2 }$',size=90)
    axs[1].yaxis.set_label_coords(-0.2,0.5)


    axs[1].text(0.05,0.05,r'{$Q^2 = %s$'%Q2 + ' ' + r'{\textrm{GeV}}' + r'$^2$}', transform=axs[1].transAxes,size=50)
    axs[1].text(0.5,0.1,r'$\mathrm{PRELIMINARY}$', transform=axs[1].transAxes,size=60,zorder=10)

    axLs[1].legend(handles,labels,loc='best',fontsize=120,frameon=0,handletextpad=0.3,handlelength=0.7,ncol=1,columnspacing=1.0)

    #axs [4].axis('off')   
    #axLs[4].axis('off')   
 

    py.tight_layout()
    py.subplots_adjust(hspace = 0.05,left=0.13,right=0.99,top=0.99)

    filename = '%s/gallery/ratio-Q2=%3.5f'%(wdir1,Q2)
    filename+='.png'

    checkdir('%s/gallery'%wdir1)
    py.savefig(filename)
    py.clf()
    print ('Saving figure to %s'%filename)


# SoLID

def plot_ratio_u(wdir1,wdir2,ax,axL,istep,Q2=4):
    # load_config('%s/input.py'%wdir1)
    # istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 
    
    hand={}

    if Q2==None: Q2 = conf['Q20']

    filename1='%s/data/tpdf-Q2=%3.5f.dat'%(wdir1,Q2)
    #--load data if it exists
    try:
        data1=load(filename1)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir1,Q2)
        data1=load(filename1)    
    filename2='%s/data/tpdf-Q2=%3.5f.dat'%(wdir2,Q2)
    #--load data if it exists
    try:
        data2=load(filename2)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir2,Q2)
        data2=load(filename2)
    
        
    replicas1=core.get_replicas(wdir1)
    replicas2=core.get_replicas(wdir2)

    X=data1['X']
    handles,labels = [],[]
    for flav in data1['XF']:
        std1  = np.std (data1['XF'][flav],axis=0)
        value1 = np.mean(data1['XF'][flav],axis=0)
        std2  = np.std (data2['XF'][flav],axis=0)
        value2 = np.mean(data2['XF'][flav],axis=0)
        rel1 = abs(std1/value1)
        rel2 = abs(std2/value2)
        if   flav=='uv':
            color = 'red'
            hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        # elif flav=='dv':
        #     color = 'blue'
        #     hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        #     ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        else: continue
        
        handles.append(hand['rat%s'%flav])
        if   flav=='uv': labels.append(r'\boldmath{$u_v$}')
        # elif flav=='dv': labels.append(r'\boldmath{$d_v$}')
        else: continue
        # axL.set_ylim(0,1.15)
        # ax.set_ylim(0,1.15)
        # axL.set_xlim(0.01,0.9)
        
        # axL.spines['left'].set_visible(False)
        # axL.tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=30)
        # axL.tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=15)
        # axL.tick_params(axis='x',    which='major', pad = 8)
        
        # axL.set_xticks([0.1,0.3,0.5,0.7,0.9])
        # axL.set_xticklabels(['',r'$0.3$','',r'$0.7$',''])
        
        minorLocator = MultipleLocator(0.1)
        axL.xaxis.set_minor_locator(minorLocator)
        axL.yaxis.set_minor_locator(minorLocator)      
        axL.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        axL.axhline(0,ls='--',color='black',alpha=0.5,zorder=5)
        ax.axhline(0,ls='--',color='black',alpha=0.5,zorder=5)
        ax.axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)

        majorLocator = MultipleLocator(0.5)
        ax.set_ylim(-0.1,1.4)
        axL.set_ylim(-0.1,1.4)
        
        # majorLocator = MultipleLocator(0.3)
        # ax.set_ylim(-0.1,0.8)
        # axL.set_ylim(-0.1,0.8)
        
        ax.yaxis.set_major_locator(majorLocator)
        axL.yaxis.set_major_locator(majorLocator)
       
        # py.setp(axL.get_xticklabels(),visible=True)

        
        ax.spines['right'].set_visible(False)
        # ax.set_xlim(1e-4,0.1)
        # ax.set_xticks([ 1e-4,1e-3,1e-2,0.1])
        # ax.set_xticklabels(['',r'$10^{-3}$','',r'$10^{-1}$'])
        

        # ax.tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=30)
        # ax.tick_params(axis='both', which='minor', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=15)
        # ax.tick_params(axis='x',    which='major', pad = 17)

        # for spine in ax.spines.values():
        #     spine.set_color("black")  # Change color to dark
        #     spine.set_linewidth(2)    # Make it thicker
    
        # for spine in axL.spines.values():
        #     spine.set_color("black")
        #     spine.set_linewidth(2)
            
        # axL.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)
        # ax.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)



    axL.set_xlabel(r'\boldmath$x$',size=150)
    axL.xaxis.set_label_coords(0.94,0.02)
    
    ax.set_ylabel(r'\boldmath$\delta^{\rm EIC}/\delta^{\rm JAMDiFF}$',size=60)
    ax.yaxis.set_label_coords(-0.22,0.5)

    # ax.set_ylabel('')

    return hand['ratuv']

    # ax.text(0.05,0.05,r'{$Q^2 = %s$'%Q2 + ' ' + r'{\textrm{GeV}}' + r'$^2$}', transform=ax.transAxes,size=50)
    # ax.text(0.5,0.1,r'$\mathrm{PRELIMINARY}$', transform=ax.transAxes,size=60,zorder=10)

    # ax.legend(handles,labels,loc='upper left',fontsize=100,frameon=0,handletextpad=0.3,handlelength=0.7,ncol=1,columnspacing=0.6,bbox_to_anchor=(0,1.147),labelspacing = 0.07)

    #axs [4].axis('off')   
    #axLs[4].axis('off') 
    

def plot_ratio_d(wdir1,wdir2,ax,axL,istep,Q2=4):
    # load_config('%s/input.py'%wdir1)
    # istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 
    
    hand={}

    if Q2==None: Q2 = conf['Q20']

    filename1='%s/data/tpdf-Q2=%3.5f.dat'%(wdir1,Q2)
    #--load data if it exists
    try:
        data1=load(filename1)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir1,Q2)
        data1=load(filename1)    
    filename2='%s/data/tpdf-Q2=%3.5f.dat'%(wdir2,Q2)
    #--load data if it exists
    try:
        data2=load(filename2)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir2,Q2)
        data2=load(filename2)
    
        
    replicas1=core.get_replicas(wdir1)
    replicas2=core.get_replicas(wdir2)

    X=data1['X']
    handles,labels = [],[]
    for flav in data1['XF']:
        std1  = np.std (data1['XF'][flav],axis=0)
        value1 = np.mean(data1['XF'][flav],axis=0)
        std2  = np.std (data2['XF'][flav],axis=0)
        value2 = np.mean(data2['XF'][flav],axis=0)
        rel1 = abs(std1/value1)
        rel2 = abs(std2/value2)
        # if   flav=='uv':
        #     color = 'red'
        #     hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        #     ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        if flav=='dv':
            color = 'red'
            hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        else: continue
        
        handles.append(hand['rat%s'%flav])
        # if   flav=='uv': labels.append(r'\boldmath{$u_v$}')
        if flav=='dv': labels.append(r'\boldmath{$d_v$}')
        else: continue
        # axL.set_ylim(0,1.15)
        # ax.set_ylim(0,1.15)
        # axL.set_xlim(0.01,0.9)
        
        # axL.spines['left'].set_visible(False)
        # axL.tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=30)
        # axL.tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=15)
        # axL.tick_params(axis='x',    which='major', pad = 8)
        
        # axL.set_xticks([0.1,0.3,0.5,0.7,0.9])
        # axL.set_xticklabels(['',r'$0.3$','',r'$0.7$',''])
        
        minorLocator = MultipleLocator(0.1)
        axL.xaxis.set_minor_locator(minorLocator)
        axL.yaxis.set_minor_locator(minorLocator)      
        axL.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        axL.axhline(0,ls='--',color='black',alpha=0.5,zorder=5)
        ax.axhline(0,ls='--',color='black',alpha=0.5,zorder=5)
        ax.axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)

        majorLocator = MultipleLocator(0.5)
        ax.set_ylim(-0.1,1.4)
        axL.set_ylim(-0.1,1.4)
        
        # majorLocator = MultipleLocator(0.3)
        # ax.set_ylim(-0.1,0.8)
        # axL.set_ylim(-0.1,0.8)
        
        ax.yaxis.set_major_locator(majorLocator)
        axL.yaxis.set_major_locator(majorLocator)
       
        # py.setp(axL.get_xticklabels(),visible=True)

        
        ax.spines['right'].set_visible(False)

    
        # ax.set_xlim(1e-4,0.1)
        # ax.set_xticks([ 1e-4,1e-3,1e-2,0.1])
        # ax.set_xticklabels(['',r'$10^{-3}$','',r'$10^{-1}$'])
        

        # ax.tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=30)
        # ax.tick_params(axis='both', which='minor', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=15)
        # ax.tick_params(axis='x',    which='major', pad = 17)

        # for spine in ax.spines.values():
        #     spine.set_color("black")  # Change color to dark
        #     spine.set_linewidth(2)    # Make it thicker
    
        # for spine in axL.spines.values():
        #     spine.set_color("black")
        #     spine.set_linewidth(2)
            
        # axL.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)
        # ax.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)

        


    axL.set_xlabel(r'\boldmath$x$',size=150)
    axL.xaxis.set_label_coords(0.94,0.02)
    
    ax.set_ylabel('')

    # ax.yaxis.set_label_coords(-0.2,0.5)


    # ax.text(0.05,0.05,r'{$Q^2 = %s$'%Q2 + ' ' + r'{\textrm{GeV}}' + r'$^2$}', transform=ax.transAxes,size=50)
    # ax.text(0.5,0.1,r'$\mathrm{PRELIMINARY}$', transform=ax.transAxes,size=60,zorder=10)

    # ax.legend(handles,labels,loc='upper left',fontsize=100,frameon=0,handletextpad=0.3,handlelength=0.7,ncol=1,columnspacing=0.6,bbox_to_anchor=(0,1.147),labelspacing = 0.07)

    #axs [4].axis('off')   
    #axLs[4].axis('off') 


    return hand['ratdv']
    
def plot_ratio_d_2(wdir1,wdir2,ax,axL,istep,Q2=4):
    # load_config('%s/input.py'%wdir1)
    # istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 
    
    hand={}

    if Q2==None: Q2 = conf['Q20']

    filename1='%s/data/tpdf-Q2=%3.5f.dat'%(wdir1,Q2)
    #--load data if it exists
    try:
        data1=load(filename1)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir1,Q2)
        data1=load(filename1)    
    filename2='%s/data/tpdf-Q2=%3.5f.dat'%(wdir2,Q2)
    #--load data if it exists
    try:
        data2=load(filename2)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir2,Q2)
        data2=load(filename2)
    
        
    replicas1=core.get_replicas(wdir1)
    replicas2=core.get_replicas(wdir2)

    X=data1['X']
    handles,labels = [],[]
    for flav in data1['XF']:
        std1  = np.std (data1['XF'][flav],axis=0)
        value1 = np.mean(data1['XF'][flav],axis=0)
        std2  = np.std (data2['XF'][flav],axis=0)
        value2 = np.mean(data2['XF'][flav],axis=0)
        rel1 = abs(std1/value1)
        rel2 = abs(std2/value2)
        # if   flav=='uv':
        #     color = 'red'
        #     hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        #     ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4)
        if flav=='dv':
            color = 'orange'
            hand['rat2%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        else: continue
        
        # handles.append(hand['rat%s'%flav])
        # if   flav=='uv': labels.append(r'\boldmath{$u_v$}')
        if flav=='dv': labels.append(r'\boldmath{$d_v$}')
        else: continue
        # axL.set_ylim(0,1.15)
        # ax.set_ylim(0,1.15)
        # axL.set_xlim(0.01,0.9)
        
        # axL.spines['left'].set_visible(False)
        # axL.tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=30)
        # axL.tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=15)
        # axL.tick_params(axis='x',    which='major', pad = 8)
        
        # axL.set_xticks([0.1,0.3,0.5,0.7,0.9])
        # axL.set_xticklabels(['',r'$0.3$','',r'$0.7$',''])
        
        minorLocator = MultipleLocator(0.1)
        axL.xaxis.set_minor_locator(minorLocator)
        axL.yaxis.set_minor_locator(minorLocator)      
        axL.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)

        # majorLocator = MultipleLocator(0.5)
        # ax.set_ylim(0,1.4)
        # axL.set_ylim(0,1.4)
        
        # majorLocator = MultipleLocator(0.3)
        # ax.set_ylim(0,0.8)
        # axL.set_ylim(0,0.8)
        
        # ax.yaxis.set_major_locator(majorLocator)
        # axL.yaxis.set_major_locator(majorLocator)
       
        # py.setp(axL.get_xticklabels(),visible=True)

        
        ax.spines['right'].set_visible(False)
    
        # ax.set_xlim(1e-4,0.1)
        # ax.set_xticks([ 1e-4,1e-3,1e-2,0.1])
        # ax.set_xticklabels(['',r'$10^{-3}$','',r'$10^{-1}$'])
        

        # ax.tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=30)
        # ax.tick_params(axis='both', which='minor', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=15)
        # ax.tick_params(axis='x',    which='major', pad = 17)

        # for spine in ax.spines.values():
        #     spine.set_color("black")  # Change color to dark
        #     spine.set_linewidth(2)    # Make it thicker
    
        # for spine in axL.spines.values():
        #     spine.set_color("black")
        #     spine.set_linewidth(2)
            
        # axL.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)
        # ax.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)




    axL.set_xlabel(r'\boldmath$x$',size=150)
    axL.xaxis.set_label_coords(0.94,0.02)
    
    ax.set_ylabel('')

    return hand['rat2dv']
    # ax.yaxis.set_label_coords(-0.2,0.5)


    # ax.text(0.05,0.05,r'{$Q^2 = %s$'%Q2 + ' ' + r'{\textrm{GeV}}' + r'$^2$}', transform=ax.transAxes,size=50)
    # ax.text(0.5,0.1,r'$\mathrm{PRELIMINARY}$', transform=ax.transAxes,size=60,zorder=10)

    # ax.legend(handles,labels,loc='upper left',fontsize=100,frameon=0,handletextpad=0.3,handlelength=0.7,ncol=1,columnspacing=0.6,bbox_to_anchor=(0,1.147),labelspacing = 0.07)

    #axs [4].axis('off')   
    #axLs[4].axis('off') 



def plot_ratio_u_2(wdir1,wdir2,ax,axL,istep,Q2=4):
    # load_config('%s/input.py'%wdir1)
    # istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 
    
    hand={}

    if Q2==None: Q2 = conf['Q20']

    filename1='%s/data/tpdf-Q2=%3.5f.dat'%(wdir1,Q2)
    #--load data if it exists
    try:
        data1=load(filename1)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir1,Q2)
        data1=load(filename1)    
    filename2='%s/data/tpdf-Q2=%3.5f.dat'%(wdir2,Q2)
    #--load data if it exists
    try:
        data2=load(filename2)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir2,Q2)
        data2=load(filename2)
    
        
    replicas1=core.get_replicas(wdir1)
    replicas2=core.get_replicas(wdir2)

    X=data1['X']
    handles,labels = [],[]
    for flav in data1['XF']:
        std1  = np.std (data1['XF'][flav],axis=0)
        value1 = np.mean(data1['XF'][flav],axis=0)
        std2  = np.std (data2['XF'][flav],axis=0)
        value2 = np.mean(data2['XF'][flav],axis=0)
        rel1 = abs(std1/value1)
        rel2 = abs(std2/value2)
        if   flav=='uv':
            color = 'orange'
            hand['rat2%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4,ls='--')
            ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4,ls='--')
        # elif flav=='dv':
        #     color = 'blue'
        #     hand['rat%s'%flav] ,= axL.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        #     ax.plot(X,std1/std2,color=color ,alpha=1, lw = 4, ls = '--')
        else: continue
        
        # handles.append(hand['rat%s'%flav])
        if   flav=='uv': labels.append(r'\boldmath{$u_v$}')
        # elif flav=='dv': labels.append(r'\boldmath{$d_v$}')
        else: continue
        # axL.set_ylim(0,1.15)
        # ax.set_ylim(0,1.15)
        # axL.set_xlim(0.01,0.9)
        
        # axL.spines['left'].set_visible(False)
        # axL.tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=30)
        # axL.tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=15)
        # axL.tick_params(axis='x',    which='major', pad = 8)
        
        # axL.set_xticks([0.1,0.3,0.5,0.7,0.9])
        # axL.set_xticklabels(['',r'$0.3$','',r'$0.7$',''])
        
        minorLocator = MultipleLocator(0.1)
        axL.xaxis.set_minor_locator(minorLocator)
        axL.yaxis.set_minor_locator(minorLocator)      
        axL.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axhline(1,ls='-',color='black',alpha=0.5,zorder=5)
        ax.axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)

        # majorLocator = MultipleLocator(0.5)
        # ax.set_ylim(0,1.4)
        # axL.set_ylim(0,1.4)
        
        # majorLocator = MultipleLocator(0.3)
        # ax.set_ylim(0,0.8)
        # axL.set_ylim(0,0.8)
        
        # ax.yaxis.set_major_locator(majorLocator)
        # axL.yaxis.set_major_locator(majorLocator)
       
        # py.setp(axL.get_xticklabels(),visible=True)

        
        ax.spines['right'].set_visible(False)
        # ax.set_xlim(1e-4,0.1)
        # ax.set_xticks([ 1e-4,1e-3,1e-2,0.1])
        # ax.set_xticklabels(['',r'$10^{-3}$','',r'$10^{-1}$'])
        

        # ax.tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=30)
        # ax.tick_params(axis='both', which='minor', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=15)
        # ax.tick_params(axis='x',    which='major', pad = 17)

        # for spine in ax.spines.values():
        #     spine.set_color("black")  # Change color to dark
        #     spine.set_linewidth(2)    # Make it thicker
    
        # for spine in axL.spines.values():
        #     spine.set_color("black")
        #     spine.set_linewidth(2)
            
        # axL.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)
        # ax.axhline(1.0,ls='--',color='black',alpha=0.5,zorder=5)




    axL.set_xlabel(r'\boldmath$x$',size=150)
    axL.xaxis.set_label_coords(0.94,0.02)
    
    # ax.set_ylabel(r'\boldmath$\delta^{\rm EIC}/\delta^{\rm JAMDiFF}$',size=60)
    # ax.yaxis.set_label_coords(-0.22,0.5)


    return hand['rat2uv']


    # ax.text(0.05,0.05,r'{$Q^2 = %s$'%Q2 + ' ' + r'{\textrm{GeV}}' + r'$^2$}', transform=ax.transAxes,size=50)
    # ax.text(0.5,0.1,r'$\mathrm{PRELIMINARY}$', transform=ax.transAxes,size=60,zorder=10)

    # ax.legend(handles,labels,loc='upper left',fontsize=100,frameon=0,handletextpad=0.3,handlelength=0.7,ncol=1,columnspacing=0.6,bbox_to_anchor=(0,1.147),labelspacing = 0.07)

    #axs [4].axis('off')   
    #axLs[4].axis('off')
    