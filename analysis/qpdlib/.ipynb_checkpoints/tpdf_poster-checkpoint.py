import sys,os
import numpy as np
import copy

#--matplotlib
import matplotlib
matplotlib.use('Agg')
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import LogLocator, NullFormatter
matplotlib.rcParams['text.usetex'] = True
matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
import matplotlib.gridspec as gridspec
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

from analysis.qpdlib.ratio import plot_ratio_u, plot_ratio_d , plot_ratio_u_2, plot_ratio_d_2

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
        #core.mod_conf(istep,core.get_replicas(wdir)[cnt])   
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
    
    filename1='%s/data/tpdf-stdev-Q2=%3.5f.xlsx'%(wdir,Q2[0])

    save({'X':X,'Q2':Q2,'XF':XF,'SB':SB},filename)
    print ('Saving data to %s'%filename)

def plot_xf_main(wdir,Q2,mode=0,xbool=True):
    #--mode 0: plot each replica
    #--mode 1: plot average and standard deviation of replicas 
    wdir0 = wdir
    print(xbool)
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=2,2
    N = nrows*ncols
    fig = py.figure(figsize=(40,20))
    axs,axLs = {},{}
    
    gs = gridspec.GridSpec(2, 2, height_ratios=[2,1], width_ratios=[1,1])

    axs[1] = fig.add_subplot(gs[0, 0])   
    axs[2] = fig.add_subplot(gs[0, 1])   
    axs[3] = fig.add_subplot(gs[1, 0])   
    axs[4] = fig.add_subplot(gs[1, 1])


    
    for i in range(N):
        divider = make_axes_locatable(axs[i+1])
        axLs[i+1] = divider.append_axes("right", size="100%", pad=0, sharey=axs[i+1])
    
        
    hand = {}

    if Q2==None: Q2 = conf['Q20']

    filename='%s/data/tpdf-Q2=%3.5f.dat'%(wdir,Q2)
    #--load data if it exists
    try:
        data=load(filename)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir,Q2)
        data=load(filename)
    filename1='%s/data/tpdf-Q2-stdev=%3.5f.xlsx'%(wdir,Q2)
    dict = {'X':data['X'],'stdev-uv':np.std(data['XF']['uv'],axis=0),'stdev-dv':np.std(data['XF']['dv'],axis=0),'stdev-ub':np.std(data['XF']['ub'],axis=0),'stdev-db':np.std(data['XF']['db'],axis=0)}
    dict = pd.DataFrame(dict)
    dict.to_excel(filename1)
    
    replicas=core.get_replicas(wdir)
    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc) 
    best_cluster=cluster_order[0]

    X=data['X']

    for flav in data['XF']:
        mean = np.mean(data['XF'][flav],axis=0)
        std  = np.std (data['XF'][flav],axis=0)

        if   flav=='uv':
            axL = axLs[1]
            ax = axs[1]
        elif flav=='dv':
            axL = axLs[2]
            ax = axs[2]
#         elif flav=='ub': ax,axL = axs[3],axLs[3]
#         elif flav=='db': ax,axL = axs[4],axLs[4]
        else: continue

        #--plot each replica
        if mode==0:
            for i in range(len(data['XF'][flav])):
                hand['thy'] ,= axL              .plot(X,np.array(data['XF'][flav][i]),color='blue',alpha=0.5)
 
        #--plot average and standard deviation
        if mode==1:
            hand['thy']  = ax.fill_between(X,(mean-std),(mean+std),color='blue',alpha=0.7,zorder=1)
            axL              .fill_between(X,(mean-std),(mean+std),color='blue',alpha=0.7,zorder=1)
#------------------------------------------------------------------------------------------------
#plot baseline
    wdir1 = wdir
    if xbool:
        wdir = './baseline-it-par-x'
    else:
        wdir = './baseline'
    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 



    if Q2==None: Q2 = conf['Q20']

    filename='%s/data/tpdf-Q2=%3.5f.dat'%(wdir,Q2)
    #--load data if it exists
    try:
        data=load(filename)
    #--generate data and then load it if it does not exist
    except:
        gen_xf(wdir,Q2)
        data=load(filename)
        
    replicas=core.get_replicas(wdir)
    cluster,colors,nc,cluster_order = classifier.get_clusters(wdir,istep,kc) 
    best_cluster=cluster_order[0]

    X=data['X']

    for flav in data['XF']:
        mean = np.mean(data['XF'][flav],axis=0)
        std  = np.std (data['XF'][flav],axis=0)

        if   flav=='uv':
            axL = axLs[1]
            ax = axs[1]
        elif flav=='dv':
            axL = axLs[2]
            ax = axs[2]
        else: continue

        #--plot each replica
 
        #--plot average and standard deviation
        if mode==1:
            hand['thy1']  = ax.fill_between(X,(mean-std),(mean+std),color='red',alpha=0.7,zorder=0)
            axL              .fill_between(X,(mean-std),(mean+std),color='red',alpha=0.7,zorder=0)


    axLs[1].set_ylim(-0.02,0.35)
    axs[1].set_ylim(-0.02,0.35)

    axLs[2].set_ylim(-0.12,0.08)
    axs[2].set_ylim(-0.12,0.08)

    majorLocator = MultipleLocator(0.1)
    axLs[1].yaxis.set_major_locator(majorLocator)
    axs[1].yaxis.set_major_locator(majorLocator)  
    
    minorLocator = MultipleLocator(0.025)
    axLs[1].yaxis.set_minor_locator(minorLocator)
    axs[1].yaxis.set_minor_locator(minorLocator)

    
    majorLocator = MultipleLocator(0.05)
    axLs[2].yaxis.set_major_locator(majorLocator)
    axs[2].yaxis.set_major_locator(majorLocator)   

    minorLocator = MultipleLocator(0.0125)
    axLs[2].yaxis.set_minor_locator(minorLocator)
    axs[2].yaxis.set_minor_locator(minorLocator)

    
    for i in range(N):
            axLs[i+1].set_xlim(0.1,0.98)
            axLs[i+1].spines['left'].set_visible(False)
            axLs[i+1].tick_params(axis='both', which='major', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=20,width=1.5)
            axLs[i+1].tick_params(axis='both', which='minor', top=True, right=True, left=False, labelright=False, labelleft=False, direction='in',labelsize=80,length=10,width=1)
            axLs[i+1].tick_params(axis='x',    which='major', pad = 25)
            
            axLs[i+1].set_xticks([0.1,0.4,0.7])
            axLs[i+1].set_xticklabels([r'$0.1$',r'$0.4$',r'$0.7$',])
            
            minorLocator = MultipleLocator(0.1)
            axLs[i+1].xaxis.set_minor_locator(minorLocator)
                    
            
    
            
            axs[i+1].spines['right'].set_visible(False)
            axs[i+1].semilogx()
            axs[i+1].xaxis.set_minor_locator(LogLocator(base=10.0, subs=range(2, 10), numticks=10))
            axs[i+1].set_xlim(1e-5,0.1)
            axs[i+1].set_xticks([ 1e-5, 1e-4,1e-3,1e-2,0.1])
            axs[i+1].set_xticklabels(['',r'$10^{-4}$','',r'$10^{-2}$',''])
    
            axs[i+1].tick_params(axis='both', which='major', top=True, right=False, left=True, labelright=False, direction='in',labelsize=80,length=20,width=1.5)
            axs[i+1].tick_params(axis='both', which='minor', top=True, bottom = True, right=False, left=True, labelright=False, direction='in',length=10,width=1)
            axs[i+1].tick_params(axis='x',    which='major', pad = 25)

            
            for spine in axs[i+1].spines.values():
                spine.set_color("black")  # Change color to dark
                spine.set_linewidth(2)    # Make it thicker
        
            for spine in axLs[i+1].spines.values():
                spine.set_color("black")
                spine.set_linewidth(2)
    


    

    
    axLs[1].axhline(0.0,ls='-',color='black',alpha=0.5,zorder=5)
    axs[1].axhline(0.0,ls='-',color='black',alpha=0.5,zorder=5)
    axs[1].axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)
    axLs[2].axhline(0.0,ls='-',color='black',alpha=0.5,zorder=5)
    axs[2].axhline(0.0,ls='-',color='black',alpha=0.5,zorder=5)
    axs[2].axvline(0.1,ls='--',color='black',alpha=0.5,zorder=5)
    
    
    # axLs[1].set_xlabel(r'\boldmath$x$',size=150)
    axLs[2].set_xlabel(r'\boldmath$x$',size=150)   
    # axLs[1].xaxis.set_label_coords(0.97,0.005)
    axLs[2].xaxis.set_label_coords(0.94,0.02)

    axLs[1].tick_params(labelright=False)
    axs[2].tick_params(labelleft=True)

    axs[1].tick_params(labelbottom=False)
    axLs[1].tick_params(labelbottom=False)

    axs[2].tick_params(labelbottom=False)
    axLs[2].tick_params(labelbottom=False)

    axs[1].set_ylabel(r'\boldmath$x h_1(x)$',size=90)
    axs[1].yaxis.set_label_coords(-0.22,0.5)

    axs[1] .text(0.1 ,0.86  ,r'\boldmath{$u_v$}'     , transform=axs[1] .transAxes,size=150)
    axs[2].text(0.1 ,0.83 ,r'\boldmath{$d_v$}'     , transform=axs[2].transAxes,size=150)

#     axs[4].axis('off')
#     axLs[4].axis('off')
    
    axs[2].text(0.1,0.2 ,r'$\mathbf{\mu^2 = %s}$'% Q2+' '+r'$\boldsymbol{\mathrm{GeV}^{2}}$' 
, transform=axs[2].transAxes,size=50)



    #--plot Soffer Bound
    X = data['SB']['X']
    uv  = data['SB']['uv']
    dv  = data['SB']['dv']

    hand['SB'] ,= axs [1].plot(X, uv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axs [1].plot(X,-uv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axs [2].plot(X, dv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axs [2].plot(X,-dv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axLs[1].plot(X, uv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axLs[1].plot(X,-uv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axLs[2].plot(X, dv ,color='blue',ls=':',alpha=1.0,zorder=7)
    hand['SB'] ,= axLs[2].plot(X,-dv ,color='blue',ls=':',alpha=1.0,zorder=7)          

    handles,labels = [],[]
    
    handles.append(hand['thy1'])
    handles.append(hand['thy'])
    handles.append(hand['SB'])
    
    
    labels.append(r'\textrm{\textbf{JAMDiFF}}')
    # labels.append(r'$\boldsymbol{\mathrm{+CLAS}(p)}\\[0.5cm] \boldsymbol{+\mathrm{SoLID}(^3\mathrm{He})}$')
    # labels.append(r'$\boldsymbol{\mathrm{+EIC}(p)}$')
    labels.append(r'$\boldsymbol{\mathrm{+EIC}(p+^3\mathrm{He})}$')
    # labels.append(r'\textrm{\textbf{JAMDiFF\\ \\+CLAS(p)\\+SoLID($^3$He)}}')
    labels.append(r'\textrm{\textbf{Soffer Bound}}')


    plot_ratio_u(wdir1,wdir,axs[3],axLs[3],istep)
    plot_ratio_d(wdir1,wdir,axs[4],axLs[4],istep)

    # plot_ratio_u(wdir1,wdir,axs[3],axLs[3],istep)
    # handles.append(plot_ratio_d(wdir1,wdir,axs[4],axLs[4],istep))
    # labels.append(r'$\boldsymbol{\delta^{\rm EIC}/\delta^{\rm JAMDiFF}}$')
    # plot_ratio_u_2(wdir1,'./results-tpdf-par-early-x',axs[3],axLs[3],istep)
    # handles.append(plot_ratio_d_2(wdir1,'./results-tpdf-par-early-x',axs[4],axLs[4],istep))
    # labels.append(r'$\boldsymbol{\delta^{\rm EIC}/\delta^{\rm{ early EIC}}}$')
    # axs[1].legend(handles,labels,loc='center left',fontsize=50,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0, bbox_to_anchor=(0, 0.55))

    

    axs[1].legend(handles,labels,loc='center left',fontsize=60,frameon=0,handletextpad=0.3,handlelength=0.9,ncol=1,columnspacing=1.0, bbox_to_anchor=(0, 0.62))


 
    py.tight_layout()
    py.subplots_adjust(wspace = 0.2,hspace=0, bottom=0.1, top=0.99,left=0.1,right=0.99)
    filename = '%s/gallery/tpdfs-Q2=%3.5f-poster-1'%(wdir0,Q2)
    if mode==1: filename += '-bands'

    filename+='.png'

    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    py.clf()
    print ('Saving figure to %s'%filename)

def plot_xf(wdir,Q2=None,mode=0,xbool=True):

    plot_xf_main(wdir,Q2,mode=mode,xbool=xbool)


#--tpdf moments (truncated)
def gen_moments_trunc(wdir, Q2 = 4, flavors = ['uv','dv','u','d','ub','db'], mom = 1, xmin = 0.006, xmax = 0.99):
    load_config('%s/input.py' % wdir)
    istep = core.get_istep()

    replicas = core.get_replicas(wdir)

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
            print('tpdf not an active or passive distribution')
            return

    conf['SofferBound'] = False
    resman = RESMAN(nworkers = 1, parallel = False, datasets = False, load_lhapdf=False)
    parman = resman.parman
    parman.order = replicas[0]['order'][istep]

    tpdf = conf['tpdf']

    ## setup kinematics
    xs = np.geomspace(xmin,0.1,100)
    xs = np.append(xs, np.linspace(0.1, xmax, 100))
    if Q2 == None: Q2 = conf['Q20']
    Q2 = Q2 * np.ones(len(xs))
    print('\ngenerating moment %d for tpdf from %s at Q2 = %3.2f from %3.2f to %3.2f' % (mom, wdir, Q2[0], xmin, xmax))

    ## compute moments for all replicas
    moments = {}
    n_replicas = len(replicas)

    power = mom - 2

    for i in range(n_replicas): ## using 'scipy.integrate.cumtrapz' takes about 9.984 seconds for 100 x points, 4 flavors and 516 replicas
        lprint('%d/%d' % (i + 1, n_replicas))

        parman.order = copy.copy(replicas[i]['order'][istep])
        parman.set_new_params(replicas[i]['params'][istep], initial = True)

        for flavor in flavors:
            if flavor not in moments:
                moments[flavor] = []
            if flavor == 'uv':
                func = lambda x:  x**power*(tpdf.get_xF(x, Q2, 'u') - tpdf.get_xF(x, Q2, 'ub'))
            elif flavor == 'dv':
                func = lambda x:  x**power*(tpdf.get_xF(x, Q2, 'd') - tpdf.get_xF(x, Q2, 'db'))
            elif flavor == 'db-ub':
                func = lambda x:  x**power*(tpdf.get_xF(x, Q2, 'db') - tpdf.get_xF(x, Q2, 'ub'))
            else:
                func = lambda x:  x**power*tpdf.get_xF(x, Q2, flavor)

            function_values = func(xs)
            moment_temp = cumtrapz(function_values, xs, initial = 0.0)
            moment_temp = np.array(moment_temp)
            moment_max = moment_temp[-1]
            moments[flavor].append(moment_max - moment_temp)
    print()

    MOM = {}
    #--get moment for xmin
    for flavor in flavors:
        MOM[flavor] = []
        for i in range(n_replicas):
            MOM[flavor].append(moments[flavor][i][0])


    checkdir('%s/data' % wdir)
    filename = '%s/data/tpdf-truncmom-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2[0])
    save({'X': xs, 'Q2': Q2, 'XF': moments, 'moments': MOM}, filename)

#--tpdf moments (full)
def gen_moments(wdir, Q2 = 4, flavors = ['uv','dv','u','d','ub','db'], mom = 1):
    load_config('%s/input.py' % wdir)
    istep = core.get_istep()

    replicas = core.get_replicas(wdir)

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
            print('tpdf not an active or passive distribution')
            return

    conf['SofferBound'] = False
    resman = RESMAN(nworkers = 1, parallel = False, datasets = False, load_lhapdf=False)
    parman = resman.parman
    parman.order = replicas[0]['order'][istep]

    tpdf = conf['tpdf-mom']

    ## setup kinematics
    if Q2 == None: Q2 = conf['Q20']
    print('\ngenerating full moment %d for tpdf from %s at Q2 = %3.2f' % (mom, wdir, Q2))

    ## compute moments for all replicas
    moments = {}
    n_replicas = len(replicas)

    for i in range(n_replicas):
        lprint('%d/%d' % (i + 1, n_replicas))

        parman.order = copy.copy(replicas[i]['order'][istep])
        parman.set_new_params(replicas[i]['params'][istep], initial = True)

        tpdf.evolve([Q2])
        storage = tpdf.storage[Q2]

        for flavor in flavors:
            if flavor not in moments:
                moments[flavor] = []
            if flavor == 'quark':
                func = storage['u'] + storage['ub'] + storage['d'] + storage['db'] + \
                       storage['s'] + storage['sb'] + storage['c'] + storage['cb']
            elif flavor == 'uv':
                func = storage['u'] - storage['ub']
            elif flavor == 'dv':
                func = storage['d'] - storage['db']
            elif flavor == 'db-ub':
                func = storage['db'] - storage['ub']
            elif flavor == 'sp':
                func = storage['s']  + storage['sb']
            else:
                func = storage[flavor]

            func = np.real(func[mom-1])

            moments[flavor].append(func)

    print()


    checkdir('%s/data' % wdir)
    save({'Q2': Q2, 'moments': moments}, '%s/data/tpdf-moment-%d-Q2=%3.5f.dat' % (wdir,mom,Q2))







