#!/usr/bin/env python
import sys,os
import numpy as np
import pylab as py
from tools.tools import load,checkdir
from tools.config    import conf,load_config
from analysis.corelib import core



#--matplotlib
import matplotlib
import matplotlib.gridspec as gridspec
matplotlib.use('Agg')
matplotlib.rcParams['text.latex.preamble']=r'\usepackage{amsmath}'
matplotlib.rc('text',usetex=True)
import pylab as py
from matplotlib.ticker import MultipleLocator
from matplotlib.ticker import ScalarFormatter, NullFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colors import LogNorm
import  matplotlib as mpl
from matplotlib import cm
import scipy.stats as stats

from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

#--set lhapdf data path
version = int(sys.version[0])
os.environ["LHAPDF_DATA_PATH"] = '/work/JAM/ccocuzza/lhapdf/python%s/sets'%version

cwd = 'plots'

def confidence_ellipse(x, y, ax, n_std=3.0, facecolor='none', **kwargs):
    """
    Create a plot of the covariance confidence ellipse of *x* and *y*.

    Parameters
    ----------
    x, y : array-like, shape (n, )
        Input data.

    ax : matplotlib.axes.Axes
        The axes object to draw the ellipse into.

    n_std : float
        The number of standard deviations to determine the ellipse's radiuses.

    Returns
    -------
    matplotlib.patches.Ellipse

    Other parameters
    ----------------
    kwargs : `~matplotlib.patches.Patch` properties
    """
    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
    # Using a special case to obtain the eigenvalues of this
    # two-dimensionl dataset.
    ell_radius_x = np.sqrt(1 + pearson)
    ell_radius_y = np.sqrt(1 - pearson)
    ellipse = Ellipse((0, 0),
        width=ell_radius_x * 2,
        height=ell_radius_y * 2,
        facecolor=facecolor,
        edgecolor=None,
        **kwargs)

    # Calculating the stdandard deviation of x from
    # the squareroot of the variance and multiplying
    # with the given number of standard deviations.
    scale_x = np.sqrt(cov[0, 0]) * n_std
    mean_x = np.mean(x)

    # calculating the stdandard deviation of y ...
    scale_y = np.sqrt(cov[1, 1]) * n_std
    mean_y = np.mean(y)

    transf = transforms.Affine2D() \
        .rotate_deg(45) \
        .scale(scale_x, scale_y) \
        .translate(mean_x, mean_y)

    ellipse.set_transform(transf + ax.transData)
    return ax.add_patch(ellipse)

def get_data(wdir,dist,Q2):
    msg='%s/%s-Q2-%d-xmin-0.000000.dat'
    tab=load(msg%(wdir,dist,Q2))
    return np.array(tab)

def plot(ax,wdir,color,center=False):
    n=50
    x=get_data(wdir,'deltau',4)
    y=get_data(wdir,'deltad',4)

    b=confidence_ellipse(x, y, ax, n_std=1
        ,lw=1,facecolor=color,alpha=0.7,zorder=1)

    if center:
        bb,=ax.plot(np.mean(x),np.mean(y),'%so'%color,markersize=10,alpha=0.8,zorder=5)

        return (b,bb)

    else:

        return b

# CLAS

def plot_tensorcharge_c(wdir,mode=1,Q2=4,trunc=False,xmin=0.006,xmax=0.99):

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=1,2
    fig = py.figure(figsize=(16,6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[6, 4])
    ##############################################
    ax=py.subplot(gs[0])

    H,L=[],[]
    
    #--plot JAM3D
    # if mode==0: 
        
    #     du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    #     dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    #     bb =ax.scatter(du,dd,color='green',s=8,alpha=0.7,zorder=1)
    #     H.append((bb))
   
    # if mode==1: 

    #     h=plot(ax,'%s/data/JAM3D/JAM23/noLQCD'%cwd,'g',center=False)
    #     H.append(h)

    # L.append(r'${\rm JAM3D (no LQCD)}$')
    
    
    #--plot JAMDIFF
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='red',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'${\boldsymbol{\rm JAMDIFF}}$')



    #--plot our result
    Q2 = 4

    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%(wdir,Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightblue')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='blue',alpha=0.7,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+CLAS12(p)}}$')
    # L.append(r'$\mathrm{JAMDIFF+CLAS(EIC(p)}$')


    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./resultsc22',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='forestgreen')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='forestgreen',alpha=0.7,zorder=2)
        H.append(b)
    L.append(r'${\boldsymbol{\rm +CLAS22(p)}}$')

    #--plot JAMDIFF+LQCD 
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-lqcd',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='orangered',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'$\boldsymbol{{\rm +LQCD}}$')
    
    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./resultsc-lattice',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='green')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='cyan',alpha=0.6,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+CLAS12(p)}\mathrm{+LQCD}}$')


    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./resultsc22-lattice',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightgreen')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='lightgreen',alpha=0.7,zorder=2)
        H.append(b)
    L.append(r'${\boldsymbol{\rm +CLAS22(p)+LQCD}}$')
    

    
    
    # # Goldstein~et~al (4 GeV^2)
    # u = 0.860
    # du=0.248
    # d= -0.119
    # dd=0.060
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='kD',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Goldstein~et~al~(2014)$')
   
    # Radici,~Bacchetta~(2018) (4 GeV^2)
    # u = 0.39
    # du=0.10
    # d= -0.11
    # dd=0.26
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='ks',\
    #             markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'\rm Radici,~Bacchetta~(2018)')

    #Gupta~et~al (4 GeV^2)
    u =0.790
    du=0.027
    d= -0.198
    dd=0.010
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='m>',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Gupta~et~al~(2018)$')
 

    # Alexandrou~et~al (4 GeV^2)
    u =0.729
    du=0.022
    d= -0.208
    dd=0.008
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='mx',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Alexandrou~et~al~(2020)$')
    
    
    
    # # Pitschmann~et~al (4 GeV^2)
    # u =0.55
    # du=0.08
    # d= -0.11
    # dd=0.02
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='c^',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Pitschmann~et~al~(2015)$')
    
    # ax.set_xlim(0.25,0.75)
    # ax.set_xticks([.3,.5,.7])

    # ax.set_ylim(-0.3,0.2)
    # ax.set_yticks([-0.2,-0.1,0,0.1])


    # ax.set_xlabel(r'\boldmath{$\delta u$}',size=80)
    # ax.set_ylabel(r'\boldmath{$\delta d$}',size=80,rotation=0)
    # ax.xaxis.set_label_coords(0.98, -0.01)
    # ax.yaxis.set_label_coords(-0.02, 0.95)
    # ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=60,length=40)
    # ax.tick_params(axis='x', pad=10)
    # ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,length=20)
   
    # ax.text(0.85,0.1,r'$Q^2 = %d~{\rm GeV}^2$'%Q2,transform=ax.transAxes, size=70)
    # ax.text(0.1,0.09,r'{PRELIMINARY}',transform=ax.transAxes, size=70)
 
    # minorLocator = MultipleLocator(0.05)
    # ax.xaxis.set_minor_locator(minorLocator)
    # minorLocator = MultipleLocator(0.05)
    # ax.yaxis.set_minor_locator(minorLocator)
    
    # ax.legend(H,L,loc='upper left',fontsize=80,frameon=0,handletextpad=0.2,ncol=1,columnspacing=1.0)
    
    
    ax.set_xlim(0.4,0.88)
    ax.set_xticks([.4,.5,.6,.7,.8])

    ax.set_ylim(-0.25,0.2)
    ax.set_yticks([-0.2,-0.1,0,0.1])


    ax.set_xlabel(r'\boldmath{$\delta u$}',size=40)
    ax.set_ylabel(r'\boldmath{$\delta d$}',size=40,rotation=0)
    ax.xaxis.set_label_coords(0.97, -0.03)
    ax.yaxis.set_label_coords(-0.07, 0.86)
    ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=35,length=15, width=1.5)
    ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,labelsize=35,length=7, width=1)
   
    ax.text(0.78,0.88,r'$\boldsymbol{\mu^2 = %d~{\rm GeV}^2}$'%Q2,transform=ax.transAxes, size=20)
    # ax.text(0.45,0.5,r'$\mathrm{PRELIMINARY}$',transform=ax.transAxes, size=20)
 
    minorLocator = MultipleLocator(0.05)
    ax.xaxis.set_minor_locator(minorLocator)
    minorLocator = MultipleLocator(0.05)
    ax.yaxis.set_minor_locator(minorLocator)
    # ax.spines['left'].set_position(('outward', 10))  # Move y-axis outward
    # ax.spines['bottom'].set_position(('outward', 10))  # Move x-axis outward



# Adjust figure layout to ensure proper spacing
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.1, top=0.95)
    
    
    ##############################################
   
    ax=py.subplot(gs[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(H,L,loc='center',fontsize=24,frameon=0,handletextpad=0.2,ncol=1,bbox_to_anchor=(0.37,0.5),labelspacing=1,handlelength=1 )
    # H=[]

    # D=[]
    # #         gT     -dgT    +dgT    format  distance
    # #--our result
    # if mode==0:
    #     ax.scatter(gT1,np.zeros(len(gT1)),color='purple',s=10)
    #     ax.text(1.3,0+0.8-1,r'$\rm JAMDiFF+CLAS12$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT1), np.std(gT1)
    #     D.append([mean ,std   ,std   ,'JAMDiFF+CLAS12'     ,'bo',0.08])



    # #--JAMDiFF
    # if mode==0:
    #     ax.scatter(gT,0.9*np.ones(len(gT)),color='red',s=10)
    #     ax.text(1.3,0.97+0.8-1,r'$\rm JAMDiFF$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAMDiFF'     ,'ro',0.08])

    # #--JAM22-3D
    # #D.append([0.90 ,0.05  ,0.05  ,'JAM3D','bo',0.08])
    # #D.append([0.71 ,0.16  ,0.16  ,'JAM3D (no LQCD)','go',0.08])
    # du=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,1.8*np.ones(len(gT)),color='blue',s=8,alpha=0.5)
    #     ax.text(1.3,2*0.97+0.8-1,r'$\rm JAM3D (w/ LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (w/ LQCD)'     ,'go',0.08])
    
    # du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,2.7*np.ones(len(gT)),color='green',s=8,alpha=0.5)
    #     ax.text(1.3,3*0.97+0.8-1,r'$\rm JAM3D (no LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (no LQCD)'     ,'go',0.08])
    
    
    # D.append([0.69 ,0.21  ,0.21  ,"D'Alesio et al (2020)"   ,'ko',0.08])
    # D.append([0.57 ,0.21  ,0.21  ,'Benel et al (2019)'      ,'ko',0.08])
    # D.append([0.53 ,0.25  ,0.25  ,'Radici, Bacchetta (2018)','ks',0.08])
    # D.append([0.61 ,0.25  ,0.15  ,'Kang~et~al~(2015)'       ,'ko',0.08])
    # D.append([0.81 ,0.44  ,0.44  ,'Radici~et~al~(2015)'     ,'ko',0.08])
    # D.append([0.979,0.25  ,0.25  ,'Goldstein~et~al~(2014)'  ,'kD',0.08])
    # D.append([0.64 ,0.32  ,0.28  ,'Anselmino~et~al~(2013)'  ,'ko',0.08])
    
    # D.append([0.936,0.025 ,0.025 ,'Alexandrou~et~al~(2020)' ,'mx',0.08])
    # D.append([0.989,0.0335,0.0335,'Gupta~et~al~(2018)'      ,'m>',0.08])
    # D.append([0.972,0.041 ,0.041 ,'Hasan~et~al~(2018)'      ,'mo',0.08])
    
    # D.append([0.66 ,0.10  ,0.10  ,'Pitschmann~et~al~(2015)' ,'c^',0.08])
    
    # for i in range(len(D)):
    #     d=D[i]
    #     if mode==0: i = i+4
    #     h=ax.errorbar(d[0],0.97*i,xerr=[[d[1]],[d[2]]],fmt='%s'%d[4],markersize=4,capsize=0)
    #     ax.text(d[0]+d[2]+d[5],0.97*i+0.8-1,r'$\rm %s$'%d[3].replace(' ','~'),size=12)
    
    
    
    # #ax.axvline(x=0.87,color='k',ls=':',alpha=0.5)
    # #ax.axvline(x=0.98,color='k',ls='--',alpha=0.5)
    # #ax.axvline(x=0.76,color='k',ls='--',alpha=0.5)
    
    # #ax.text(0.275,0.95,r'$\rm This$',size=8)
    # #ax.text(0.275,0.2,r'$\rm work$',size=8)
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.495, 0.2),xycoords='data')
    # #ax.text(0.15,0.55,r'$\rm JAM20$',size=8)#color='r')
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.52, 0.2),xycoords='data')
    
    # ax.tick_params(axis='both',which='both',direction='in',top=True,labelsize=15)

    # ax.set_xlim(0.1,2.51)
    # ax.set_xticks([0.5,1.0,1.5,2.0])

    # ax.set_ylim(-1,14)
    # ax.set_yticks([])

    # ax.set_xlabel(r'\boldmath{$g_{\rm T}$}',size=20)
    # ax.xaxis.set_label_coords(0.95, -0.02)
    
    # minorLocator = MultipleLocator(0.1)
    # ax.xaxis.set_minor_locator(minorLocator)
    
    
    
    
    
    ###############################################
    py.tight_layout()
    py.subplots_adjust(left=0.07
                    , bottom=None
                    , right=0.99
                    , top=None
                    , wspace=0
                    , hspace=None)

    if trunc==False:
        filename='%s/gallery/gT-Q2=%3.5f-poster'%(wdir,Q2)
    else:
        filename='%s/gallery/gT-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2)
    if mode==1: filename+='-bands'
    filename+='.png'
    #filename+='.pdf'
    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    print('Saving figure to %s'%filename)



# SoLID
def plot_tensorcharge_s(wdir,mode=1,Q2=4,trunc=False,xmin=0.006,xmax=0.99):

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=1,2
    fig = py.figure(figsize=(16,6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[6, 4])
    ##############################################
    ax=py.subplot(gs[0])

    H,L=[],[]
    
    #--plot JAM3D
    # if mode==0: 
        
    #     du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    #     dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    #     bb =ax.scatter(du,dd,color='green',s=8,alpha=0.7,zorder=1)
    #     H.append((bb))
   
    # if mode==1: 

    #     h=plot(ax,'%s/data/JAM3D/JAM23/noLQCD'%cwd,'g',center=False)
    #     H.append(h)

    # L.append(r'${\rm JAM3D (no LQCD)}$')
    
    
    #--plot JAMDIFF
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='red',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'${\boldsymbol{\rm JAMDIFF}}$')



    #--plot our result
    Q2 = 4

    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%(wdir,Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightblue')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='blue',alpha=0.7,zorder=3)
        H.append(b)
    # L.append(r'$\boldsymbol{\mathrm{+CLAS(p)+SoLID}(^3\mathrm{He})}$')
    L.append(r'$\boldsymbol{\mathrm{+EIC}(p+^3\mathrm{He})}$')
    # L.append(r'$\mathrm{JAMDIFF+CLAS(EIC(p)}$')



    #--plot JAMDIFF+LQCD 
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-lqcd',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='orangered',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'$\boldsymbol{{\rm +LQCD}}$')
    
    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./results-tpdf-par-ph-lattice-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='green')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='cyan',alpha=0.6,zorder=3)
        H.append(b)
    # L.append(r'$\boldsymbol{\mathrm{+CLAS(p)+SoLID}(^3\mathrm{He})\mathrm{+LQCD}}$')
    L.append(r'$\boldsymbol{\mathrm{+EIC}(p+^3\mathrm{He})\mathrm{+LQCD}}$')


    

    
    
    # # Goldstein~et~al (4 GeV^2)
    # u = 0.860
    # du=0.248
    # d= -0.119
    # dd=0.060
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='kD',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Goldstein~et~al~(2014)$')
   
    # Radici,~Bacchetta~(2018) (4 GeV^2)
    # u = 0.39
    # du=0.10
    # d= -0.11
    # dd=0.26
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='ks',\
    #             markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'\rm Radici,~Bacchetta~(2018)')

    #Gupta~et~al (4 GeV^2)
    u =0.790
    du=0.027
    d= -0.198
    dd=0.010
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='m>',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Gupta~et~al~(2018)$')
 

    # Alexandrou~et~al (4 GeV^2)
    u =0.729
    du=0.022
    d= -0.208
    dd=0.008
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='mx',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Alexandrou~et~al~(2020)$')
    
    
    
    # # Pitschmann~et~al (4 GeV^2)
    # u =0.55
    # du=0.08
    # d= -0.11
    # dd=0.02
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='c^',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Pitschmann~et~al~(2015)$')
    
    # ax.set_xlim(0.25,0.75)
    # ax.set_xticks([.3,.5,.7])

    # ax.set_ylim(-0.3,0.2)
    # ax.set_yticks([-0.2,-0.1,0,0.1])


    # ax.set_xlabel(r'\boldmath{$\delta u$}',size=80)
    # ax.set_ylabel(r'\boldmath{$\delta d$}',size=80,rotation=0)
    # ax.xaxis.set_label_coords(0.98, -0.01)
    # ax.yaxis.set_label_coords(-0.02, 0.95)
    # ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=60,length=40)
    # ax.tick_params(axis='x', pad=10)
    # ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,length=20)
   
    # ax.text(0.85,0.1,r'$Q^2 = %d~{\rm GeV}^2$'%Q2,transform=ax.transAxes, size=70)
    # ax.text(0.1,0.09,r'{PRELIMINARY}',transform=ax.transAxes, size=70)
 
    # minorLocator = MultipleLocator(0.05)
    # ax.xaxis.set_minor_locator(minorLocator)
    # minorLocator = MultipleLocator(0.05)
    # ax.yaxis.set_minor_locator(minorLocator)
    
    # ax.legend(H,L,loc='upper left',fontsize=80,frameon=0,handletextpad=0.2,ncol=1,columnspacing=1.0)
    
    
    ax.set_xlim(0.4,0.88)
    ax.set_xticks([.4,.5,.6,.7,.8])

    ax.set_ylim(-0.25,0.2)
    ax.set_yticks([-0.2,-0.1,0,0.1])


    ax.set_xlabel(r'\boldmath{$\delta u$}',size=40)
    ax.set_ylabel(r'\boldmath{$\delta d$}',size=40,rotation=0)
    ax.xaxis.set_label_coords(0.97, -0.03)
    ax.yaxis.set_label_coords(-0.07, 0.86)
    ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=35,length=15, width=1.5)
    ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,labelsize=35,length=7, width=1)
   
    ax.text(0.78,0.88,r'$\boldsymbol{\mu^2 = %d~{\rm GeV}^2}$'%Q2,transform=ax.transAxes, size=20)
    # ax.text(0.45,0.5,r'$\mathrm{PRELIMINARY}$',transform=ax.transAxes, size=20)
 
    minorLocator = MultipleLocator(0.05)
    ax.xaxis.set_minor_locator(minorLocator)
    minorLocator = MultipleLocator(0.05)
    ax.yaxis.set_minor_locator(minorLocator)
    # ax.spines['left'].set_position(('outward', 10))  # Move y-axis outward
    # ax.spines['bottom'].set_position(('outward', 10))  # Move x-axis outward



# Adjust figure layout to ensure proper spacing
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.1, top=0.95)
    
    
    ##############################################
   
    ax=py.subplot(gs[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(H,L,loc='center',fontsize=24,frameon=0,handletextpad=0.2,ncol=1,bbox_to_anchor=(0.39,0.5),labelspacing=1.7,handlelength=1 )
    # H=[]

    # D=[]
    # #         gT     -dgT    +dgT    format  distance
    # #--our result
    # if mode==0:
    #     ax.scatter(gT1,np.zeros(len(gT1)),color='purple',s=10)
    #     ax.text(1.3,0+0.8-1,r'$\rm JAMDiFF+CLAS12$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT1), np.std(gT1)
    #     D.append([mean ,std   ,std   ,'JAMDiFF+CLAS12'     ,'bo',0.08])



    # #--JAMDiFF
    # if mode==0:
    #     ax.scatter(gT,0.9*np.ones(len(gT)),color='red',s=10)
    #     ax.text(1.3,0.97+0.8-1,r'$\rm JAMDiFF$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAMDiFF'     ,'ro',0.08])

    # #--JAM22-3D
    # #D.append([0.90 ,0.05  ,0.05  ,'JAM3D','bo',0.08])
    # #D.append([0.71 ,0.16  ,0.16  ,'JAM3D (no LQCD)','go',0.08])
    # du=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,1.8*np.ones(len(gT)),color='blue',s=8,alpha=0.5)
    #     ax.text(1.3,2*0.97+0.8-1,r'$\rm JAM3D (w/ LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (w/ LQCD)'     ,'go',0.08])
    
    # du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,2.7*np.ones(len(gT)),color='green',s=8,alpha=0.5)
    #     ax.text(1.3,3*0.97+0.8-1,r'$\rm JAM3D (no LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (no LQCD)'     ,'go',0.08])
    
    
    # D.append([0.69 ,0.21  ,0.21  ,"D'Alesio et al (2020)"   ,'ko',0.08])
    # D.append([0.57 ,0.21  ,0.21  ,'Benel et al (2019)'      ,'ko',0.08])
    # D.append([0.53 ,0.25  ,0.25  ,'Radici, Bacchetta (2018)','ks',0.08])
    # D.append([0.61 ,0.25  ,0.15  ,'Kang~et~al~(2015)'       ,'ko',0.08])
    # D.append([0.81 ,0.44  ,0.44  ,'Radici~et~al~(2015)'     ,'ko',0.08])
    # D.append([0.979,0.25  ,0.25  ,'Goldstein~et~al~(2014)'  ,'kD',0.08])
    # D.append([0.64 ,0.32  ,0.28  ,'Anselmino~et~al~(2013)'  ,'ko',0.08])
    
    # D.append([0.936,0.025 ,0.025 ,'Alexandrou~et~al~(2020)' ,'mx',0.08])
    # D.append([0.989,0.0335,0.0335,'Gupta~et~al~(2018)'      ,'m>',0.08])
    # D.append([0.972,0.041 ,0.041 ,'Hasan~et~al~(2018)'      ,'mo',0.08])
    
    # D.append([0.66 ,0.10  ,0.10  ,'Pitschmann~et~al~(2015)' ,'c^',0.08])
    
    # for i in range(len(D)):
    #     d=D[i]
    #     if mode==0: i = i+4
    #     h=ax.errorbar(d[0],0.97*i,xerr=[[d[1]],[d[2]]],fmt='%s'%d[4],markersize=4,capsize=0)
    #     ax.text(d[0]+d[2]+d[5],0.97*i+0.8-1,r'$\rm %s$'%d[3].replace(' ','~'),size=12)
    
    
    
    # #ax.axvline(x=0.87,color='k',ls=':',alpha=0.5)
    # #ax.axvline(x=0.98,color='k',ls='--',alpha=0.5)
    # #ax.axvline(x=0.76,color='k',ls='--',alpha=0.5)
    
    # #ax.text(0.275,0.95,r'$\rm This$',size=8)
    # #ax.text(0.275,0.2,r'$\rm work$',size=8)
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.495, 0.2),xycoords='data')
    # #ax.text(0.15,0.55,r'$\rm JAM20$',size=8)#color='r')
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.52, 0.2),xycoords='data')
    
    # ax.tick_params(axis='both',which='both',direction='in',top=True,labelsize=15)

    # ax.set_xlim(0.1,2.51)
    # ax.set_xticks([0.5,1.0,1.5,2.0])

    # ax.set_ylim(-1,14)
    # ax.set_yticks([])

    # ax.set_xlabel(r'\boldmath{$g_{\rm T}$}',size=20)
    # ax.xaxis.set_label_coords(0.95, -0.02)
    
    # minorLocator = MultipleLocator(0.1)
    # ax.xaxis.set_minor_locator(minorLocator)
    
    
    
    
    
    ###############################################
    py.tight_layout()
    py.subplots_adjust(left=0.07
                    , bottom=None
                    , right=0.99
                    , top=None
                    , wspace=0
                    , hspace=None)

    if trunc==False:
        filename='%s/gallery/gT-Q2=%3.5f-poster'%(wdir,Q2)
    else:
        filename='%s/gallery/gT-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2)
    if mode==1: filename+='-bands'
    filename+='.png'
    #filename+='.pdf'
    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    print('Saving figure to %s'%filename)


# CLAS+EIC
def plot_tensorcharge_ce(wdir,mode=1,Q2=4,trunc=False,xmin=0.006,xmax=0.99):

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=1,2
    fig = py.figure(figsize=(16,6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[6, 4])
    ##############################################
    ax=py.subplot(gs[0])

    H,L=[],[]
    
    #--plot JAM3D
    # if mode==0: 
        
    #     du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    #     dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    #     bb =ax.scatter(du,dd,color='green',s=8,alpha=0.7,zorder=1)
    #     H.append((bb))
   
    # if mode==1: 

    #     h=plot(ax,'%s/data/JAM3D/JAM23/noLQCD'%cwd,'g',center=False)
    #     H.append(h)

    # L.append(r'${\rm JAM3D (no LQCD)}$')
    
    
    #--plot JAMDIFF
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-it-par-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='red',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'${\boldsymbol{\rm JAMDIFF}}$')



    #--plot our result
    Q2 = 4

    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%(wdir,Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightblue')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='blue',alpha=0.7,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+CLAS}(p)} \boldsymbol{+\mathrm{EIC}(p+^3\mathrm{He})}$')
    # L.append(r'$\mathrm{JAMDIFF+CLAS(EIC(p)}$')



    #--plot JAMDIFF+LQCD 
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-lqcd',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='orangered',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'$\boldsymbol{{\rm +LQCD}}$')
    
    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./resultsce-tpdf-par-ph-early-lattice-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='green')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='cyan',alpha=0.6,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+CLAS}(p)}\boldsymbol{+\mathrm{EIC}(p+^3\mathrm{He})  \mathrm{+LQCD}}$')


    

    
    
    # # Goldstein~et~al (4 GeV^2)
    # u = 0.860
    # du=0.248
    # d= -0.119
    # dd=0.060
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='kD',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Goldstein~et~al~(2014)$')
   
    # Radici,~Bacchetta~(2018) (4 GeV^2)
    # u = 0.39
    # du=0.10
    # d= -0.11
    # dd=0.26
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='ks',\
    #             markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'\rm Radici,~Bacchetta~(2018)')

    #Gupta~et~al (4 GeV^2)
    u =0.790
    du=0.027
    d= -0.198
    dd=0.010
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='m>',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Gupta~et~al~(2018)$')
 

    # Alexandrou~et~al (4 GeV^2)
    u =0.729
    du=0.022
    d= -0.208
    dd=0.008
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='mx',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Alexandrou~et~al~(2020)$')
    
    
    
    # # Pitschmann~et~al (4 GeV^2)
    # u =0.55
    # du=0.08
    # d= -0.11
    # dd=0.02
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='c^',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Pitschmann~et~al~(2015)$')
    
    # ax.set_xlim(0.25,0.75)
    # ax.set_xticks([.3,.5,.7])

    # ax.set_ylim(-0.3,0.2)
    # ax.set_yticks([-0.2,-0.1,0,0.1])


    # ax.set_xlabel(r'\boldmath{$\delta u$}',size=80)
    # ax.set_ylabel(r'\boldmath{$\delta d$}',size=80,rotation=0)
    # ax.xaxis.set_label_coords(0.98, -0.01)
    # ax.yaxis.set_label_coords(-0.02, 0.95)
    # ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=60,length=40)
    # ax.tick_params(axis='x', pad=10)
    # ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,length=20)
   
    # ax.text(0.85,0.1,r'$Q^2 = %d~{\rm GeV}^2$'%Q2,transform=ax.transAxes, size=70)
    # ax.text(0.1,0.09,r'{PRELIMINARY}',transform=ax.transAxes, size=70)
 
    # minorLocator = MultipleLocator(0.05)
    # ax.xaxis.set_minor_locator(minorLocator)
    # minorLocator = MultipleLocator(0.05)
    # ax.yaxis.set_minor_locator(minorLocator)
    
    # ax.legend(H,L,loc='upper left',fontsize=80,frameon=0,handletextpad=0.2,ncol=1,columnspacing=1.0)
    
    
    ax.set_xlim(0.4,0.88)
    ax.set_xticks([.4,.5,.6,.7,.8])

    ax.set_ylim(-0.35,0.25)
    ax.set_yticks([-0.3,-0.2,-0.1,0,0.1,0.2])
    ax.get_yticklabels()[-1].set_visible(False)

    ax.set_xlabel(r'\boldmath{$\delta u$}',size=40)
    ax.set_ylabel(r'\boldmath{$\delta d$}',size=40,rotation=0)
    ax.xaxis.set_label_coords(0.97, -0.03)
    ax.yaxis.set_label_coords(-0.07, 0.86)
    ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=35,length=15, width=1.5)
    ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,labelsize=35,length=7, width=1)
   
    ax.text(0.78,0.88,r'$\boldsymbol{\mu^2 = %d~{\rm GeV}^2}$'%Q2,transform=ax.transAxes, size=20)
    # ax.text(0.45,0.5,r'$\mathrm{PRELIMINARY}$',transform=ax.transAxes, size=20)
 
    minorLocator = MultipleLocator(0.05)
    ax.xaxis.set_minor_locator(minorLocator)
    minorLocator = MultipleLocator(0.05)
    ax.yaxis.set_minor_locator(minorLocator)
    # ax.spines['left'].set_position(('outward', 10))  # Move y-axis outward
    # ax.spines['bottom'].set_position(('outward', 10))  # Move x-axis outward



# Adjust figure layout to ensure proper spacing
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.1, top=0.95)
    
    
    ##############################################
   
    ax=py.subplot(gs[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(H,L,loc='center',fontsize=23,frameon=0,handletextpad=0.2,ncol=1,bbox_to_anchor=(0.51,0.5),labelspacing=1.8,handlelength=1 )
    # H=[]

    # D=[]
    # #         gT     -dgT    +dgT    format  distance
    # #--our result
    # if mode==0:
    #     ax.scatter(gT1,np.zeros(len(gT1)),color='purple',s=10)
    #     ax.text(1.3,0+0.8-1,r'$\rm JAMDiFF+CLAS12$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT1), np.std(gT1)
    #     D.append([mean ,std   ,std   ,'JAMDiFF+CLAS12'     ,'bo',0.08])



    # #--JAMDiFF
    # if mode==0:
    #     ax.scatter(gT,0.9*np.ones(len(gT)),color='red',s=10)
    #     ax.text(1.3,0.97+0.8-1,r'$\rm JAMDiFF$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAMDiFF'     ,'ro',0.08])

    # #--JAM22-3D
    # #D.append([0.90 ,0.05  ,0.05  ,'JAM3D','bo',0.08])
    # #D.append([0.71 ,0.16  ,0.16  ,'JAM3D (no LQCD)','go',0.08])
    # du=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,1.8*np.ones(len(gT)),color='blue',s=8,alpha=0.5)
    #     ax.text(1.3,2*0.97+0.8-1,r'$\rm JAM3D (w/ LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (w/ LQCD)'     ,'go',0.08])
    
    # du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,2.7*np.ones(len(gT)),color='green',s=8,alpha=0.5)
    #     ax.text(1.3,3*0.97+0.8-1,r'$\rm JAM3D (no LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (no LQCD)'     ,'go',0.08])
    
    
    # D.append([0.69 ,0.21  ,0.21  ,"D'Alesio et al (2020)"   ,'ko',0.08])
    # D.append([0.57 ,0.21  ,0.21  ,'Benel et al (2019)'      ,'ko',0.08])
    # D.append([0.53 ,0.25  ,0.25  ,'Radici, Bacchetta (2018)','ks',0.08])
    # D.append([0.61 ,0.25  ,0.15  ,'Kang~et~al~(2015)'       ,'ko',0.08])
    # D.append([0.81 ,0.44  ,0.44  ,'Radici~et~al~(2015)'     ,'ko',0.08])
    # D.append([0.979,0.25  ,0.25  ,'Goldstein~et~al~(2014)'  ,'kD',0.08])
    # D.append([0.64 ,0.32  ,0.28  ,'Anselmino~et~al~(2013)'  ,'ko',0.08])
    
    # D.append([0.936,0.025 ,0.025 ,'Alexandrou~et~al~(2020)' ,'mx',0.08])
    # D.append([0.989,0.0335,0.0335,'Gupta~et~al~(2018)'      ,'m>',0.08])
    # D.append([0.972,0.041 ,0.041 ,'Hasan~et~al~(2018)'      ,'mo',0.08])
    
    # D.append([0.66 ,0.10  ,0.10  ,'Pitschmann~et~al~(2015)' ,'c^',0.08])
    
    # for i in range(len(D)):
    #     d=D[i]
    #     if mode==0: i = i+4
    #     h=ax.errorbar(d[0],0.97*i,xerr=[[d[1]],[d[2]]],fmt='%s'%d[4],markersize=4,capsize=0)
    #     ax.text(d[0]+d[2]+d[5],0.97*i+0.8-1,r'$\rm %s$'%d[3].replace(' ','~'),size=12)
    
    
    
    # #ax.axvline(x=0.87,color='k',ls=':',alpha=0.5)
    # #ax.axvline(x=0.98,color='k',ls='--',alpha=0.5)
    # #ax.axvline(x=0.76,color='k',ls='--',alpha=0.5)
    
    # #ax.text(0.275,0.95,r'$\rm This$',size=8)
    # #ax.text(0.275,0.2,r'$\rm work$',size=8)
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.495, 0.2),xycoords='data')
    # #ax.text(0.15,0.55,r'$\rm JAM20$',size=8)#color='r')
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.52, 0.2),xycoords='data')
    
    # ax.tick_params(axis='both',which='both',direction='in',top=True,labelsize=15)

    # ax.set_xlim(0.1,2.51)
    # ax.set_xticks([0.5,1.0,1.5,2.0])

    # ax.set_ylim(-1,14)
    # ax.set_yticks([])

    # ax.set_xlabel(r'\boldmath{$g_{\rm T}$}',size=20)
    # ax.xaxis.set_label_coords(0.95, -0.02)
    
    # minorLocator = MultipleLocator(0.1)
    # ax.xaxis.set_minor_locator(minorLocator)
    
    
    
    
    
    ###############################################
    py.tight_layout()
    py.subplots_adjust(left=0.07
                    , bottom=None
                    , right=0.99
                    , top=None
                    , wspace=0
                    , hspace=None)

    if trunc==False:
        filename='%s/gallery/gT-Q2=%3.5f-poster'%(wdir,Q2)
    else:
        filename='%s/gallery/gT-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2)
    if mode==1: filename+='-bands'
    filename+='.png'
    #filename+='.pdf'
    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    print('Saving figure to %s'%filename)


# EIC

def plot_tensorcharge_e(wdir,mode=1,Q2=4,trunc=False,xmin=0.006,xmax=0.99):

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=1,2
    fig = py.figure(figsize=(16,6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[6, 4])
    ##############################################
    ax=py.subplot(gs[0])

    H,L=[],[]
    
    #--plot JAM3D
    # if mode==0: 
        
    #     du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    #     dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    #     bb =ax.scatter(du,dd,color='green',s=8,alpha=0.7,zorder=1)
    #     H.append((bb))
   
    # if mode==1: 

    #     h=plot(ax,'%s/data/JAM3D/JAM23/noLQCD'%cwd,'g',center=False)
    #     H.append(h)

    # L.append(r'${\rm JAM3D (no LQCD)}$')
    
    
    #--plot JAMDIFF
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-it-par-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='red',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'${\boldsymbol{\rm JAMDIFF}}$')



    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./results-tpdf-par-ph-early-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='forestgreen')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='forestgreen',alpha=0.7,zorder=2)
        H.append(b)
    L.append(r'${\boldsymbol{\rm +early \ EIC(p+^3\mathrm{He})}}$')
 



    #--plot our result
    Q2 = 4

    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%(wdir,Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightblue')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='blue',alpha=0.7,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+full \ EIC(p+^3\mathrm{He})}}$')
    # L.append(r'$\mathrm{JAMDIFF+CLAS(EIC(p)}$')


    
    #--plot JAMDIFF+LQCD 
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-lqcd',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='orangered',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'$\boldsymbol{{\rm +LQCD}}$')
    
    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./results-tpdf-par-ph-early-lattice-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='green')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='cyan',alpha=0.6,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\rm +early \ EIC(p+^3\mathrm{He})+LQCD}$')


    
# Plot CLAS with lattice
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./results-tpdf-par-ph-lattice-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightgreen')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='lightgreen',alpha=0.7,zorder=2)
        H.append(b)
    L.append(r'$\boldsymbol{\rm +full \ EIC(p)+LQCD}$')
    

    
    
    # # Goldstein~et~al (4 GeV^2)
    # u = 0.860
    # du=0.248
    # d= -0.119
    # dd=0.060
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='kD',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Goldstein~et~al~(2014)$')
   
    # Radici,~Bacchetta~(2018) (4 GeV^2)
    # u = 0.39
    # du=0.10
    # d= -0.11
    # dd=0.26
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='ks',\
    #             markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'\rm Radici,~Bacchetta~(2018)')

    #Gupta~et~al (4 GeV^2)
    u =0.790
    du=0.027
    d= -0.198
    dd=0.010
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='m>',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Gupta~et~al~(2018)$')
 

    # Alexandrou~et~al (4 GeV^2)
    u =0.729
    du=0.022
    d= -0.208
    dd=0.008
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='mx',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Alexandrou~et~al~(2020)$')
    
    
    
    # # Pitschmann~et~al (4 GeV^2)
    # u =0.55
    # du=0.08
    # d= -0.11
    # dd=0.02
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='c^',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Pitschmann~et~al~(2015)$')
    
    # ax.set_xlim(0.25,0.75)
    # ax.set_xticks([.3,.5,.7])

    # ax.set_ylim(-0.3,0.2)
    # ax.set_yticks([-0.2,-0.1,0,0.1])


    # ax.set_xlabel(r'\boldmath{$\delta u$}',size=80)
    # ax.set_ylabel(r'\boldmath{$\delta d$}',size=80,rotation=0)
    # ax.xaxis.set_label_coords(0.98, -0.01)
    # ax.yaxis.set_label_coords(-0.02, 0.95)
    # ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=60,length=40)
    # ax.tick_params(axis='x', pad=10)
    # ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,length=20)
   
    # ax.text(0.85,0.1,r'$Q^2 = %d~{\rm GeV}^2$'%Q2,transform=ax.transAxes, size=70)
    # ax.text(0.1,0.09,r'{PRELIMINARY}',transform=ax.transAxes, size=70)
 
    # minorLocator = MultipleLocator(0.05)
    # ax.xaxis.set_minor_locator(minorLocator)
    # minorLocator = MultipleLocator(0.05)
    # ax.yaxis.set_minor_locator(minorLocator)
    
    # ax.legend(H,L,loc='upper left',fontsize=80,frameon=0,handletextpad=0.2,ncol=1,columnspacing=1.0)
    
    
    ax.set_xlim(0.4,0.88)
    ax.set_xticks([.4,.5,.6,.7,.8])

    ax.set_ylim(-0.35,0.25)
    ax.set_yticks([-0.3,-0.2,-0.1,0,0.1,0.2])
    ax.get_yticklabels()[-1].set_visible(False)

    ax.set_xlabel(r'\boldmath{$\delta u$}',size=40)
    ax.set_ylabel(r'\boldmath{$\delta d$}',size=40,rotation=0)
    ax.xaxis.set_label_coords(0.97, -0.03)
    ax.yaxis.set_label_coords(-0.07, 0.86)
    ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=35,length=15, width=1.5)
    ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,labelsize=35,length=7, width=1)
   
    ax.text(0.78,0.88,r'$\boldsymbol{\mu^2 = %d~{\rm GeV}^2}$'%Q2,transform=ax.transAxes, size=20)
    # ax.text(0.45,0.5,r'$\mathrm{PRELIMINARY}$',transform=ax.transAxes, size=20)
 
    minorLocator = MultipleLocator(0.05)
    ax.xaxis.set_minor_locator(minorLocator)
    minorLocator = MultipleLocator(0.05)
    ax.yaxis.set_minor_locator(minorLocator)
    # ax.spines['left'].set_position(('outward', 10))  # Move y-axis outward
    # ax.spines['bottom'].set_position(('outward', 10))  # Move x-axis outward



# Adjust figure layout to ensure proper spacing
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.1, top=0.95)
    
    
    ##############################################
   
    ax=py.subplot(gs[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(H,L,loc='center',fontsize=23,frameon=0,handletextpad=0.2,ncol=1,bbox_to_anchor=(0.46,0.5),labelspacing=1,handlelength=1 )
    # H=[]

    # D=[]
    # #         gT     -dgT    +dgT    format  distance
    # #--our result
    # if mode==0:
    #     ax.scatter(gT1,np.zeros(len(gT1)),color='purple',s=10)
    #     ax.text(1.3,0+0.8-1,r'$\rm JAMDiFF+CLAS12$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT1), np.std(gT1)
    #     D.append([mean ,std   ,std   ,'JAMDiFF+CLAS12'     ,'bo',0.08])



    # #--JAMDiFF
    # if mode==0:
    #     ax.scatter(gT,0.9*np.ones(len(gT)),color='red',s=10)
    #     ax.text(1.3,0.97+0.8-1,r'$\rm JAMDiFF$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAMDiFF'     ,'ro',0.08])

    # #--JAM22-3D
    # #D.append([0.90 ,0.05  ,0.05  ,'JAM3D','bo',0.08])
    # #D.append([0.71 ,0.16  ,0.16  ,'JAM3D (no LQCD)','go',0.08])
    # du=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,1.8*np.ones(len(gT)),color='blue',s=8,alpha=0.5)
    #     ax.text(1.3,2*0.97+0.8-1,r'$\rm JAM3D (w/ LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (w/ LQCD)'     ,'go',0.08])
    
    # du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,2.7*np.ones(len(gT)),color='green',s=8,alpha=0.5)
    #     ax.text(1.3,3*0.97+0.8-1,r'$\rm JAM3D (no LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (no LQCD)'     ,'go',0.08])
    
    
    # D.append([0.69 ,0.21  ,0.21  ,"D'Alesio et al (2020)"   ,'ko',0.08])
    # D.append([0.57 ,0.21  ,0.21  ,'Benel et al (2019)'      ,'ko',0.08])
    # D.append([0.53 ,0.25  ,0.25  ,'Radici, Bacchetta (2018)','ks',0.08])
    # D.append([0.61 ,0.25  ,0.15  ,'Kang~et~al~(2015)'       ,'ko',0.08])
    # D.append([0.81 ,0.44  ,0.44  ,'Radici~et~al~(2015)'     ,'ko',0.08])
    # D.append([0.979,0.25  ,0.25  ,'Goldstein~et~al~(2014)'  ,'kD',0.08])
    # D.append([0.64 ,0.32  ,0.28  ,'Anselmino~et~al~(2013)'  ,'ko',0.08])
    
    # D.append([0.936,0.025 ,0.025 ,'Alexandrou~et~al~(2020)' ,'mx',0.08])
    # D.append([0.989,0.0335,0.0335,'Gupta~et~al~(2018)'      ,'m>',0.08])
    # D.append([0.972,0.041 ,0.041 ,'Hasan~et~al~(2018)'      ,'mo',0.08])
    
    # D.append([0.66 ,0.10  ,0.10  ,'Pitschmann~et~al~(2015)' ,'c^',0.08])
    
    # for i in range(len(D)):
    #     d=D[i]
    #     if mode==0: i = i+4
    #     h=ax.errorbar(d[0],0.97*i,xerr=[[d[1]],[d[2]]],fmt='%s'%d[4],markersize=4,capsize=0)
    #     ax.text(d[0]+d[2]+d[5],0.97*i+0.8-1,r'$\rm %s$'%d[3].replace(' ','~'),size=12)
    
    
    
    # #ax.axvline(x=0.87,color='k',ls=':',alpha=0.5)
    # #ax.axvline(x=0.98,color='k',ls='--',alpha=0.5)
    # #ax.axvline(x=0.76,color='k',ls='--',alpha=0.5)
    
    # #ax.text(0.275,0.95,r'$\rm This$',size=8)
    # #ax.text(0.275,0.2,r'$\rm work$',size=8)
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.495, 0.2),xycoords='data')
    # #ax.text(0.15,0.55,r'$\rm JAM20$',size=8)#color='r')
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.52, 0.2),xycoords='data')
    
    # ax.tick_params(axis='both',which='both',direction='in',top=True,labelsize=15)

    # ax.set_xlim(0.1,2.51)
    # ax.set_xticks([0.5,1.0,1.5,2.0])

    # ax.set_ylim(-1,14)
    # ax.set_yticks([])

    # ax.set_xlabel(r'\boldmath{$g_{\rm T}$}',size=20)
    # ax.xaxis.set_label_coords(0.95, -0.02)
    
    # minorLocator = MultipleLocator(0.1)
    # ax.xaxis.set_minor_locator(minorLocator)
    
    
    
    
    
    ###############################################
    py.tight_layout()
    py.subplots_adjust(left=0.07
                    , bottom=None
                    , right=0.99
                    , top=None
                    , wspace=0
                    , hspace=None)

    if trunc==False:
        filename='%s/gallery/gT-Q2=%3.5f-poster'%(wdir,Q2)
    else:
        filename='%s/gallery/gT-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2)
    if mode==1: filename+='-bands'
    filename+='.png'
    #filename+='.pdf'
    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    print('Saving figure to %s'%filename)

def plot_tensorcharge_o(wdir,mode=1,Q2=4,trunc=False,xmin=0.006,xmax=0.99):

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()

    if 'tpdf' not in conf['steps'][istep]['active distributions']:
        if 'tpdf' not in conf['steps'][istep]['passive distributions']:
                print('tpdf is not an active or passive distribution')
                return 

    nrows,ncols=1,2
    fig = py.figure(figsize=(16,6))
    gs = gridspec.GridSpec(1, 2, width_ratios=[6, 4])
    ##############################################
    ax=py.subplot(gs[0])

    H,L=[],[]
    
    #--plot JAM3D
    # if mode==0: 
        
    #     du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    #     dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    #     bb =ax.scatter(du,dd,color='green',s=8,alpha=0.7,zorder=1)
    #     H.append((bb))
   
    # if mode==1: 

    #     h=plot(ax,'%s/data/JAM3D/JAM23/noLQCD'%cwd,'g',center=False)
    #     H.append(h)

    # L.append(r'${\rm JAM3D (no LQCD)}$')
    
    
    #--plot JAMDIFF
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-it-par-x',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='red',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'${\boldsymbol{\rm JAMDIFF}}$')

 



    #--plot our result
    Q2 = 4

    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%(wdir,Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT1   = du - dd

    if mode==0: 
        bb =ax.scatter(du,dd,color='red',s=10)
        H.append((bb))
    if mode==1: 
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5,color='lightblue')
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='blue',alpha=0.7,zorder=3)
        H.append(b)
    L.append(r'$\boldsymbol{\mathrm{+EIC(p)}}$')
    # L.append(r'$\mathrm{JAMDIFF+CLAS(EIC(p)}$')


    
    #--plot JAMDIFF+LQCD 
    data = load('%s/data/tpdf-moment-1-Q2=%3.5f.dat'%('./baseline-lqcd',Q2))
    du   = np.array(data['moments']['uv'])
    dd   = np.array(data['moments']['dv'])
    gT   = du - dd
    if mode==1:
        bb,=ax.plot(np.mean(du),np.mean(dd),'ro',markersize=1,zorder=5)
        b  = confidence_ellipse(du,dd,ax,n_std=1,lw=1,facecolor='orangered',alpha=0.7,zorder=0)
        H.append(b)
    L.append(r'$\boldsymbol{{\rm +LQCD}}$')
    
    
# Plot CLAS with lattice
   
    

    
    
    # # Goldstein~et~al (4 GeV^2)
    # u = 0.860
    # du=0.248
    # d= -0.119
    # dd=0.060
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='kD',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Goldstein~et~al~(2014)$')
   
    # Radici,~Bacchetta~(2018) (4 GeV^2)
    # u = 0.39
    # du=0.10
    # d= -0.11
    # dd=0.26
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='ks',\
    #             markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'\rm Radici,~Bacchetta~(2018)')

    #Gupta~et~al (4 GeV^2)
    u =0.790
    du=0.027
    d= -0.198
    dd=0.010
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='m>',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Gupta~et~al~(2018)$')
 

    # Alexandrou~et~al (4 GeV^2)
    u =0.729
    du=0.022
    d= -0.208
    dd=0.008
    h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='mx',\
                markersize=9,elinewidth=1)
    H.append(h)
    L.append(r'$\rm Alexandrou~et~al~(2020)$')
    
    
    
    # # Pitschmann~et~al (4 GeV^2)
    # u =0.55
    # du=0.08
    # d= -0.11
    # dd=0.02
    # h=ax.errorbar([u],[d],xerr=[du],yerr=[dd],fmt='c^',\
    #            markersize=4,elinewidth=1)
    # H.append(h)
    # L.append(r'$\rm Pitschmann~et~al~(2015)$')
    
    # ax.set_xlim(0.25,0.75)
    # ax.set_xticks([.3,.5,.7])

    # ax.set_ylim(-0.3,0.2)
    # ax.set_yticks([-0.2,-0.1,0,0.1])


    # ax.set_xlabel(r'\boldmath{$\delta u$}',size=80)
    # ax.set_ylabel(r'\boldmath{$\delta d$}',size=80,rotation=0)
    # ax.xaxis.set_label_coords(0.98, -0.01)
    # ax.yaxis.set_label_coords(-0.02, 0.95)
    # ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=60,length=40)
    # ax.tick_params(axis='x', pad=10)
    # ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,length=20)
   
    # ax.text(0.85,0.1,r'$Q^2 = %d~{\rm GeV}^2$'%Q2,transform=ax.transAxes, size=70)
    # ax.text(0.1,0.09,r'{PRELIMINARY}',transform=ax.transAxes, size=70)
 
    # minorLocator = MultipleLocator(0.05)
    # ax.xaxis.set_minor_locator(minorLocator)
    # minorLocator = MultipleLocator(0.05)
    # ax.yaxis.set_minor_locator(minorLocator)
    
    # ax.legend(H,L,loc='upper left',fontsize=80,frameon=0,handletextpad=0.2,ncol=1,columnspacing=1.0)
    
    
    ax.set_xlim(0.4,0.88)
    ax.set_xticks([.4,.5,.6,.7,.8])

    ax.set_ylim(-0.35,0.25)
    ax.set_yticks([-0.3,-0.2,-0.1,0,0.1,0.2])
    ax.get_yticklabels()[-1].set_visible(False)

    ax.set_xlabel(r'\boldmath{$\delta u$}',size=40)
    ax.set_ylabel(r'\boldmath{$\delta d$}',size=40,rotation=0)
    ax.xaxis.set_label_coords(0.97, -0.03)
    ax.yaxis.set_label_coords(-0.07, 0.86)
    ax.tick_params(axis='both',which='major',direction='in',top=True,right=True,labelsize=35,length=15, width=1.5)
    ax.tick_params(axis='both',which='minor',direction='in',top=True,right=True,labelsize=35,length=7, width=1)
   
    ax.text(0.78,0.88,r'$\boldsymbol{\mu^2 = %d~{\rm GeV}^2}$'%Q2,transform=ax.transAxes, size=20)
    # ax.text(0.45,0.5,r'$\mathrm{PRELIMINARY}$',transform=ax.transAxes, size=20)
 
    minorLocator = MultipleLocator(0.05)
    ax.xaxis.set_minor_locator(minorLocator)
    minorLocator = MultipleLocator(0.05)
    ax.yaxis.set_minor_locator(minorLocator)
    # ax.spines['left'].set_position(('outward', 10))  # Move y-axis outward
    # ax.spines['bottom'].set_position(('outward', 10))  # Move x-axis outward



# Adjust figure layout to ensure proper spacing
    fig.subplots_adjust(left=0.2, right=0.95, bottom=0.1, top=0.95)
    
    
    ##############################################
   
    ax=py.subplot(gs[1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.legend(H,L,loc='center',fontsize=23,frameon=0,handletextpad=0.2,ncol=1,bbox_to_anchor=(0.3,0.5),labelspacing=2,handlelength=1 )
    # H=[]

    # D=[]
    # #         gT     -dgT    +dgT    format  distance
    # #--our result
    # if mode==0:
    #     ax.scatter(gT1,np.zeros(len(gT1)),color='purple',s=10)
    #     ax.text(1.3,0+0.8-1,r'$\rm JAMDiFF+CLAS12$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT1), np.std(gT1)
    #     D.append([mean ,std   ,std   ,'JAMDiFF+CLAS12'     ,'bo',0.08])



    # #--JAMDiFF
    # if mode==0:
    #     ax.scatter(gT,0.9*np.ones(len(gT)),color='red',s=10)
    #     ax.text(1.3,0.97+0.8-1,r'$\rm JAMDiFF$',size=12)
    # if mode==1:
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAMDiFF'     ,'ro',0.08])

    # #--JAM22-3D
    # #D.append([0.90 ,0.05  ,0.05  ,'JAM3D','bo',0.08])
    # #D.append([0.71 ,0.16  ,0.16  ,'JAM3D (no LQCD)','go',0.08])
    # du=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/LQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,1.8*np.ones(len(gT)),color='blue',s=8,alpha=0.5)
    #     ax.text(1.3,2*0.97+0.8-1,r'$\rm JAM3D (w/ LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (w/ LQCD)'     ,'go',0.08])
    
    # du=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltau',4)
    # dd=get_data('%s/data/JAM3D/JAM23/noLQCD'%cwd,'deltad',4)
    # gT = du - dd
    # if mode==0: 
    #     bb =ax.scatter(gT,2.7*np.ones(len(gT)),color='green',s=8,alpha=0.5)
    #     ax.text(1.3,3*0.97+0.8-1,r'$\rm JAM3D (no LQCD)$',size=12)
    # if mode==1: 
    #     mean, std = np.mean(gT), np.std(gT)
    #     D.append([mean ,std   ,std   ,'JAM3D (no LQCD)'     ,'go',0.08])
    
    
    # D.append([0.69 ,0.21  ,0.21  ,"D'Alesio et al (2020)"   ,'ko',0.08])
    # D.append([0.57 ,0.21  ,0.21  ,'Benel et al (2019)'      ,'ko',0.08])
    # D.append([0.53 ,0.25  ,0.25  ,'Radici, Bacchetta (2018)','ks',0.08])
    # D.append([0.61 ,0.25  ,0.15  ,'Kang~et~al~(2015)'       ,'ko',0.08])
    # D.append([0.81 ,0.44  ,0.44  ,'Radici~et~al~(2015)'     ,'ko',0.08])
    # D.append([0.979,0.25  ,0.25  ,'Goldstein~et~al~(2014)'  ,'kD',0.08])
    # D.append([0.64 ,0.32  ,0.28  ,'Anselmino~et~al~(2013)'  ,'ko',0.08])
    
    # D.append([0.936,0.025 ,0.025 ,'Alexandrou~et~al~(2020)' ,'mx',0.08])
    # D.append([0.989,0.0335,0.0335,'Gupta~et~al~(2018)'      ,'m>',0.08])
    # D.append([0.972,0.041 ,0.041 ,'Hasan~et~al~(2018)'      ,'mo',0.08])
    
    # D.append([0.66 ,0.10  ,0.10  ,'Pitschmann~et~al~(2015)' ,'c^',0.08])
    
    # for i in range(len(D)):
    #     d=D[i]
    #     if mode==0: i = i+4
    #     h=ax.errorbar(d[0],0.97*i,xerr=[[d[1]],[d[2]]],fmt='%s'%d[4],markersize=4,capsize=0)
    #     ax.text(d[0]+d[2]+d[5],0.97*i+0.8-1,r'$\rm %s$'%d[3].replace(' ','~'),size=12)
    
    
    
    # #ax.axvline(x=0.87,color='k',ls=':',alpha=0.5)
    # #ax.axvline(x=0.98,color='k',ls='--',alpha=0.5)
    # #ax.axvline(x=0.76,color='k',ls='--',alpha=0.5)
    
    # #ax.text(0.275,0.95,r'$\rm This$',size=8)
    # #ax.text(0.275,0.2,r'$\rm work$',size=8)
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.495, 0.2),xycoords='data')
    # #ax.text(0.15,0.55,r'$\rm JAM20$',size=8)#color='r')
    # #ax.annotate(r"$\{$",fontsize=24,
    # #    xy=(0.52, 0.2),xycoords='data')
    
    # ax.tick_params(axis='both',which='both',direction='in',top=True,labelsize=15)

    # ax.set_xlim(0.1,2.51)
    # ax.set_xticks([0.5,1.0,1.5,2.0])

    # ax.set_ylim(-1,14)
    # ax.set_yticks([])

    # ax.set_xlabel(r'\boldmath{$g_{\rm T}$}',size=20)
    # ax.xaxis.set_label_coords(0.95, -0.02)
    
    # minorLocator = MultipleLocator(0.1)
    # ax.xaxis.set_minor_locator(minorLocator)
    
    
    
    
    
    ###############################################
    py.tight_layout()
    py.subplots_adjust(left=0.07
                    , bottom=None
                    , right=0.99
                    , top=None
                    , wspace=0
                    , hspace=None)

    if trunc==False:
        filename='%s/gallery/gT-Q2=%3.5f-poster'%(wdir,Q2)
    else:
        filename='%s/gallery/gT-xmin=%3.5f-xmax=%3.5f-Q2=%3.5f'%(wdir,xmin,xmax,Q2)
    if mode==1: filename+='-bands'
    filename+='.png'
    #filename+='.pdf'
    checkdir('%s/gallery'%wdir)
    py.savefig(filename)
    print('Saving figure to %s'%filename)




