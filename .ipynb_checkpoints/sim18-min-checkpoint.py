import os,sys
#--matplotlib
import matplotlib
matplotlib.use('Agg')
import pylab  as py
import pandas as pd
import numpy as np
from scipy.integrate import quad

import numpy
import pandas
import argparse


#--from analysis
from analysis.corelib import core
from analysis.corelib import predict

#--from tools
from tools           import config
from tools.tools     import load,save,checkdir,lprint
from tools.config    import conf,load_config
from tools.inputmod  import INPUTMOD
from tools.randomstr import id_generator
from tools.config    import load_config,conf

#--from fitlib
from fitlib.resman import RESMAN
from fitlib.parman import PARMAN

#--from qcdlib
from qcdlib.aux import AUX
from qcdlib.alphaS import ALPHAS
from qcdlib.eweak import EWEAK

def simulate(wdir,edit,tar='p',force=False):

    if not edit:
    #--generate initial data file
        gen_xlsx(wdir,tar)
    
        #--modify conf with new data file
        conf = gen_conf(wdir,tar)
    
        #--get predictions on new data file if not already done
        print('Generating predictions...')
        name = 'simulate-%s-18'%(tar)
        predict.get_predictions(wdir,force=force,mod_conf=conf,name=name)

    #--update tables
    update_tabs(wdir,tar,edit)



#--generate pseudo-data
def gen_xlsx(wdir,tar):

    checkdir('%s/sim'%wdir)

    #-- the kinem. var.
    # data={_:[] for _ in ['col','target','X','Xdo','Xup','Q2','Q2do','Q2up','obs','value','stat_u','syst_u','norm_c','RS','El','Eh','lum']}
    data={_:[] for _ in ['process','hadrons','col','M','tar','x','Q2','S','z','y','obs','N_stat','value']}

    #--get specific points from data file at fitpack/database/pvdis/expdata/1000.xlsx
    fdir = os.environ['FITPACK']
    # grid = pd.read_excel(fdir + '/database/EIC/expdata/%s.xlsx'%idx)
    grid = pd.read_excel('/w/jam-sciwork24/yorgosaw/DiFF_impact_study/18x275.xlsx')
    grid = grid.to_dict(orient='list')
    data['x']    = grid['X']
    data['Q2']   = grid['Q2']
    data['S'] = 18*275*4
    data['y']   = grid['mean_Y_18x275']
    data['N_stat'] = grid['N_stat_err_18x275']
    data['z']   = grid['Z']
    data['M']   = grid['Mh']
    # data['Xup']  = grid['Xup']
    # data['Xdo']  = grid['Xdo']
    # data['Q2up'] = grid['Q2up']
    # data['Q2do'] = grid['Q2do']
    # data['RS']   = grid['RS']
    # data['El']   = grid['El']
    # data['Eh']   = grid['Eh']

    obs = 'A_UT'

    for i in range(len(data['x'])):
        data['col']   .append('EIC')
        data['tar'].append(tar)
        data['obs']   .append(obs)
        data['value'] .append(0.0)
        data['process'].append('SIDIS')
        data['hadrons'].append('pi+,pi-')
        # data['stat_u'].append(1/data['N_stat'][i])
#         data['syst_c'].append(0.022)
#         data['norm_c'].append(0.03)
    df=pd.DataFrame(data)
    filename = '%s/sim/simulate-%s-18.xlsx'%(wdir,tar)
    df.to_excel(filename, index=False)
    print('Generating xlsx file and saving to %s'%filename)

def gen_conf(wdir,tar):

    print('Modifying config with new experimental data file...')

    load_config('%s/input.py'%wdir)
    istep=core.get_istep()
    exp = 'dihadron_sidis'
    conf['steps'][istep]['datasets'] = {}
    conf['steps'][istep]['datasets'][exp]=[]
    conf['datasets'][exp]['filters']=[]

    #--placeholder index
    idx = 90000
    conf['datasets'][exp]['xlsx'][idx]='./%s/sim/simulate-%s-18.xlsx'%(wdir,tar)
    conf['steps'][istep]['datasets'][exp].append(idx)

    return conf

def update_tabs(wdir,tar,edit):
    print(edit)
    if not edit:
        istep=core.get_istep()
    # data=load('%s/data/predictions-%d-pvdis-%s-%s.dat'%(wdir,istep,kind,tar))
        data=load('%s/data/predictions-%d-simulate-%s-18.dat'%(wdir,istep,tar))
        idx = 90000
    else:
        load_config('%s/input.py'%wdir)
        istep=core.get_istep()
        data=load('%s/data/predictions-%d.dat'%(wdir,istep))
    blist=[]
    blist.append('thy')
    blist.append('shift')
    blist.append('residuals')
    blist.append('prediction')
    blist.append('N')
    blist.append('Shift')
    blist.append('alpha')
    blist.append('residuals-rep')
    blist.append('r-residuals')
    blist.append('L')
    blist.append('H')

    idxs = [2113,2114,2115]
    exp = 'dihadron_sidis'
    if edit:
        bad= []
        try:
            data=load('%s/data/predictions-filt-%d.dat'%(wdir,istep))
        except:
            data=load('%s/data/predictions-%d.dat'%(wdir,istep))
        for idx in idxs:
            tab=data['reactions'][exp][idx]
            #--delete unnecessary data
            # for k in blist: 
            #     try:    del tab[k]
            #     except: continue
        
            #--save mean value
            
            for j in range(len(tab['prediction-rep'])):
                for i in range(len(tab['prediction-rep'][j])):
                    if abs(tab['prediction-rep'][j][i])>0.6:
                        bad.append(j)
                        break
        for idx in idxs:
            tab=data['reactions'][exp][idx]
            for i in reversed(np.sort(bad)):
                del tab['prediction-rep'][i]
            new = tab['prediction-rep']
            data['reactions'][exp][idx]['prediction-rep'] = new
            data['bad'] = bad
            tab['value'] = np.mean(new,axis=0)
            tab['stdev'] = np.std(new,axis=0)
            save(data,'%s/data/predictions-filt-%d.dat'%(wdir,istep))               
            # Mp = 0.938
            # tab['W2'] = Mp**2+tab['Q2']*(1-tab['x'])*(1-tab['z'])/tab['x']
    
    if not edit:
        tab=data['reactions'][exp][idx]
        #--delete unnecessary data
        for k in blist: 
            try:    del tab[k]
            except: continue
    
        #--save mean value
        new = tab['prediction-rep']
        # data['reactions'][exp][idx]['prediction-rep'] = new
        tab['value'] = np.mean(new,axis=0)
        # Mp = 0.938
        # tab['W2'] = Mp**2+tab['Q2']*(1-tab['x'])*(1-tab['z'])/tab['x']
    #     for i in range(len(new)):
    #         tab['value-rep%int'%(i+1)] = new[i]
    #     print([i for i in tab['value']-tab['thy'] if abs(i)>0.001])
        tab['stdev'] = np.std(new,axis=0)
    #     tab['ratio'] = tab['stdev']/tab['stat_u']
        del tab['prediction-rep']
        del tab['shift-rep']
        del tab['rres-rep']
        tab['syst_u'] = abs(0.022*tab['value'])
        for i in range(len(tab['syst_u'])):
            if tab['syst_u'][i]<0.01:
                tab['syst_u'][i]=0.01
        tab['norm_c'] = 0.03*tab['value']
        tab['stat_u'] = 1/(tab['N_stat'])
        # npts = len(tab['x'])
        # for i in tab:
        #     if i!='M' and i!='Q2' and i!= 'z':
        #         tab[i] = np.array([tab[i][j] for j in range(npts) if tab['Q2'][j]==np.sort(np.unique(tab['Q2']))[3] and tab['M'][j]==np.sort(np.unique(tab['M']))[3] and tab['z'][j]==np.sort(np.unique(tab['z']))[1]])
        # tab1={}
        # for i in ['M','z','Q2']:
        #     tab1[i] = np.array([tab[i][j] for j in range((npts)) if tab['Q2'][j]==np.sort(np.unique(tab['Q2']))[3] and tab['M'][j]==np.sort(np.unique(tab['M']))[3] and tab['z'][j]==np.sort(np.unique(tab['z']))[1]])
        # for i in ['M','z','Q2']:
        #     tab[i]=tab1[i]
        df=pd.DataFrame(tab)
        filename = '%s/sim/simulate-%s-18.xlsx'%(wdir,tar)
        df.to_excel(filename, index=False)
        print('Updating xlsx file and saving to %s'%filename)


print(__name__)

if __name__=="__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument('-w', '--wdir', type=str)
    ap.add_argument('-t', '--tar',  type=str, default='p')
    ap.add_argument('-e', '--edit',  type=bool, default=False)
    
    args = ap.parse_args()

    wdir = args.wdir
    tar  = args.tar
    edit = args.edit
    
    simulate(wdir,edit,tar)

 


