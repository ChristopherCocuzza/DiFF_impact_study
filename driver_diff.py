#!/usr/bin/env python
import os,sys
#--set lhapdf data path
version = int(sys.version[0])
os.environ["LHAPDF_DATA_PATH"] = '/work/JAM/ccocuzza/lhapdf/python%s/sets'%version
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import kmeanconf as kc
import time
import argparse

#--from corelib
from analysis.corelib import core, inspect, predict, classifier, optpriors, jar, mlsamples, summary

#--from qpdlib
from analysis.qpdlib import diff, tpdf, tpdf_poster, tensorcharge, tensorcharge_poster, moments, ratio_log

#--from obslib
from analysis.obslib import sia, pythia_sia, sidis, star

#--from parlib
from analysis.parlib  import params

#--primary working directory



parser = argparse.ArgumentParser()
parser.add_argument("wdir", help="working directory") 
parser.add_argument("-x", action="store_true", help="Insert if no low-x constraint.")
args = parser.parse_args()

wdir = args.wdir

######################
##--Initial Processing
######################

inspect.get_msr_inspected(wdir,limit=100000)
predict.get_predictions(wdir,force=False)
classifier.gen_labels(wdir,kc)
jar.gen_jar_file(wdir,kc)
summary.print_summary(wdir)


# # # ##################################################
# # # #--Plot observables
# # # ##################################################

# sia.plot_obs(wdir,mode=1)
# pythia_sia.plot_obs(wdir,mode=1)
# sidis.plot_obs(wdir,mode=1)
# star.plot_obs(wdir,mode=1)


# # # ##################################################
# # # #--Plot QCFs
# # # ##################################################

# tpdf.gen_xf(wdir,Q2=4)
# tpdf.plot_xf(wdir,Q2=4,mode=0)
# tpdf.plot_xf(wdir,Q2=4,mode=1)
# tpdf_poster.plot_xf(wdir,Q2=4,mode=1,xbool = args.x)
# tpdf_2.plot_xf(wdir,Q2=4,mode=0)
# tpdf_2.plot_xf(wdir,Q2=4,mode=1)
# tpdf.plot_f(wdir,Q2=4,mode=1)
# ratio_log.plot_ratio(wdir,'./results-tpdf-par-ph-early-x')
# ratio_log.plot_ratio(wdir,'./resultsc-tpdf-n')

# tpdf.gen_moments(wdir,Q2=4)
# tpdf.gen_moments_trunc(wdir,Q2=4,xmax=0.1)
# tensorcharge.plot_tensorcharge(wdir,mode=1)
# tensorcharge.plot_tensorcharge(wdir,mode=1,trunc=True,xmax=0.1)

# tensorcharge_poster.plot_tensorcharge_c(wdir,mode=1)
# tensorcharge_poster.plot_tensorcharge_e(wdir,mode=1)
# tensorcharge_poster.plot_tensorcharge_s(wdir,mode=1)
# tensorcharge_poster.plot_tensorcharge_ce(wdir,mode=1)

# tensorcharge_poster.plot_tensorcharge(wdir,mode=0)
# tensorcharge.plot_tensorcharge(wdir,mode=0)
# moments.plot_moments(wdir)

# diff.gen_D (wdir,Q2=100)
diff.plot_D(wdir,Q2=4,mode=0)
diff.plot_D(wdir,Q2=100,mode=1)

# diff.gen_H (wdir,Q2=4)
# diff.plot_H(wdir,Q2=4,mode=0)
# diff.plot_H(wdir,Q2=4,mode=1)

###################################################
##--Plot parameters
###################################################

# params.plot_norms (wdir,'dihadron')
params.plot_params(wdir,'diffpippim',hist=False)
params.plot_params(wdir,'diffpippim',hist=True)
# params.plot_params(wdir,'tdiffpippim',hist=False)
# params.plot_params(wdir,'tdiffpippim',hist=True)
# params.plot_params(wdir,'tpdf',hist=False)
# params.plot_params(wdir,'tpdf',hist=True)




