import os,sys
#--set lhapdf data path
version = int(sys.version[0])
os.environ["LHAPDF_DATA_PATH"] = '/work/JAM/ccocuzza/lhapdf/python%s/sets'%version
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
import kmeanconf as kc
import time

#--from corelib
from analysis.corelib import core, inspect, predict, classifier, optpriors, jar, mlsamples, summary

#--from qpdlib
from analysis.qpdlib import diff, tpdf, tensorcharge, moments

#--from obslib
from analysis.obslib import sia, pythia_sia, sidis, star

#--from parlib
from analysis.parlib  import params

#--primary working directory
wdir=sys.argv[1]
reaction = 'dihadron_sidis'
plot_EIC_4D(wdir)