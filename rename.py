import os,sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
wdir=sys.argv[1]+'/msr'

for i in os.listdir(wdir):
    old_path = os.path.join(wdir, i)
    name, ext = os.path.splitext(i)
    new_name = name[:-1] + "X" + ext
    new_path = os.path.join(wdir, new_name)
    os.rename(old_path, new_path)

