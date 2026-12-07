import matplotlib as mpl
from matplotlib import font_manager as fm
import glob
for f in glob.glob('/usr/share/fonts/opentype/inter/*.otf'): fm.fontManager.addfont(f)
PLUM='#5B1538'; INK='#3A2230'; MUTED='#8A6F76'; ORANGE='#E8622C'; PINK='#E9A1A6'; DARK='#3E1028'; GRID='#E9D9CF'; RED='#FF0000'
CLS={'DERMASON':'#5B1538','SIRA':'#E8622C','SEKER':'#F3B562','HOROZ':'#2F7F7A','CALI':'#D98C9C','BARBUNYA':'#A8324A','BOMBAY':'#7E6BB0'}
METH={'H10':ORANGE,'NW':'#D07A8C','kNN':'#E3B1B5','1NN':'#EBC9C7','SVM':'#4A1530'}
mpl.rcParams.update({'font.family':'Inter','font.size':19,'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
 'axes.edgecolor':MUTED,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'path','figure.facecolor':'none','axes.facecolor':'none',
 'savefig.transparent':True,'axes.titleweight':'bold','axes.titlesize':21,'axes.titlecolor':PLUM})
import os
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))  # label-propagation-local/
T=os.path.join(ROOT,"results","tables")+"/"
OUT=os.path.join(os.path.dirname(__file__),"..","deck","charts")+"/"
