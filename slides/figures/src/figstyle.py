import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = ['WenQuanYi Zen Hei Mono', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['mathtext.fontset'] = 'dejavusans'
BLUE,ORANGE,GREEN,RED,GRAY,INK,LIGHT='#257de0','#f47230','#2e9d5b','#d6403a','#9c9c9c','#191919','#eef2f7'
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..') + os.sep
