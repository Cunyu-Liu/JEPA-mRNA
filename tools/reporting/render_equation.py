import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

fig=plt.figure(figsize=(7,.63))
formula=r'$L(w)=\frac{1}{2|P|}\sum_{p\in P}\log(1+e^{-s_p})+\frac{1}{2|N|}\sum_{n\in N}\log(1+e^{s_n})+\frac{0.001}{2}\,\|w\|_2^2$'
fig.text(.5,.49,formula,ha='center',va='center',fontsize=14,color='#173D4B')
fig.savefig(sys.argv[1],dpi=230,bbox_inches='tight',pad_inches=.06)
plt.close(fig)
