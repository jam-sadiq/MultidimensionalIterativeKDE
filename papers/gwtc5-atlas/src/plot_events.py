import sys
from matplotlib import use
use('agg')
from matplotlib import pyplot as pl
from matplotlib.lines import Line2D
import h5py, numpy
import corner
from utils_plot import Neff


iter_file = sys.argv[1]
iters = h5py.File(iter_file)

start = int(sys.argv[2])
end = int(sys.argv[3])

#x1name = sys.argv[3]  # either 'm1' for m1m2 or 'mtot' for mtotq or 'mc' for mchirpq
samples_tag = sys.argv[4]

# get sample IDs for each event separately
sampnames = ['_'.join(k.split('_')[:-1]) for k in iters.keys() if 'sampleid' in k]  # GW190521 special event is not 'GWTC'
gwnames = ['_'.join(k.split('-')[3].split('_')[0:2]) if 'GWTC' in k else 'GW190521' for k in sampnames]

peval = {}
popval = {}
for sn, gw in zip(sampnames, gwnames):
    peval[sn] = {}
    popval[sn] = {}
    popval[sn]['ids'] = iters[sn+'_sampleid'][...][start:end]
    # Neff calculation
    weights = numpy.unique_counts(popval[sn]['ids']).counts
    if Neff(weights) < 200:
        print(f'{gw} Neff: {Neff(weights)}')

# get param values
paramnames = ['m1src', 'm2src', 'chieff', 'spin_1x', 'spin_1y', 'spin_1z']#, 'final_msrc', 'final_spin']
for n in paramnames:
    parfile = h5py.File(f'../pe_samples/{samples_tag}_{n}.h5')

    for sn in sampnames:
        # Just get all the PE samples
        peval[sn][n] = parfile['randdata/'+sn][...]
        # Get the PE samples as indexed by the reweighted iterations
        popval[sn][n] = parfile['randdata/'+sn][...][popval[sn]['ids']]

# m1-m2
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m1src']), numpy.median(peval[sn]['m2src']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.median(popval[sn]['m2src']), '+b', ms=4)
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6), 
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['Median (PE prior)', 'Median (Population)'])
pl.xlabel(r'$m_1$')
pl.ylabel(r'$m_2$')
pl.loglog()
pl.savefig('m1_m2_log_medians.png')
pl.close()

# m1 std(m1) comparison
for sn in sampnames:
    pemed1, popmed1 = numpy.median(peval[sn]['m1src']), numpy.median(popval[sn]['m1src'])
    pl.plot(pemed1, numpy.std(peval[sn]['m1src']) / pemed1, '+c', ms=4, zorder=-1)
    pl.plot(popmed1, numpy.std(popval[sn]['m1src']) / popmed1, '+b', ms=4)
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['PE prior', 'Population'])
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(m_1) / \tilde{m}_1$')
pl.loglog()
pl.savefig('m1_m1std_log.png')
pl.close()

# m1 std(m1) factor
for sn in sampnames:
    #pl.plot(numpy.median(peval[sn]['m1src']), numpy.std(peval[sn]['m1src']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.std(popval[sn]['m1src']) / numpy.std(peval[sn]['m1src']), '+b', ms=4)
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(m_1)_{\rm pop} / \sigma(m_1)_{\rm PE}$')
pl.semilogx()
pl.savefig('m1_m1std_factor.png')
pl.close()

# mtotal-q
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m1src'] + peval[sn]['m2src']), 
            numpy.median(peval[sn]['m2src'] / peval[sn]['m1src']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src'] + popval[sn]['m2src']),
            numpy.median(popval[sn]['m2src'] / popval[sn]['m1src']), '+b', ms=4)
pl.xlabel(r'$M$')
pl.ylabel(r'$q$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['Median (PE prior)', 'Median (Population)'])
pl.loglog()
pl.savefig('mtot_q_log_medians.png')
pl.close()

# m1-chieff
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m1src']), numpy.median(peval[sn]['chieff']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.median(popval[sn]['chieff']), '+b', ms=4)
pl.semilogx()
pl.ylim(-0.65, 0.65)
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\chi_{\rm eff}$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['Median (PE prior)', 'Median (Population)'])
pl.savefig('m1log_chieff_medians.png')
pl.close()

# m1 std(chieff) comparison
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m1src']), numpy.std(peval[sn]['chieff']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.std(popval[sn]['chieff']), '+b', ms=4)
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(\chi_{\rm eff})$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['PE prior', 'Population'])
pl.loglog()
pl.savefig('m1_chieffstd_log.png')
pl.close()

# m1 std(mchieff) factor
for sn in sampnames:
    #pl.plot(numpy.median(peval[sn]['m1src']), numpy.std(peval[sn]['m1src']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.std(popval[sn]['chieff']) / numpy.std(peval[sn]['chieff']), '+b', ms=4)
    if numpy.std(popval[sn]['chieff']) / numpy.std(peval[sn]['chieff']) > 1.05: print('increase spin std', sn, numpy.median(popval[sn]['m1src']))
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(\chi_{\rm eff})_{\rm pop} / \sigma(\chi_{\rm eff})_{\rm PE}$')
pl.semilogx()
pl.savefig('m1_chieffstd_factor.png')
pl.close()

# m1 std(m2) comparison
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m1src']), numpy.std(peval[sn]['m2src']) / numpy.median(peval[sn]['m2src']),
            '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.std(popval[sn]['m2src']) / numpy.median(popval[sn]['m2src']),
            '+b', ms=4)
    if numpy.std(popval[sn]['m2src']) / numpy.median(popval[sn]['m2src']) > 0.4: print('excess m2 std', sn)
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(m_2) / \tilde{m}_2$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['PE prior', 'Population'])
pl.loglog()
pl.savefig('m1_m2std_log.png')
pl.close()

# m1 std(m1) factor
for sn in sampnames:
    #pl.plot(numpy.median(peval[sn]['m1src']), numpy.std(peval[sn]['m1src']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.std(popval[sn]['m2src']) / numpy.std(peval[sn]['m2src']), '+b', ms=4)
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\sigma(m_2)_{\rm pop} / \sigma(m_2)_{\rm PE}$')
pl.semilogx()
pl.savefig('m1_m2std_factor.png')
pl.close()

# m2-chieff
for sn in sampnames:
    pl.plot(numpy.median(peval[sn]['m2src']), numpy.median(peval[sn]['chieff']), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m2src']), numpy.median(popval[sn]['chieff']), '+b', ms=4)
pl.semilogx()
pl.ylim(-0.65, 0.65)
pl.xlabel(r'$m_2$')
pl.ylabel(r'$\chi_{\rm eff}$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['Median(PE prior)', 'Median(Population)'])
pl.savefig('m2log_chieff_medians.png')
pl.close()

for sn in sampnames:
    s1_pe = (peval[sn]['spin_1x'] ** 2 + peval[sn]['spin_1y'] ** 2 + peval[sn]['spin_1z'] ** 2) ** 0.5
    s1_pop = (popval[sn]['spin_1x'] ** 2 + popval[sn]['spin_1y'] ** 2 + popval[sn]['spin_1z'] ** 2) ** 0.5
    pl.plot(numpy.median(peval[sn]['m1src']), numpy.median(s1_pe), '+c', ms=4, zorder=-1)
    pl.plot(numpy.median(popval[sn]['m1src']), numpy.median(s1_pop), '+b', ms=4)
pl.semilogx()
pl.xlabel(r'$m_1$')
pl.ylabel(r'$\chi_1$')
pl.legend([Line2D([0], [0], linestyle='', marker='+', color='c', markerfacecolor='c', ms=6),
           Line2D([0], [0], linestyle='', marker='+', color='b', markerfacecolor='c', ms=6)],
          ['Median (PE prior)', 'Median(Population)'])
pl.savefig('m1log_spin1_medians.png')
pl.close()

#exit()

for sn, gw in zip(sampnames, gwnames):
    #print(gw)  # check these are what we expect
    if not ('190521' in gw or '241116' in gw or '191127' in gw
            or '151226' in gw or '170818' in gw or 
            '190602' in gw) :
        continue
    m1, m2, cf = peval[sn]['m1src'], peval[sn]['m2src'], peval[sn]['chieff']

    fig = corner.corner(
        numpy.transpose([m1, m2, cf]),
        color='C0',
        bins=30,
        #smooth1d=1.,
        smooth=1.5,
        hist_kwargs={'density': True},
        plot_density=False,
        plot_contours=True,
        fill_contours=False,
        plot_datapoints=False,
        labels=[r'$m_1$', r'$m_2$', r'$\chi_{\rm eff}$'],
        levels=[0.15, 0.35, 0.65, 0.85]
    )
    
    rwcf = popval[sn]['chieff']  #; print(numpy.median(rwcf), numpy.std(rwcf))
    m1pop, m2pop, cfpop = popval[sn]['m1src'], popval[sn]['m2src'], popval[sn]['chieff']
    corner.corner(
        numpy.transpose([m1pop, m2pop, cfpop]),
        color='C3',
        bins=25,
        #smooth1d=1.,
        smooth=1.5,
        hist_kwargs={'density': True},
        plot_density=True,
        plot_contours=True,
        fill_contours=False,
        plot_datapoints=False,
        #labels=[r'$m_1$', r'$m_2$', r'$\chi_{\rm eff}$'],
        levels=[0.15, 0.35, 0.65, 0.85],
        fig=fig
    )

    legend_handles = [
        Line2D([0], [0], color="C0", lw=2, label="PE"),
        Line2D([0], [0], color="C3", lw=2, label="KDE Population"),
    ]

    # axes is a 2x2 array flattened row-major
    axes = numpy.array(fig.axes).reshape((3, 3))
    # Upper-right panel is empty
    empty_ax = axes[0, 1]
    empty_ax.legend(
        title=gw,
        title_fontsize=12,
        handles=legend_handles,
        alignment="left",
        loc="center",
        frameon=False,
        fontsize=12
    )

    # Hide ticks/frame in empty panel
    empty_ax.set_xticks([])
    empty_ax.set_yticks([])
    empty_ax.set_frame_on(False)

    pl.tight_layout()
    pl.savefig(f'3dcorner_{gw}.png')
    pl.close()

exit()
