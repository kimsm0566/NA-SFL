"""Standard plots with explicit adaptive topology and full-local events."""
from common import read,save


def plot(output,rows,jobs,method,status):
    from utils import na_sfl_standard_plots as plots
    accuracy=plots._accuracy_plot
    timeline=plots._timeline
    snapshot=plots._snapshot_plot
    def accuracy_plot(plt,rows,label,time_axis,scope):
        fig=accuracy(plt,rows,label,time_axis,scope)
        if time_axis:fig.axes[0].set_xlabel('Cumulative virtual training + aggregation time (s)')
        return fig
    def local_timeline(plt,representative,own,profile,slow,label,scope):
        if own or representative is None:return timeline(plt,representative,own,profile,slow,label,scope)
        records=read(output/'rounds'/f"{representative['round']:03d}"/'jobs.json')
        assert records and all(x['full_local'] for x in records)
        fig,ax=plt.subplots(figsize=(10,5))
        for cid in sorted({x['client_id'] for x in records}):
            own=[x for x in records if x['client_id']==cid]
            start=min(x['client_compute_start_s'] for x in own)
            end=max(x['client_complete_s'] for x in own)
            ax.broken_barh([(start,end-start)],(cid-.35,.7),facecolors='tab:blue')
        ax.set(xlabel='Virtual time within round (s)',ylabel='Client',
               title=label+'\nFull-local training selected: no SD arrivals or server service')
        fig.tight_layout();return fig
    def empty_snapshot(plt,snap,profile,slow,label,scope):
        if jobs:return snapshot(plt,snap,profile,slow,label,scope)
        fig,ax=plt.subplots(figsize=(10,4));ax.axis('off')
        ax.text(.5,.5,'All clients selected full-local training.\nSD transmissions = 0; server SD service = 0; waiting queue = 0.',
                ha='center',va='center',transform=ax.transAxes)
        ax.set_title(label+' | Maximum SD waiting queue');fig.tight_layout();return fig
    plots._accuracy_plot=accuracy_plot;plots._timeline=local_timeline;plots._snapshot_plot=empty_snapshot
    try:
        manifest=plots.render_standard_four(output,
            [dict(x,training_wall_s_debug_only=x['virtual_training_s']+x['virtual_aggregation_s']) for x in rows],
            jobs,method_label=method+' | '+status)
        manifest.update(time_basis='virtual training + aggregation/model exchange; evaluation/report excluded',
            run_status=status,physical_network_reproduced=False,
            queue_scope='merge barrier feature wait' if method.startswith('MergeSFL') else 'adaptive private shares; full-local clients have no SD jobs',
            virtual_resource_allocation='one shared20TFLOPS top' if method.startswith('MergeSFL') else 'per-round optimized shares, total<=20TFLOPS',
            all_full_local=not bool(jobs))
        save(output/'standard_plots/four_plot_manifest.json',manifest)
    finally:
        plots._accuracy_plot=accuracy;plots._timeline=timeline;plots._snapshot_plot=snapshot
