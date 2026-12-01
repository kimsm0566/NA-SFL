"""Read-only comparison of completed CAP10 and adaptive GPU1 baselines."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main():
    root = Path('/workspace/HSFL/src')
    out = root / 'results/20261122_cap10_gpu1_comparison'
    out.mkdir(parents=True, exist_ok=False)
    cap = root / 'results/20261121_budget_straggler_mitigation/main/seed42/CAP10'
    gpu = root / 'results/20261121_paper_adaptive_baselines_gpu1/main'
    inputs = [cap/'training_accuracy.csv', cap/'sd_transmission_per_round.csv']
    a = pd.read_csv(inputs[0]); t = pd.read_csv(inputs[1])
    assert a['round'].tolist() == t['round'].tolist() == list(range(1, 101))
    frames = {'Cap 10%': pd.DataFrame({
        'round': a['round'], 'accuracy': a.server_test_accuracy,
        'virtual_s': a.cumulative_training_fedavg_s,
        'visits': a.original_samples, 'server_samples': a.server_samples,
        'sd_bytes': t.sd_upload_bytes, 'gradient_bytes': t.gradient_download_bytes,
        'label_bytes': t.selected_samples*8,
        'model_bytes': t.model_upload_bytes+t.model_broadcast_bytes,
    })}
    for method in ['HSFL', 'MergeSFL']:
        p = gpu/method/'rounds.json'; inputs.append(p)
        rows = json.loads(p.read_text())
        assert [r['round'] for r in rows] == list(range(1, 201))
        # Both split implementations transmit a same-shaped activation/gradient.
        # Payload adds one int64 label per sample; full-local sends neither.
        assert all(r['sd_payload_bytes']-r['gradient_bytes'] ==
                   (r['actual_samples']*8 if r['sd_payload_bytes'] else 0) for r in rows)
        frames[method] = pd.DataFrame([dict(
            round=r['round'], accuracy=r['test_accuracy'],
            virtual_s=r['virtual_training_fedavg_cumulative_s'],
            visits=r['actual_samples'],
            server_samples=r['actual_samples'] if r['sd_payload_bytes'] else 0,
            sd_bytes=r['gradient_bytes'], gradient_bytes=r['gradient_bytes'],
            label_bytes=r['sd_payload_bytes']-r['gradient_bytes'],
            model_bytes=r['model_upload_bytes']+r['model_broadcast_bytes']) for r in rows])
    summaries, tta = [], []
    for name, df in frames.items():
        assert df.virtual_s.is_monotonic_increasing
        df.to_csv(out/(name.replace(' ', '_').replace('%', 'pct')+'_rounds.csv'), index=False)
        for scope, d in [('first100', df.iloc[:100]), ('full', df)]:
            summaries.append(dict(method=name, scope=scope, rounds=len(d),
                final=float(d.accuracy.iloc[-1]), best=float(d.accuracy.max()),
                last10=float(d.accuracy.tail(10).mean()),
                virtual_s=float(d.virtual_s.iloc[-1]), visits=int(d.visits.sum()),
                server_samples=int(d.server_samples.sum()),
                sd_GB=float(d.sd_bytes.sum()/1e9),
                model_GB=float(d.model_bytes.sum()/1e9),
                total_GB=float(d[['sd_bytes','gradient_bytes','label_bytes','model_bytes']].sum().sum()/1e9)))
        for target in [50, 60, 65, 70]:
            for stable in [1, 3]:
                hits = [i for i in range(len(df)-stable+1)
                        if (df.accuracy.iloc[i:i+stable] >= target).all()]
                i = hits[0] if hits else None
                tta.append(dict(method=name, target=target, consecutive=stable,
                    round=int(df.iloc[i]['round']) if i is not None else None,
                    virtual_s=float(df.iloc[i].virtual_s) if i is not None else None))
    pd.DataFrame(summaries).to_csv(out/'summary.csv', index=False)
    pd.DataFrame(tta).to_csv(out/'tta.csv', index=False)
    colors = {'Cap 10%':'#d55e00','HSFL':'#0072b2','MergeSFL':'#009e73'}
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    for kind in ['round', 'time']:
        fig, axes = plt.subplots(1,2,figsize=(13,4.7))
        for ax, limit in zip(axes, [100,200]):
            for name, df in frames.items():
                d = df[df['round'] <= limit]
                x = d['round'] if kind == 'round' else d.virtual_s
                ax.plot(x,d.accuracy,label=f'{name} ({len(d)}R)',color=colors[name],lw=1.6)
                ax.scatter([x.iloc[-1]],[d.accuracy.iloc[-1]],color=colors[name],s=25)
            ax.set(title='First 100 rounds' if limit==100 else 'All completed rounds',
                xlabel='Round' if kind=='round' else 'Cumulative virtual training + aggregation (s)',
                ylabel='Test accuracy (%)',ylim=(0,82))
            ax.grid(alpha=.2); ax.legend(loc='lower right')
        fig.suptitle('Cap 10% vs adaptive GPU1 HSFL / MergeSFL | seed 42')
        fig.tight_layout()
        for ext in ['png','pdf']:
            fig.savefig(out/f'accuracy_vs_{kind}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5,4.6))
    common = pd.DataFrame(summaries).query("scope == 'first100'")
    for i, (_, r) in enumerate(common.iterrows()):
        ax.bar(i, r.sd_GB*2, color='#56b4e9', label='SD + gradient' if i==0 else None)
        ax.bar(i, r.model_GB, bottom=r.sd_GB*2, color='#e69f00', label='Model exchange' if i==0 else None)
        ax.text(i,r.total_GB+4,f'{r.total_GB:.1f} GB',ha='center')
    ax.set_xticks(range(3),common.method)
    ax.set(ylabel='Logical transfer (decimal GB)',title='First 100 rounds: total communication')
    ax.legend(); ax.grid(axis='y',alpha=.2)
    fig.tight_layout()
    for ext in ['png','pdf']: fig.savefig(out/f'traffic_first100.{ext}',dpi=180)
    plt.close(fig)
    report = dict(status='passed', source_sha256={str(p.relative_to(root)):
        hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        summary=summaries, tta=tta,
        time_definition='virtual training + aggregation/model exchange; excludes evaluation/reporting and controller CPU wall',
        traffic_definition='activation + int64 labels + returned gradients + model upload/broadcast; decimal GB; bars label bytes too small to distinguish',
        caveats=['Different visits, optimizers and training paths; 100 rounds is not matched sample budget.',
                 'HSFL chooses all-full-local; MergeSFL selects IDs 0-8 throughout.',
                 'Single seed; GPU0 Cap versus GPU1 baselines; compare virtual, not physical wall speed.',
                 'Paper-adapted implementation with explicitly supplied unpublished settings; not exact author reproduction.'])
    report['artifact_sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.iterdir() if p.is_file()}
    (out/'review.json').write_text(json.dumps(report,indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))
    print(pd.DataFrame(tta).to_string(index=False))


if __name__ == '__main__':
    main()
