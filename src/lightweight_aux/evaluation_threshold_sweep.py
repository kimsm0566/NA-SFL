"""Inference-only routing comparison from checkpoint-verified paired Test logits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(aux, server, entropy, threshold):
    routed = entropy > threshold
    gain = int((routed & ~aux & server).sum())
    loss = int((routed & aux & ~server).sum())
    correct = int(np.where(routed, server, aux).sum())
    assert correct == int(aux.sum()) + gain - loss
    return dict(test_samples=len(aux), ee_correct=correct,
                ee_accuracy_pct=100 * correct / len(aux),
                server_samples=int(routed.sum()),
                offloading_pct=100 * routed.mean(),
                server_corrects_aux_errors=gain,
                server_breaks_aux_correct=loss,
                net_correct_vs_local_only=gain-loss,
                net_accuracy_pp=100*(gain-loss)/len(aux))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.run/'test_predictions/round100.npz'
    checkpoint = args.run/'final_inference_checkpoint.pt'
    replay_path = args.run/'checkpoint_replay/review.json'
    replay = json.loads(replay_path.read_text())
    assert replay['status']=='passed' and replay['integer_metrics_exact']
    assert all(v == 0 for v in replay['max_tensor_errors'].values())
    z = np.load(source, allow_pickle=False)
    entropy=z['entropy'].reshape(-1)
    labels=z['label'].reshape(-1)
    clients=z['client_id'].reshape(-1)
    aux_pred=z['auxiliary_logits'].argmax(axis=1)
    server_pred=z['server_logits'].argmax(axis=1)
    assert np.array_equal(aux_pred,z['auxiliary_prediction'].reshape(-1))
    assert np.array_equal(server_pred,z['server_prediction'].reshape(-1))
    assert np.array_equal(entropy<=.5,z['accepted'].reshape(-1))
    assert len(labels)==10000 and len(np.unique(z['sample_id']))==10000
    assert np.isfinite(entropy).all() and ((entropy>=0)&(entropy<=1)).all()
    aux=aux_pred==labels
    server=server_pred==labels
    rows=[]
    per_client=[]
    for name,tau in [('T0',.5),('T1',.05),('T2',.1),('T3',.2),('T4',.3)]:
        rows.append(dict(condition=name,training_threshold=.5,evaluation_threshold=tau,
                         **metrics(aux,server,entropy,tau)))
        for client in sorted(np.unique(clients)):
            mask=clients==client
            per_client.append(dict(condition=name,client_id=int(client),evaluation_threshold=tau,
                                   **metrics(aux[mask],server[mask],entropy[mask],tau)))
    assert rows[0]['ee_correct']==8514 and rows[0]['server_samples']==240
    assert int(aux.sum())==8526 and int(server.sum())==6481
    for filename,data in [('threshold_metrics.csv',rows),('client_metrics.csv',per_client)]:
        with (args.output/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    ordered=sorted(rows,key=lambda r:r['evaluation_threshold'])
    x=[r['evaluation_threshold'] for r in ordered]
    fig,axes=plt.subplots(1,3,figsize=(15,4.3),layout='constrained')
    axes[0].plot(x,[r['ee_accuracy_pct'] for r in ordered],'o-',label='Early-Exit')
    axes[0].axhline(100*aux.mean(),color='gray',linestyle='--',label='Local-only 85.26%')
    axes[0].set_ylabel('Accuracy (%)');axes[0].legend()
    axes[1].plot(x,[r['offloading_pct'] for r in ordered],'o-',color='tab:orange')
    axes[1].set_ylabel('Server offloading (%)')
    axes[2].plot(x,[r['net_correct_vs_local_only'] for r in ordered],'o-',color='tab:red')
    axes[2].axhline(0,color='gray',linestyle='--');axes[2].set_ylabel('Net correct vs Local-only (samples)')
    for ax in axes:
        ax.set_xlabel('Evaluation threshold (normalized entropy)');ax.set_xticks(x);ax.grid(alpha=.25)
    fig.suptitle('A2-MLP128 R100 | fixed training threshold 0.5 | same 10,000 Test samples')
    for ext in ['png','pdf']:
        fig.savefig(args.output/f'threshold_comparison.{ext}',dpi=160)
    plt.close(fig)
    result=dict(status='passed',round=100,architecture='MLP128',training_threshold=.5,
                local_only_accuracy_pct=100*aux.mean(),full_server_accuracy_pct=100*server.mean(),
                source_predictions_sha256=sha(source),checkpoint_sha256=sha(checkpoint),
                checkpoint_replay_review_sha256=sha(replay_path),
                checkpoint_replay_max_errors=replay['max_tensor_errors'],
                source_mode='Stored paired logits reproduced exactly by prior checkpoint reload',
                additional_training=False,additional_model_inference=False,
                count_scope='Gain/loss counts only among samples routed at each threshold',
                evaluation_caveat='Post-hoc Test diagnostic; no automatic threshold selection or training change',
                rows=rows,
                artifacts_sha256={p.name:sha(p) for p in args.output.iterdir() if p.is_file()})
    (args.output/'review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
