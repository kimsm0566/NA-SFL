def save_final(owner,out,train_partition,test_partition,args,settings):
    import torch
    from dataclasses import asdict
    from utils.na_sfl_train import model_digest
    def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    path=out/'final_inference_checkpoint.pt';assert not path.exists()
    torch.save(dict(round=args.rounds,variant='A2',seed=42,
        global_client=state(owner.clients[0].model),server=state(owner.server.model),
        auxiliary={n.client_id:state(n.observer) for n in owner.clients},
        train_partition=train_partition,test_partition=test_partition,settings=asdict(settings),
        model_hashes=dict(client=model_digest(owner.clients[0].model),server=model_digest(owner.server.model),
            auxiliary={n.client_id:model_digest(n.observer) for n in owner.clients}),
        purpose='Inference and threshold diagnostics only; optimizer/resume unsupported'),path)
