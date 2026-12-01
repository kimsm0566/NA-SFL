import socket
import threading
import torch
import pytest
from utils.na_sfl_proto_protocol import request_message,reply_message
from utils.na_sfl_transport import send_tensors,recv_tensors
from utils.na_sfl_ratio_model import wire_sizes

@pytest.mark.parametrize('slow,m',[(True,13),(True,12),(True,128),(False,128)])
def test_exact_wire_header_and_payload(slow,m):
    b=128; shape=[2,2,2]; row=dict(run_id='wire-test',job_id=(2,0,23),client_id=0,samples=b)
    packet=dict(row=row,job_kind='HYBRID_JOB' if slow else 'SD_JOB',activation=torch.zeros(2 if slow else b,*shape),
                labels=torch.tensor([0,1] if slow else [0]*b,dtype=torch.int64),actual_batch_size=b)
    if slow:
        packet.update(counts=torch.tensor([100,28]),selected_sd=torch.zeros(m,*shape),
                      selected_labels=torch.tensor(([0]*100+[1]*28)[:m]),selected_indices=torch.arange(m,dtype=torch.int32),sample_ratio=m/b,sample_seed=42)
    tensors,meta=request_message(packet)
    gradient=({'grad_selected_sd':torch.zeros(m,*shape),'grad_prototypes':torch.zeros(2,*shape),
               'selected_indices':packet['selected_indices'],'classes':packet['labels']} if slow else torch.zeros(b,*shape))
    reply,reply_meta=reply_message(meta,gradient)
    predicted=wire_sizes(dict(run_id=row['run_id'],round=2,client_id=0,local_batch_index=23,samples=b,proto_class_ids=[0,1]),m,shape,slow,42)
    for payload,metadata,expected in [(tensors,meta,predicted[0]),(reply,reply_meta,predicted[1])]:
        left,right=socket.socketpair(); result={}
        def send():result.update(send_tensors(left,payload,metadata));left.close()
        thread=threading.Thread(target=send);thread.start()
        recv_tensors(right);right.close();thread.join()
        assert result['wire_bytes']==expected
