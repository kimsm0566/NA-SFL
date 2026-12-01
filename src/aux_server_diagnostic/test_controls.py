import numpy as np
from aux_server_diagnostic.class_analysis import association


def test_class_prior_and_high_rate_are_not_confused():
    counts=np.array([[90,10,0,0,0,0,0,0,0,0]])
    labels=np.array([0]*90+[1]*10)
    h=np.zeros(100);h[:2]=.8;h[90:98]=.8
    table,s=association(labels,np.zeros(100,dtype=int),h,counts,100,'fixture')
    r0=table[table.class_id==0].iloc[0];r1=table[table.class_id==1].iloc[0]
    assert r0.train_fraction==.9 and r0.high_entropy_class_fraction==.2
    assert np.isclose(r0.enrichment_vs_train,2/9)
    assert r1.high_rate_in_class==.8 and r1.enrichment_vs_train==8
    assert s.iloc[0].dominant_class==0 and s.iloc[0].dominant_high_fraction==.2


def test_no_high_entropy_is_unmeasured_not_zero_precision():
    counts=np.ones((1,10),dtype=int)
    table,s=association(np.arange(10),np.zeros(10,dtype=int),np.zeros(10),counts,1,'fixture')
    assert table.high_entropy_class_fraction.isna().all()
    assert s.iloc[0].dominant_high_fraction is None
