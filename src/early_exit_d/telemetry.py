from budget_mitigation.telemetry import measure as original


def measure(out,jobs,plan,settings,clock,controller):
    observations,rows,system=original(out,jobs,plan,settings,clock,controller)
    for row in rows:
        row['d1_raw_budget_from_current_entropy']=row['high_entropy_ratio']+(.2 if controller.method=='A0' else 0.)
        row['d_extra']=.2 if controller.method=='A0' else 0.
        row['d_floor']=.2 if controller.method=='A0' else 0.
        row['d_ema_basis']='legacy_hidden_ema' if controller.method=='A0' else 'previous_applied_d'
    return observations,rows,system
