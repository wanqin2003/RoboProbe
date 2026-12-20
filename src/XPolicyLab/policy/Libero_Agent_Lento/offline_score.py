def score_rows(rows,initial_body_z):
    holding=False;empty_latched=False;slip_latched=False;had_lift=False
    contact_since=lost_since=empty_since=None;slips=[];empties=[]
    for row in rows:
        t=row['time'];contact=row['gt_gripper_obj_contact'];closing=row['closing_command']
        if not closing:
            holding=empty_latched=slip_latched=had_lift=False
            contact_since=lost_since=empty_since=None
            continue
        if contact:
            contact_since=t if contact_since is None else contact_since
            if t-contact_since>=.05:holding=True
            lost_since=None
        else:contact_since=None
        if holding and row['gt_body_z']-initial_body_z>=.01:had_lift=True
        if holding and had_lift and not contact:
            lost_since=t if lost_since is None else lost_since
            if t-lost_since>=.03 and not slip_latched:
                slips.append(t);slip_latched=True
        if row['gt_finger_gap_m']<=.0025 and not contact:
            empty_since=t if empty_since is None else empty_since
            if t-empty_since>=.03 and not empty_latched:
                empties.append(t);empty_latched=True
        else:empty_since=None
    return dict(scope='Offline common GT diagnostic, sampled after control steps at <=20Hz; not detector events',
        gt_slip_count=len(slips),gt_empty_count=len(empties),
        slip_times=slips,empty_times=empties,rows=len(rows),
        gt_plate_peak_N=max((r['gt_plate_normal_force'] for r in rows),default=0.))
