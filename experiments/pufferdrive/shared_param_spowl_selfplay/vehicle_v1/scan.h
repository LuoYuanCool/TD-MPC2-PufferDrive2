/* CPU census of vehicle-only allocation in the same translation unit as DDR.
 * Caller provides meta[8], slots[cap][10] and distance[cap], dt and velocity[3][10].
 * Avoid entering the upstream special SDC allocation until its identity is valid. */
#pragma once
API int vehicle_scan(const char *path, int cap, int init, int *meta, int *slots, float *distance, float dt, double *velocity) {
    if (cap != MAX_AGENTS || init < 0 || !(dt>0)) return -1;
    Drive p={.num_agents=cap,.max_controlled_agents=cap,.control_mode=CONTROL_VEHICLES,
             .init_mode=INIT_ALL_VALID,.init_steps=init,.dt=dt};
    p.entities=load_map_binary(path,&p);
    if(!p.entities) return -2;
    int rc=0, j=p.sdc_track_index;
    meta[0]=j; meta[1]=p.num_objects;
    if(j < -1 || j >= p.num_objects) {rc=-3;goto free_probe;}
    for(int i=0;i<p.num_objects;++i){
        const Entity *e=p.entities+i;
        if(e->array_size<=init || !e->traj_valid || (i==j && (e->type!=VEHICLE || e->traj_valid[init]!=1))){
            meta[4]=i; meta[5]=e->id; meta[6]=e->type;
            meta[7]=e->array_size>init && e->traj_valid ? e->traj_valid[init] : -1;
            rc=-4; goto free_probe;
        }
    }
    set_means(&p);
    set_active_agents(&p);
    set_start_position(&p);
    meta[2]=p.active_agent_count; meta[3]=p.expert_static_agent_count;
    rc=p.active_agent_count+p.static_agent_count;
    if(rc>cap || rc!=p.num_actors){rc=-5;goto free_probe;}
    for(int s=0;s<rc;++s) {
        int *r=slots+10*s;
        int active=s<p.active_agent_count;
        r[0]=active?p.active_agent_indices[s]:p.static_agent_indices[s-p.active_agent_count];
        Entity *e=p.entities+r[0];
        r[1]=e->id; r[2]=e->type; r[3]=e->traj_valid[init]; r[4]=e->active_agent;
        r[5]=0;
        for(int h=0;h<p.expert_static_agent_count;++h)
            if(p.expert_static_agent_indices[h]==r[0])r[5]++;
        r[6]=e->mark_as_expert; r[7]=0; r[8]=-1; r[9]=0;
        for(int t=init+1;t<e->array_size;++t) if(e->traj_valid[t]) {
            if(!e->traj_valid[t-1]){
                ++r[7]; if(r[8]==-1)r[8]=t;
            } else ++r[9];
        }
        if(r[5]) for(int t=init;t<e->array_size;++t) if(e->traj_valid[t]) {
            /* Initial segment, re-entry, continuous, never compare across a gap. */
            int col=t==init ? 0 : !e->traj_valid[t-1] ? 1 : 2;
            double *v=velocity+10*col;
            v[0]++;
            double x=e->traj_vx[t],y=e->traj_vy[t],z=e->traj_vz[t];
            if(!isfinite(x)||!isfinite(y)||!isfinite(z)){v[1]++;continue;}
            if(x==0. && y==0. && z==0.) v[2]++;
            if(col!=2)continue;
            double dx=(e->traj_x[t]-e->traj_x[t-1])/dt;
            double dy=(e->traj_y[t]-e->traj_y[t-1])/dt;
            double dz=(e->traj_z[t]-e->traj_z[t-1])/dt;
            double err=hypot(x-dx,y-dy);
            v[3]+=err;
            v[4]=fmax(err,v[4]);
            if(err>1.e-3)v[5]++;
            if(err>1.)v[6]++;
            if(fabs(z-dz)>1.e-3)v[7]++;
            if(x==0. && y==0. && hypot(dx,dy)>1.e-3)v[8]++;
            if(hypot(dx,dy)>1.e-3 && hypot(dx,dy)<1.)v[9]++;
        }
        distance[s]=hypotf(e->goal_position_x-e->x,e->goal_position_y-e->y);
    }
free_probe:
    for(int i=0;i<p.num_entities;++i)free_entity(p.entities+i);
    free(p.entities); free(p.active_agent_indices); free(p.static_agent_indices);
    free(p.expert_static_agent_indices); free(p.tracks_to_predict_indices);
    return rc;
}
