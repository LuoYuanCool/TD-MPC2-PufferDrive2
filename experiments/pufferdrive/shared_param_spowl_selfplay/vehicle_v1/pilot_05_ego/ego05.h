
/* Same layout as vehicle_v1. Inspect only the SDC and the admitted roster.
   Never expose a future log state to the Actor. */
API int ego05_motion(Drive **envs, int n, float *out) {
    for (int i=0;i<n;++i) {
        Drive *env=envs[i];
        if (env->control_mode!=CONTROL_SDC_ONLY || env->active_agent_count!=1
            || env->active_agent_indices[0]!=env->sdc_track_index) return -1;
        Entity *s=env->entities+env->sdc_track_index;
        float row[]={s->x,s->y,s->vx,s->vy,s->heading};
        memcpy(out+5*i,row,sizeof(row));
    }
    return n;
}
API int ego05_roster(Drive *env,float *origin) {
    origin[0]=env->world_mean_x;
    origin[1]=env->world_mean_y;
    int dynamic=0;
    for(int i=0;i<env->static_agent_count;i++) {
        int idx=env->static_agent_indices[i];
        const Entity *e=env->entities+idx;
        if(e->active_agent || idx==env->sdc_track_index) return -1;
        if (e->type!=VEHICLE && e->type!=PEDESTRIAN && e->type!=CYCLIST) continue;
        if (!e->mark_as_expert || dynamic>=env->expert_static_agent_count ||
            env->expert_static_agent_indices[dynamic]!=idx) return -2;
        dynamic++;
    }
    return dynamic==env->expert_static_agent_count ? dynamic : -3;
}
