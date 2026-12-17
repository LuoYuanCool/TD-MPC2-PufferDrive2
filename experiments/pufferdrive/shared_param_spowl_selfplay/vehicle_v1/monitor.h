
/* Capture re-entry overlap separately without changing event priority or labels. */
static void vehicle_returns(Drive *env) {
    RewardWatchAll *w=ddr_watch_all;
    if (!w || env->timestep<=env->init_steps) return;
    for(int j=0;j<env->expert_static_agent_count;++j){
        Entity *x=env->entities+env->expert_static_agent_indices[j];
        if(!x->valid || x->removed || x->stopped || x->traj_valid[env->timestep-1])continue;
        w->rows[DDR_returned]+=1.f;
        for(int a=0;a<env->active_agent_count;++a){
            Entity *y=env->entities+env->active_agent_indices[a];
            float dx=x->x-y->x,dy=x->y-y->y;
            if(y->respawn_timestep==-1 && dx*dx+dy*dy<=225.f && check_aabb_collision(y,x))
                w->rows[a*DDR_COUNT+DDR_return_collision]+=1.f;
        }
    }
}
