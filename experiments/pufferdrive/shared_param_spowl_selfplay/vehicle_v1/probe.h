API int vehicle_reset(Drive *env,int *events) {
    for(int i=0;i<env->active_agent_count;++i) {
        Entity *e=env->entities+env->active_agent_indices[i];
        if(e->type!=VEHICLE || !e->valid || !e->active_agent) return -1;
        events[i]=e->collision_state;
    }
    return env->expert_static_agent_count;
}
API int vehicle_dump(Drive *env,double *rows) {
    for(int i=0;i<env->num_actors;++i) {
        int a=i<env->active_agent_count;
        int index=a?env->active_agent_indices[i]:env->static_agent_indices[i-env->active_agent_count];
        Entity *e=env->entities+index;
        int t=env->timestep;
        double *r=rows+24*i;
        double values[]={index,e->id,e->type,a,e->mark_as_expert,e->valid,e->x,e->y,e->z,
          e->vx,e->vy,e->vz,e->heading,e->collision_state,e->removed,e->stopped,t,
          e->array_size>t?e->traj_valid[t]:0,e->goal_position_x,e->goal_position_y,e->width,e->length,env->dt,e->respawn_timestep};
        memcpy(r,values,sizeof(values));
    }
    return env->num_actors;
}
API void vehicle_pause(Drive *env,int id,int stopped) {
    for(int i=0;i<env->expert_static_agent_count;++i){
        Entity *e=env->entities+env->expert_static_agent_indices[i];
        if(e->id==id){e->removed=!stopped;e->stopped=stopped;}
    }
}
API int vehicle_layout(int which) {return which?sizeof(Entity):sizeof(Drive);}
