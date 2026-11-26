/* Reuse the exact native multiagent stepping and trip-observer implementation. */
#include "native_batch.c"
API int reward_life_size(void) { return sizeof(RewardLife); }
API int reward_params_size(void) { return sizeof(DDRParams); }
API int reward_columns(void) { return DDR_COUNT; }
API const char *reward_column(int idx) {
#define FIELD(k) #k,
    static const char *fields[]={ DDR_COLUMNS(FIELD) };
#undef FIELD
    return fields[idx];
}
API int configure_ddr(PyObject *mapping, DDRParams *params) { return ddr_read_params(mapping,params); }
API void step_ddr(Drive **envs, int n, const int *targets, const unsigned char *enabled,
                  int width, float *next, TripStep *stats, int threads,
                  const DDRParams *params, RewardLife *lives, float *components, float *checks) {
    #pragma omp parallel for num_threads(threads) schedule(static) if(n>1)
    for (int i=0;i<n;i++) {
        TripStep *s=&stats[i];
        float *v=components+i*DDR_COUNT, *check=checks+i*6;
        memset(v,0,DDR_COUNT*sizeof(float));
        memset(check,0,6*sizeof(float));
        if (!enabled[i]) { *s=(TripStep){0}; continue; }
        Drive *env=envs[i];
        int k=targets[i];
        Entity *e=&env->entities[env->active_agent_indices[k]];
        float distance=hypotf(e->goal_position_x-e->x,e->goal_position_y-e->y);
        RewardLife *life=&lives[i];
        if (!life->initialized) {
            *life=(RewardLife){.history={.previous_lane=-1},.start_distance=distance,.initialized=1};
            if (env->timestep==env->init_steps && e->respawn_timestep==-1)
                life->history.unsafe=e->collision_state!=0;
            check[2]=1;
        }
        check[0]=distance;
        float velocity=copysignf(hypotf(e->vx,e->vy),e->vx*e->heading_x+e->vy*e->heading_y);
        RewardWatch w={k,{distance,e->x,e->y,velocity,e->heading_x,e->heading_y},params,life,v,check};
        ddr_watch=&w;
        step_scenes(envs+i,1,targets+i,enabled+i,width,next+i*width,s,1);
        ddr_watch=NULL;
        v[DDR_native_reward]=s->reward;
        if (s->terminal || s->truncated) life->initialized=0;
    }
}

